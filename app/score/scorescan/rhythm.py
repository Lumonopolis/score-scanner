"""Bar-level rhythm analysis of a recognised MusicXML tree: pickups / short bars and (below) the repair step.

Everything works on the engine's tree *before* choir splitting, so the engine's own per-voice extents are still visible:
a voice stream that stops early without a rest next to a voice that carries a padding rest up to the full bar is the
engine's signature of a short bar (a pickup, or the bar a fermata or a double bar cuts short).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from fractions import Fraction

from lxml import etree


@dataclass
class Stream:
    key: tuple  # (staff, voice)
    events: list = field(default_factory=list)  # (onset, end, kind, element); kind "note" | "rest"
    end: int = 0  # raw extent: end of the last note or rest


def bar_divisions(state: dict) -> int:
    d, b, t = state.get("divisions"), state.get("beats"), state.get("beat_type")
    return int(round(d * 4 * b / t)) if d and b and t else 0


def update_attrs(state: dict, m: etree._Element) -> None:
    a = m.find("attributes")
    if a is None:
        return
    if a.findtext("divisions"):
        state["divisions"] = int(a.findtext("divisions"))
    t = a.find("time")
    if t is not None and t.findtext("beats") and t.findtext("beat-type"):
        try:
            state["beats"] = sum(int(x) for x in t.findtext("beats").split("+"))
            state["beat_type"] = int(t.findtext("beat-type"))
        except ValueError:
            pass


def read_streams(m: etree._Element) -> dict[tuple, Stream]:
    """Per (staff, voice) stream of a measure, with onsets and raw extents (chords and grace notes do not advance)."""
    cur = last_onset = 0
    out: dict[tuple, Stream] = {}
    for el in m:
        if el.tag == "note":
            if el.find("grace") is not None:
                continue
            dur = int(el.findtext("duration") or 0)
            key = (int(el.findtext("staff") or 1), int(el.findtext("voice") or 1))
            s = out.setdefault(key, Stream(key))
            chord = el.find("chord") is not None
            onset = last_onset if chord else cur
            if not chord:
                last_onset = cur
                cur += dur
            s.events.append((onset, onset + dur, "rest" if el.find("rest") is not None else "note", el))
            s.end = max(s.end, onset + dur)
        elif el.tag == "backup":
            cur -= int(el.findtext("duration") or 0)
        elif el.tag == "forward":
            cur += int(el.findtext("duration") or 0)
    return out


@dataclass
class ShortBarReport:
    bars: int = 0
    trimmed: list = field(default_factory=list)  # {"measure", "length", "bar", "removed_rest_divisions", "basis"}
    implicit: list = field(default_factory=list)  # measure numbers marked implicit
    unexplained: list = field(default_factory=list)  # short measures with no complement (left to the confidence check)
    lengths: list = field(default_factory=list)  # per measure: the bar length (divisions of part 1) the repair step aims at

    def as_dict(self):
        return self.__dict__.copy()


def retime(m: etree._Element, changes: dict, drop_after: int | None = None) -> int:
    """Rewrite durations in one measure and keep every ``<backup>`` consistent.

    ``changes``: note element -> new duration in divisions (0 deletes the element; chord members must be listed too).
    ``drop_after``: also delete rests / forwards that start at or after this position and shorten rests that straddle
    it (used to remove padding rests). Returns the largest number of divisions removed from a stream end.
    """
    orig = new = 0
    last_orig = last_new = 0
    removed = 0
    for el in list(m):
        if el.tag == "note":
            if el.find("grace") is not None:
                continue
            dur = int(el.findtext("duration") or 0)
            chord = el.find("chord") is not None
            o = last_orig if chord else orig
            nd = changes.get(el, dur)
            if drop_after is not None and el.find("rest") is not None and not chord and o + dur > drop_after:
                nd = max(0, drop_after - o)
                removed = max(removed, dur - nd)
            if not chord:
                last_orig, last_new = orig, new
            if nd == 0:
                m.remove(el)
            elif nd != dur:
                el.find("duration").text = str(nd)
                for tag in ("type", "dot", "time-modification"):
                    for x in el.findall(tag):
                        el.remove(x)
            if not chord:
                orig += dur
                new += nd
        elif el.tag == "backup":
            dur = int(el.findtext("duration") or 0)
            target = orig - dur
            if drop_after is not None:
                target = min(target, drop_after)
            nd = new - target
            orig -= dur
            new = target
            if nd <= 0:
                m.remove(el)
            else:
                el.find("duration").text = str(nd)
        elif el.tag == "forward":
            dur = int(el.findtext("duration") or 0)
            if drop_after is not None and orig >= drop_after:
                m.remove(el)
                removed = max(removed, dur)
            else:
                new += dur
            orig += dur
    return removed


def _section_bounds(parts: list[etree._Element], n: int) -> list[tuple[int, int]]:
    """Split ``[0, n)`` into sections at double/final or repeat barlines so each hymn/section on a page can pair
    its own opening pickup with its closing complement bar."""
    breaks: set[int] = set()
    double = {"light-light", "light-heavy", "heavy-light", "heavy-heavy"}
    for p in parts:
        ms = p.findall("measure")
        for k in range(n - 1):
            for bl in ms[k].findall("barline"):
                if bl.get("location", "right") == "right":
                    if (bl.findtext("bar-style") or "") in double:
                        breaks.add(k)
                    rep_el = bl.find("repeat")
                    if rep_el is not None and rep_el.get("direction") == "backward":
                        breaks.add(k)
            for bl in ms[k + 1].findall("barline"):
                if bl.get("location") == "left":
                    rep_el = bl.find("repeat")
                    if rep_el is not None and rep_el.get("direction") == "forward":
                        breaks.add(k)
    bounds, start = [], 0
    for k in sorted(breaks):
        bounds.append((start, k))
        start = k + 1
    bounds.append((start, n - 1))
    return bounds


def fix_short_bars(root: etree._Element, first_page: bool = True) -> ShortBarReport:
    """Detect pickups and other short bars; drop padding rests; mark the bars ``implicit="yes"`` (in place).

    A bar is trimmed only when all of this holds: the sounding notes of every voice end before the bar is full,
    there is explicit evidence that the trailing rests are engine padding rather than printed rests (either at least
    one voice stream ends there *without* a rest while another carries rests up to the full bar, or every trailing
    rest is marked ``print-object="no"``, the engine's synthetic bar-fill rest), and the short bar has a complement:
    the neighbouring bar's (or section/piece boundary bar's) sounding length plus this one equals the bar, or it is
    the first bar of the first page. Bars that are short without padding rests are marked implicit under the same
    complement rule.
    """
    rep = ShortBarReport()
    parts = root.findall("part")
    if not parts:
        return rep
    n = min(len(p.findall("measure")) for p in parts)
    rep.bars = n
    states = [dict() for _ in parts]
    expected, extent, content, can_trim = [], [], [], []
    for i in range(n):
        streams, exp = [], 0
        for p, st in zip(parts, states):
            m = p.findall("measure")[i]
            update_attrs(st, m)
            exp = max(exp, bar_divisions(st))
            streams.extend(read_streams(m).values())
        ext = max([s.end for s in streams] + [0])
        ce = max([e for s in streams for _, e, k, _ in s.events if k == "note"] + [0])
        unp = any(s.end == ce and ce < ext and not any(k == "rest" and e > ce and o <= ce for o, e, k, _ in s.events)
                  and any(k == "note" for _, _, k, _ in s.events) for s in streams)
        trailing_rests = [el for s in streams for _, e, k, el in s.events if k == "rest" and e > ce]
        hidden_pad = bool(trailing_rests) and all(el.get("print-object") == "no" for el in trailing_rests)
        expected.append(exp)
        extent.append(ext)
        content.append(ce)
        can_trim.append((0 < ce < ext) and (unp or hidden_pad))

    def length(i):  # sounding length if shorter than extent, else extent
        return content[i] if (0 < content[i] < extent[i]) else extent[i]

    def can_complement(j):
        return 0 <= j < n and expected[j] == exp and 0 < length(j) < exp and (content[j] == extent[j] or can_trim[j])

    sec_partner: dict[int, list[int]] = {}
    for s0, s1 in _section_bounds(parts, n):
        if s0 < s1 and (s0 > 0 or first_page):
            sec_partner.setdefault(s0, []).append(s1)
            sec_partner.setdefault(s1, []).append(s0)

    for i in range(n):
        exp = expected[i]
        if not exp:
            continue
        ln = length(i)
        if ln >= exp or ln == 0:
            continue
        cands = [i - 1, i + 1]
        if first_page and i == 0:
            cands.append(n - 1)  # the last bar of a piece that starts with a pickup completes it
        if first_page and i == n - 1:
            cands.append(0)
        for j in sec_partner.get(i, ()):
            if j not in cands:
                cands.append(j)
        nb = [j for j in cands if j != i and can_complement(j) and length(j) + ln == exp]
        basis = "complement" if nb else ("first bar" if (i == 0 and first_page) else None)
        if basis is None:
            rep.unexplained.append(parts[0].findall("measure")[i].get("number", str(i + 1)))
            continue
        number = parts[0].findall("measure")[i].get("number", str(i + 1))
        if 0 < content[i] < extent[i]:
            if not can_trim[i]:
                rep.unexplained.append(number)
                continue
            removed = 0
            for p in parts:
                removed = max(removed, retime(p.findall("measure")[i], {}, drop_after=content[i]))
            rep.trimmed.append({"measure": number, "length": content[i], "bar": exp,
                                "removed_rest_divisions": removed, "basis": basis})
        for p in parts:
            p.findall("measure")[i].set("implicit", "yes")
        rep.implicit.append(number)
    rep.lengths = [length(i) if (str(parts[0].findall("measure")[i].get("number", i + 1)) in rep.implicit) else expected[i]
                   for i in range(n)]
    return rep


# ----------------------------------------------------------------------------- repair of wrong bar sums

# mean pairwise overlap of the other voices' onsets needed before their rhythm is trusted as evidence
HOMOPHONIC = 0.8
_NOTATED = {Fraction(2) ** k * f for k in range(-4, 4) for f in (Fraction(1), Fraction(3, 2), Fraction(7, 4))}


def notated(q: Fraction) -> bool:
    """Is q (quarter lengths) a plain note value: a power of two, dotted or double dotted?"""
    return q in _NOTATED


def type_dots(q: Fraction) -> tuple[str, int]:
    names = {Fraction(4): "whole", Fraction(2): "half", Fraction(1): "quarter", Fraction(1, 2): "eighth",
             Fraction(1, 4): "16th", Fraction(1, 8): "32nd", Fraction(1, 16): "64th", Fraction(8): "breve"}
    for dots, f in ((0, Fraction(1)), (1, Fraction(3, 2)), (2, Fraction(7, 4))):
        if q / f in names:
            return names[q / f], dots
    raise ValueError(f"not a notated value: {q}")


@dataclass
class RepairReport:
    checked: int = 0  # (measure, stream) pairs whose sum differs from the bar
    repaired: list = field(default_factory=list)  # {"measure", "stream", "kind", "delta", "support"}
    unrepaired: list = field(default_factory=list)  # {"measure", "stream", "reason"}

    def as_dict(self):
        return self.__dict__.copy()


def _groups(stream: Stream) -> list[list]:
    """Events of a stream grouped by onset (a chord is one group), in time order."""
    out: dict[int, list] = {}
    for ev in stream.events:
        out.setdefault(ev[0], []).append(ev)
    return [out[k] for k in sorted(out)]


def _set_note_value(el: etree._Element, q: Fraction) -> None:
    for tag in ("type", "dot", "time-modification"):
        for x in el.findall(tag):
            el.remove(x)
    name, dots = type_dots(q)
    dur = el.find("duration")
    t = etree.Element("type")
    t.text = name
    dur.addnext(t) if el.find("voice") is None else el.find("voice").addnext(t)
    last = t
    for _ in range(dots):
        d = etree.Element("dot")
        last.addnext(d)
        last = d


def _candidates(stream: Stream, divisions: int, target: int):
    """Single-edit corrections that make the stream's sum equal ``target``: (cost, kind, group index, new divisions)."""
    delta = target - stream.end
    groups = _groups(stream)
    out = []
    for gi, g in enumerate(groups):
        el = g[0][3]
        dur = g[0][1] - g[0][0]
        is_rest = g[0][2] == "rest"
        if el.find("time-modification") is not None:
            continue
        nd = dur + delta
        if nd < 0:
            continue
        if nd == 0:
            if is_rest:
                out.append((2, "drop rest", gi, 0))
            continue
        q = Fraction(nd, divisions)
        if not notated(q):
            continue
        if Fraction(nd, dur) == Fraction(3, 2):
            kind, cost = "add dot", 0
        elif Fraction(nd, dur) == Fraction(2, 3):
            kind, cost = "remove dot", 0
        elif is_rest:
            if delta > 0:
                continue  # a rest is never lengthened: the engine often omits rests, which is not a misread
            kind, cost = "resize rest", 2
        elif delta > 0:
            kind, cost = "lengthen note (missing tie or dot)", 1
        else:
            kind, cost = "shorten note", 1
        out.append((cost, kind, gi, nd))
    return out


def repair_bars(root: etree.Element, lengths: list[int] | None = None) -> RepairReport:
    """Repair a voice stream whose durations do not add up to the bar (in place).

    For each such stream (per part, staff and voice) every single-edit correction is tried: add or remove a dot, lengthen
    or shorten one note (a missing tie / dot), resize or drop one rest (a misread rest). A correction is kept only if
    (1) the stream then sums to the bar and (2) the other voices that do sum to the bar back it (homophonic texture:
    the voices of a hymn move together, checked by the overlap of their onsets): either every onset after the edited
    note, which the edit moves, now falls on an onset of another voice while it did not before, or, for the last note
    of the bar, at least two other voices have a note of the same length at that onset. Exactly one best candidate
    must exist. Anything else is left alone and reported.
    """
    rep = RepairReport()
    parts = root.findall("part")
    if not parts:
        return rep
    n = min(len(p.findall("measure")) for p in parts)
    states = [dict() for _ in parts]
    for i in range(n):
        streams = []  # (part index, measure, stream, divisions)
        exp = 0
        for pi, (p, st) in enumerate(zip(parts, states)):
            m = p.findall("measure")[i]
            update_attrs(st, m)
            exp = max(exp, bar_divisions(st) and Fraction(bar_divisions(st), st["divisions"]))
            for s in read_streams(m).values():
                streams.append((pi, m, s, st["divisions"]))
        if not exp:
            continue
        number = parts[0].findall("measure")[i].get("number", str(i + 1))
        bar_q = Fraction(lengths[i], states[0]["divisions"]) if lengths and i < len(lengths) and lengths[i] else exp
        good = [(pi, m, s, d) for pi, m, s, d in streams if Fraction(s.end, d) == bar_q]
        for pi, m, s, d in streams:
            if Fraction(s.end, d) == bar_q or not any(k == "note" for _, _, k, _ in s.events):
                continue
            rep.checked += 1
            tag = {"measure": number, "stream": f"part{pi + 1}.staff{s.key[0]}.voice{s.key[1]}"}
            if not good:
                rep.unrepaired.append({**tag, "reason": "no other voice sums to the bar"})
                continue
            if s.events and min(e[0] for e in s.events) != 0:
                rep.unrepaired.append({**tag, "reason": "stream does not start at the barline"})
                continue
            target = int(bar_q * d)
            sets = [{Fraction(o, dd) for o, _, k, _ in gs.events if k == "note"} for _, _, gs, dd in good]
            jac = [len(a & b) / max(1, len(a | b)) for a, b in itertools.combinations(sets, 2)]
            if len(good) < 3 or sum(jac) / len(jac) < HOMOPHONIC:
                rep.unrepaired.append({**tag, "reason": "the other voices do not move together (not a homophonic bar)"})
                continue
            ref = {Fraction(o, dd) for _, _, gs, dd in good if gs is not s for o, _, _, _ in gs.events} - {Fraction(0)}

            def agree(onsets):
                return sum(1 for o in onsets if o in ref)

            groups = _groups(s)
            scored = []
            for cost, kind, gi, nd in _candidates(s, d, target):
                shift = nd - (groups[gi][0][1] - groups[gi][0][0])
                if gi == len(groups) - 1:
                    # nothing shifts: the evidence is other voices holding the same last onset for the same length
                    sup = sum(1 for _, _, gs, dd in good if gs is not s and any(
                        Fraction(o, dd) == Fraction(groups[gi][0][0], d) and Fraction(e - o, dd) == Fraction(nd, d)
                        for o, e, k, _ in gs.events if k == "note"))
                    if sup >= 2:
                        scored.append((sup, -cost, kind, gi, nd))
                    continue
                # the onsets after the edited note move: all of them must now sit on another voice's onset, and
                # they did not before (the edit explains the disagreement)
                moved_old = {Fraction(g[0][0], d) for g in groups[gi + 1:]}
                moved_new = {Fraction(g[0][0] + shift, d) for g in groups[gi + 1:]}
                if moved_new <= ref and not moved_old <= ref:
                    scored.append((len(moved_new), -cost, kind, gi, nd))
            if not scored:
                rep.unrepaired.append({**tag, "reason": "no single correction is supported by the other voices"})
                continue
            scored.sort(key=lambda c: (-c[0], -c[1]))
            top = [c for c in scored if c[:2] == scored[0][:2]]
            if len(top) > 1:
                rep.unrepaired.append({**tag, "reason": f"{len(top)} equally good corrections"})
                continue
            a, negcost, kind, gi, nd = scored[0]
            changes = {}
            for ev in groups[gi]:
                changes[ev[3]] = nd
            retime(m, changes)
            if nd:
                for ev in groups[gi]:
                    if ev[2] == "note":
                        _set_note_value(ev[3], Fraction(nd, d))
            rep.repaired.append({**tag, "kind": kind, "delta": str(Fraction(nd - (groups[gi][0][1] - groups[gi][0][0]), d)),
                                 "support": a})
    return rep


def stream_sum_problems(root: etree.Element, lengths: list[int] | None = None) -> list[tuple[str, str]]:
    """(measure number, stream) of every voice stream whose duration does not add up to the bar (the repair targets)."""
    out = []
    parts = root.findall("part")
    if not parts:
        return out
    n = min(len(p.findall("measure")) for p in parts)
    states = [dict() for _ in parts]
    for i in range(n):
        exp = Fraction(0)
        items = []
        for pi, (p, st) in enumerate(zip(parts, states)):
            m = p.findall("measure")[i]
            update_attrs(st, m)
            if bar_divisions(st):
                exp = max(exp, Fraction(bar_divisions(st), st["divisions"]))
            items += [(pi, s, st.get("divisions", 1)) for s in read_streams(m).values()]
        bar = Fraction(lengths[i], states[0]["divisions"]) if lengths and i < len(lengths) and lengths[i] else exp
        if not bar:
            continue
        for pi, s, d in items:
            if Fraction(s.end, d) != bar and any(k == "note" for _, _, k, _ in s.events):
                out.append((parts[0].findall("measure")[i].get("number", str(i + 1)),
                            f"part{pi + 1}.staff{s.key[0]}.voice{s.key[1]}"))
    return out
