"""Engine vote: copista (default engine) and homr (separate AGPL process) read the same page; for every bar of every staff, and
for every voice of a two-voice staff, keep the reading that passes the checks.

Both engines' trees are read *before* the voice split (``choir.apply``), staff by staff in image order, so the vote works on
what the engines wrote and the rest of the pipeline (rhythm repair, clefs, voice split, lyrics) sees one ordinary copista-shaped
tree with some bars exchanged.

Per staff and bar the candidates are: copista's reading, homr's reading and, when both engines found two voices in the bar,
the mixed readings (copista upper voice + homr lower voice, and the reverse).  Each candidate is checked:

  fill      every voice adds up to the bar (the time signature in force; a pickup bar is judged by its own length)      hard
  range     no note outside the staff's singable range (by clef) by more than a tone                                    hard
  key       notes outside the key's scale (a raised leading tone is allowed)                                            hard when many, else soft
  leaps     melodic leaps inside the bar and to the neighbouring bars' notes: over an octave is hard, over a fifth soft
  vertical  on strong beats the notes sounding together (all staves) belong to one triad or seventh chord               soft
  lyrics    the syllables read under the bar against the notes of the voice (more syllables than notes is hard)       optional

A candidate *passes* when no hard check fails.  If copista passes it is kept unless another passing candidate has a strictly
smaller soft penalty; if copista fails and another candidate passes, that one is taken; if nothing passes copista is kept and
the bar is reported as doubtful (the app tints it).  Bars the engines read identically are never touched.

Not guessed: where the engines disagree on structure (staff count, clef class of a staff, bar count that cannot be aligned) the
staff is left as copista wrote it and the report says why.
"""
from __future__ import annotations

import copy
import itertools
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction

from lxml import etree

from . import choir
from . import rhythm

D = 48  # common divisions: every duration of a voted tree is a multiple of 1/48 quarter (triplet sixteenths included)
MARGIN = float(__import__('os').environ.get('SCORESCAN_VOTE_MARGIN', '0.2'))  # soft penalty by which an alternative must beat copista when both pass (below this the difference is noise: tuned on dev)


class VoteError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- reading a tree into staff bars


@dataclass
class Evt:
    onset: int
    dur: int
    pitches: tuple  # sorted midi numbers; () for a rest
    els: list = field(default_factory=list, compare=False)  # the <note> elements (chord members follow the first)
    scale: int = 1  # D / the divisions of the tree the elements come from


@dataclass
class Stream:
    voice: int
    events: list
    length: int

    def notes(self):
        return [e for e in self.events if e.pitches]

    def mean(self) -> float:
        ps = [p for e in self.events for p in e.pitches]
        return sum(ps) / len(ps) if ps else -1.0

    def key(self) -> tuple:
        return tuple((e.onset, e.dur, e.pitches) for e in self.events)


@dataclass
class BarRead:
    number: str
    streams: list  # ranked: upper voice first
    length: int | None  # expected bar length in D units, None unknown
    fifths: int
    beats: int | None
    beat_type: int | None
    element: etree._Element | None = None
    problem: str | None = None  # why this bar cannot be exchanged (mid-bar attribute, forward, divisions that do not divide D...)

    def key(self) -> tuple:
        return tuple(s.key() for s in self.streams)


@dataclass
class Track:
    slot: int
    part: int  # part index inside the tree
    staff: int
    clef: tuple  # (sign, line, octave change)
    bars: list


def _clef_of(part: etree._Element, staff: int) -> tuple:
    for c in part.iter("clef"):
        if int(c.get("number", "1")) == staff:
            return ((c.findtext("sign") or "G").upper(), int(c.findtext("line") or 0), int(c.findtext("clef-octave-change") or 0))
    return ("G", 2, 0)


def _stream_of(events: list[Evt], voice: int) -> Stream:
    return Stream(voice, events, max((e.onset + e.dur for e in events), default=0))


def read_tracks(root: etree._Element, lengths: list[int] | None = None) -> list[Track]:
    """All staves of the tree in image order with their bars.  ``lengths``: per measure the bar length in the part-1
    divisions (``rhythm.fix_short_bars(...).lengths``), which knows pickups."""
    tracks: list[Track] = []
    slot = 0
    len_scale: list[int] = []  # per measure: D / divisions of part 1, the unit ``lengths`` is in
    for pi, part in enumerate(root.findall("part")):
        n_staves = choir.part_staves(part)
        per_staff: dict[int, list[BarRead]] = {s: [] for s in range(1, n_staves + 1)}
        state: dict = {}
        fifths = 0
        for mi, m in enumerate(part.findall("measure")):
            rhythm.update_attrs(state, m)
            a = m.find("attributes")
            if a is not None and a.find("key") is not None and a.findtext("key/fifths") is not None:
                fifths = int(a.findtext("key/fifths"))
            div = state.get("divisions") or 0
            problem = None
            if not div or D % div:
                problem = f"divisions {div} do not divide {D}"
            first_note = next((i for i, el in enumerate(m) if el.tag == "note"), None)
            if first_note is not None:
                for el in list(m)[first_note:]:
                    if el.tag in ("attributes", "direction", "print"):
                        problem = problem or f"{el.tag} in the middle of the bar"
                    if el.tag == "forward":
                        problem = problem or "forward in the bar"
            scale = D // div if div and not D % div else 1
            if pi == 0:
                len_scale.append(scale)
            want = None
            if lengths and mi < len(lengths) and lengths[mi] and mi < len(len_scale):
                want = lengths[mi] * len_scale[mi]
            elif state.get("beats") and state.get("beat_type"):
                want = int(Fraction(D * 4 * state["beats"], state["beat_type"]))
            for st in range(1, n_staves + 1):
                evs = [e for e in choir.read_measure(m) if e.staff == st]
                by_voice: dict[int, list[Evt]] = {}
                cur_by_voice: dict[int, Evt] = {}
                for e in evs:
                    if e.chord and e.voice in cur_by_voice:
                        c = cur_by_voice[e.voice]
                        if e.midi is not None:
                            c.pitches = tuple(sorted(c.pitches + (e.midi,)))
                        c.els.append(e.el)
                        continue
                    ev = Evt(e.onset * scale, e.dur * scale, (e.midi,) if e.midi is not None else (), [e.el], scale)
                    by_voice.setdefault(e.voice, []).append(ev)
                    cur_by_voice[e.voice] = ev
                streams = [_stream_of(v, k) for k, v in sorted(by_voice.items())]
                streams.sort(key=lambda s: -s.mean())  # upper voice first; an all-rest voice sorts last
                per_staff[st].append(BarRead(m.get("number", str(mi + 1)), streams, want, fifths, state.get("beats"), state.get("beat_type"),
                                             m, problem))
        for st in range(1, n_staves + 1):
            tracks.append(Track(slot, pi, st, _clef_of(part, st), per_staff[st]))
            slot += 1
    return tracks


# ----------------------------------------------------------------------------- aligning bars of the two engines


def _sig(b: BarRead) -> Counter:
    c: Counter = Counter()
    for s in b.streams:
        for e in s.notes():
            for p in e.pitches:
                c[p % 12] += 1
    return c


def _dice(a: Counter, b: Counter) -> float:
    if not a and not b:
        return 1.0
    t = sum(a.values()) + sum(b.values())
    return 2 * sum((a & b).values()) / t if t else 0.0


def align_bars(c: list[BarRead], h: list[BarRead]) -> list[tuple[int | None, int | None]]:
    """Pairs (copista index, homr index) in order.  Equal counts pair by index; otherwise a global alignment on pitch-class
    similarity (gaps cost 0.6 so a bar with nothing in common is a gap rather than a pairing)."""
    if len(c) == len(h):
        return [(i, i) for i in range(len(c))]
    n, m = len(c), len(h)
    gap = 0.6
    sc = [[0.0] * (m + 1) for _ in range(n + 1)]
    bk = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        sc[i][0], bk[i][0] = -gap * i, "u"
    for j in range(1, m + 1):
        sc[0][j], bk[0][j] = -gap * j, "l"
    sg = [_sig(x) for x in h]
    cg = [_sig(x) for x in c]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = sc[i - 1][j - 1] + _dice(cg[i - 1], sg[j - 1]) - 0.5
            u, l = sc[i - 1][j] - gap, sc[i][j - 1] - gap
            sc[i][j], bk[i][j] = max((d, "d"), (u, "u"), (l, "l"))
    out, i, j = [], n, m
    while i > 0 or j > 0:
        mv = bk[i][j]
        if mv == "d":
            out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif mv == "u":
            out.append((i - 1, None)); i -= 1
        else:
            out.append((None, j - 1)); j -= 1
    return out[::-1]


# ----------------------------------------------------------------------------- checks

CHORDS = None


def _chord_sets() -> list[frozenset]:
    global CHORDS
    if CHORDS is None:
        # triads, dominant / minor / half-diminished / diminished sevenths, added sixths, suspensions; no major seventh (a minor
        # second or major seventh sounding together on a strong beat is the commonest misread-note clash)
        shapes = [(0, 4, 7), (0, 3, 7), (0, 3, 6), (0, 4, 8), (0, 4, 7, 10), (0, 3, 7, 10), (0, 3, 6, 10), (0, 3, 6, 9),
                  (0, 2, 7), (0, 5, 7), (0, 4, 7, 9), (0, 3, 7, 9)]
        CHORDS = [frozenset((r + x) % 12 for x in sh) for sh in shapes for r in range(12)]
    return CHORDS


def consonant(pcs: set) -> bool:
    return len(pcs) <= 1 or any(pcs <= c for c in _chord_sets())


# singable range by clef (sign, octave change): the union of the voices that stand on such a staff
RANGE = {("G", 0): (53, 84), ("G", -1): (40, 72), ("F", 0): (36, 69), ("C", 0): (40, 75)}


def clef_range(clef: tuple) -> tuple[int, int]:
    sign, _line, octv = clef
    if sign == "G" and octv < 0:
        return RANGE[("G", -1)]
    return RANGE.get((sign, 0), RANGE[("G", 0)])


def scale_pcs(fifths: int) -> set:
    tonic = (fifths * 7) % 12  # major tonic
    return {(tonic + x) % 12 for x in (0, 2, 4, 5, 7, 9, 11)}


def out_of_key(p: int, fifths: int) -> bool:
    tonic = (fifths * 7) % 12
    return p % 12 not in scale_pcs(fifths) and p % 12 not in ((tonic + 6) % 12, (tonic + 8) % 12)  # raised 6th / leading tone of the minor


@dataclass
class Score:
    hard: int = 0
    soft: float = 0.0
    why: list = field(default_factory=list)

    def passes(self) -> bool:
        return self.hard == 0

    def key(self):
        return (self.hard, self.soft)


@dataclass
class Context:
    clef: tuple
    prev_last: list  # last pitch of the previous bar per voice rank (None where unknown)
    next_first: list
    others: list  # [(onset, end, pitches)] of the other staves at this bar, for the vertical check
    syllables: int | None = None  # syllables read under this staff and bar (None: no lyric evidence)
    expected: int | None = None
    seen: tuple | None = None  # (lowest, highest) pitch the staff holds in the bars both engines read alike: the voice's range on this page


def _strong(length: int, beats: int | None, beat_type: int | None) -> list[int]:
    if not length:
        return [0]
    if beats and beat_type and beat_type == 8 and beats % 3 == 0 and beats >= 6:
        return [k * (length // (beats // 3)) for k in range(beats // 3)]
    if beats and beats % 4 == 0 and beats >= 4:
        return [0, length // 2]
    return [0]


def check(streams: list[Stream], bar: BarRead, ctx: Context) -> Score:
    s = Score()
    lo, hi = clef_range(ctx.clef)
    scale = scale_pcs(bar.fifths)
    L = ctx.expected
    for si, st in enumerate(streams):
        if L is not None and st.length != L:
            s.hard += 1
            s.why.append(f"voice {si + 1} adds up to {st.length}/{D} of a quarter, the bar has {L}")
        notes = st.notes()
        lo_e, hi_e = lo - 2, hi + 2
        if ctx.seen:  # a voice that sits outside the textbook range of its clef (tenor on a plain treble staff, a low alto) is not "out of range"
            lo_e, hi_e = min(lo_e, ctx.seen[0] - 3), max(hi_e, ctx.seen[1] + 3)
        outside = [p for e in notes for p in e.pitches if p < lo_e or p > hi_e]
        if outside:
            s.hard += 1
            s.why.append(f"{len(outside)} note(s) outside the range")
        bad = sum(1 for e in notes for p in e.pitches if out_of_key(p, bar.fifths))
        if notes and bad > max(1, 0.34 * len(notes)):
            s.hard += 1
            s.why.append(f"{bad} of {len(notes)} notes outside the key")
        else:
            s.soft += 0.25 * bad
        # melodic line: top notes (a voice sings one note at a time; the upper of a chord counts)
        seq = [e.pitches[-1] if si == 0 else e.pitches[0] for e in notes]
        if si < len(ctx.prev_last) and ctx.prev_last[si] is not None and seq:
            seq = [ctx.prev_last[si]] + seq
        if si < len(ctx.next_first) and ctx.next_first[si] is not None and seq:
            seq = seq + [ctx.next_first[si]]
        for a, b in zip(seq, seq[1:]):
            d = abs(a - b)
            if d > 12:
                s.hard += 1
                s.why.append(f"a leap of {d} semitones")
            elif d > 7:
                s.soft += 0.5
            else:
                s.soft += 0.02 * d
        if ctx.syllables is not None and si == 0:
            n = max(len(x.notes()) for x in streams)  # the line under the staff belongs to the voice that has the most notes
            if ctx.syllables > n:
                s.hard += 1
                s.why.append(f"{ctx.syllables} syllables for {n} notes")
            else:
                s.soft += 0.1 * min(3, n - ctx.syllables)
    # vertical agreement on strong beats
    for t in _strong(L or bar.length or 0, bar.beats, bar.beat_type):
        pcs = set()
        for st in streams:
            for e in st.events:
                if e.pitches and e.onset <= t < e.onset + e.dur:
                    pcs.update(p % 12 for p in e.pitches)
        for on, end, ps in ctx.others:
            if on <= t < end:
                pcs.update(p % 12 for p in ps)
        if not consonant(pcs):
            s.soft += 1.0
    return s


# ----------------------------------------------------------------------------- choosing


@dataclass
class BarVote:
    slot: int
    number: str
    choice: str  # "copista" | "homr" | "mixed:<cc>" | "agree"
    doubtful: bool = False
    detail: str = ""

    def as_dict(self):
        return self.__dict__.copy()


@dataclass
class PageVote:
    xml: bytes | None = None
    bars: int = 0
    agree: int = 0
    homr: int = 0
    mixed: int = 0
    copista_kept: int = 0
    doubtful: list = field(default_factory=list)  # [(slot, measure number)]
    skipped: list = field(default_factory=list)  # [{"slot", "reason"}]
    votes: list = field(default_factory=list)
    clef_choices: list = field(default_factory=list)
    time_signature: dict = field(default_factory=dict)
    second: str = "homr"  # which engine was voted against copista ("homr" or "sms"); ``homr`` / BarVote.choice "homr" mean "the second engine"

    def as_dict(self) -> dict:
        return {"second_engine": self.second, "bars": self.bars, "agree": self.agree, "homr": self.homr, "mixed": self.mixed, "copista_kept": self.copista_kept,
                "doubtful": [{"slot": s, "bar": n} for s, n in self.doubtful], "skipped": self.skipped,
                "clef_choices": self.clef_choices, "time_signature": self.time_signature, "changed_bars": [v.as_dict() for v in self.votes if v.choice not in ("agree", "copista")]}


def _candidates(cb: BarRead, hb: BarRead) -> list[tuple[str, list[Stream]]]:
    out = [("copista", cb.streams), ("homr", hb.streams)]
    if len(cb.streams) == 2 and len(hb.streams) == 2:
        out.append(("mixed:ch", [cb.streams[0], hb.streams[1]]))
        out.append(("mixed:hc", [hb.streams[0], cb.streams[1]]))
    return out


def _last_pitches(b: BarRead | None, streams: list[Stream] | None = None) -> list:
    ss = streams if streams is not None else (b.streams if b else [])
    out = []
    for s in ss:
        n = s.notes()
        out.append(n[-1].pitches[-1] if n else None)
    return out


def _first_pitches(b: BarRead | None) -> list:
    out = []
    for s in (b.streams if b else []):
        n = s.notes()
        out.append(n[0].pitches[-1] if n else None)
    return out


def fill_rate(tracks: list[Track]) -> float:
    """Share of the voices (all bars, all staves) that add up to the bar their engine's time signature gives them."""
    tot = ok = 0
    for t in tracks:
        for b in t.bars:
            for s in b.streams:
                if b.length and s.notes():
                    tot += 1
                    ok += s.length == b.length
    return ok / tot if tot else 0.0


def vote_tracks(ct: list[Track], ht: list[Track], syllables: dict | None = None, report: PageVote | None = None,
                skip: set | frozenset = frozenset(), fill_skip: set | frozenset = frozenset()) -> dict:
    """Decide every bar.  Returns {(slot, copista bar index): ("homr"|"mixed:..", streams)} for the bars to exchange."""
    rep = report or PageVote()
    swaps: dict = {}
    if len(ct) != len(ht):
        rep.skipped.append({"slot": None, "reason": f"copista found {len(ct)} staves, homr {len(ht)}: not voted"})
        return swaps
    pairs: dict[int, list] = {}
    seen: dict[int, tuple | None] = {}
    chosen: dict[tuple, list[Stream]] = {}  # (slot, bar index) -> current streams
    for c, h in zip(ct, ht):
        if c.slot in skip:
            continue  # accompaniment: not part of what is scored, and not singable ranges
        if c.clef[2] != h.clef[2]:  # an octave sign that the engines disagree on and the pitches did not settle (see unify_clefs)
            rep.skipped.append({"slot": c.slot, "reason": f"clef octave sign differs (copista {c.clef}, homr {h.clef})"})
            continue
        al = align_bars(c.bars, h.bars)
        matched = [(i, j) for i, j in al if i is not None and j is not None]
        if len(c.bars) != len(h.bars) and len(matched) < 0.7 * max(len(c.bars), 1):
            rep.skipped.append({"slot": c.slot, "reason": f"bars cannot be aligned ({len(c.bars)} vs {len(h.bars)})"})
            continue
        pairs[c.slot] = matched
        agreed = [p for i, j in matched if c.bars[i].key() == h.bars[j].key() for s_ in c.bars[i].streams for e in s_.notes() for p in e.pitches]
        seen[c.slot] = (min(agreed), max(agreed)) if len(agreed) >= 12 else None
        for i, b in enumerate(c.bars):
            chosen[(c.slot, i)] = b.streams
    by_slot = {t.slot: t for t in ct}
    hby = {t.slot: t for t in ht}
    # ``fill_skip``: staves whose second reading is known to be meaningless (the sms reader on a two-voice staff): not counted in the meter judgement
    rate_c, rate_h = fill_rate([t for t in ct if t.slot not in fill_skip]), fill_rate([t for t in ht if t.slot not in fill_skip])
    lead_engine = "homr" if rate_h > rate_c + 0.05 else "copista"  # whose time signature the bars are held to (the one the voices fill)
    rep.time_signature = {"copista_fill": round(rate_c, 3), "homr_fill": round(rate_h, 3), "used": lead_engine}
    n_pass = 2  # a second pass lets neighbouring decisions settle
    final: dict = {}
    for _pass in range(n_pass):
        final = {}
        for slot, matched in pairs.items():
            c, h = by_slot[slot], hby[slot]
            for i, j in matched:
                cb, hb = c.bars[i], h.bars[j]
                if cb.key() == hb.key():
                    final[(slot, i)] = ("agree", cb.streams, None)
                    chosen[(slot, i)] = cb.streams
                    continue
                prev_last = _last_pitches(None, chosen.get((slot, i - 1))) if i > 0 else []
                nxt = chosen.get((slot, i + 1))
                next_first = _first_pitches(BarRead("", nxt or [], None, 0, None, None)) if nxt is not None else []
                others = []
                for oslot in by_slot:
                    if oslot == slot:
                        continue
                    ss = chosen.get((oslot, i))
                    if ss:
                        others.extend((e.onset, e.onset + e.dur, e.pitches) for s in ss for e in s.events if e.pitches)
                lb = hb if lead_engine == "homr" else cb
                exp = lb.length
                cb_ctx = BarRead(cb.number, cb.streams, exp, lb.fifths if False else cb.fifths, lb.beats, lb.beat_type)
                cands = _candidates(cb, hb)
                ctx = Context(c.clef, prev_last, next_first, others, (syllables or {}).get((slot, i)), exp, seen.get(slot))
                scored = []
                for name, streams in cands:
                    if name != "copista" and (cb.problem or hb.problem):
                        continue
                    scored.append((name, streams, check(streams, cb_ctx, ctx)))
                cscore = scored[0][2]
                passing = [x for x in scored if x[2].passes()]
                if not passing:
                    final[(slot, i)] = ("copista", cb.streams, "doubtful:" + "; ".join(cscore.why[:2]))
                    chosen[(slot, i)] = cb.streams
                    continue
                best = min(passing, key=lambda x: (x[2].soft, x[0] != "copista"))
                if best[0] != "copista" and cscore.passes() and best[2].soft > cscore.soft - max(MARGIN, 1e-9):
                    best = scored[0]  # copista passes and nothing is clearly better
                final[(slot, i)] = (best[0], best[1], None if best[0] == "copista" else f"soft {best[2].soft:.2f} vs copista {cscore.soft:.2f}"
                                    + ("" if cscore.passes() else f"; copista: {'; '.join(cscore.why[:2])}"))
                chosen[(slot, i)] = best[1]
    for slot, matched in pairs.items():
        bars = by_slot[slot].bars
        matched_i = {i for i, _ in matched}
        for i, b in enumerate(bars):
            rep.bars += 1
            if i not in matched_i:
                rep.copista_kept += 1
                rep.votes.append(BarVote(slot, b.number, "copista", False, "no homr bar aligned"))
                continue
            name, streams, note = final[(slot, i)]
            if name == "agree":
                rep.agree += 1
                rep.votes.append(BarVote(slot, b.number, "agree"))
            elif name == "copista":
                rep.copista_kept += 1
                dbt = bool(note and note.startswith("doubtful"))
                if dbt:
                    rep.doubtful.append((slot, b.number))
                rep.votes.append(BarVote(slot, b.number, "copista", dbt, note or ""))
            else:
                if name == "homr":
                    rep.homr += 1
                else:
                    rep.mixed += 1
                swaps[(slot, i)] = (name, streams)
                rep.votes.append(BarVote(slot, b.number, name, False, note or ""))
    return swaps


# ----------------------------------------------------------------------------- writing the voted tree


def normalise_part(part: etree._Element) -> None:
    """Rewrite every duration of a part in D divisions (the same music in the common unit).  The divisions in force are read from
    the *original* attributes: a measure without its own <divisions> still counts in the unit the part declared earlier."""
    div = 0
    for m in part.findall("measure"):
        a = m.find("attributes")
        if a is not None and a.findtext("divisions"):
            div = int(a.findtext("divisions"))
            a.find("divisions").text = str(D)
        if not div or D % div:
            raise VoteError(f"divisions {div} do not divide {D}")
        f = D // div
        for el in m:
            if el.tag in ("note", "backup", "forward"):
                for d in el.findall("duration"):
                    d.text = str(int(d.text) * f)


def _stream_elements(st: Stream, voice: int, staff: int, multi: bool) -> list[etree._Element]:
    """Copies of the stream's note elements: durations in D, the voice number and staff number of the tree they go into."""
    out = []
    for e in st.events:
        for el in e.els:
            n = copy.deepcopy(el)
            for tag in ("lyric",):
                for old in n.findall(tag):
                    n.remove(old)
            for d in n.findall("duration"):
                d.text = str(int(d.text) * e.scale)
            v = n.find("voice")
            if v is None:
                v = etree.Element("voice")
                n.find("duration").addnext(v)
            v.text = str(voice)
            sf = n.find("staff")
            if multi:
                if sf is None:
                    sf = etree.Element("staff")
                    (n.find("stem") if n.find("stem") is not None else v).addnext(sf)
                sf.text = str(staff)
            elif sf is not None:
                n.remove(sf)
            out.append(n)
    return out


def _blocks(m: etree._Element) -> dict[int, list[list[etree._Element]]]:
    """The note blocks of a measure (notes between backups) by the staff of their first note."""
    out: dict[int, list[list[etree._Element]]] = {}
    cur: list = []
    for el in m:
        if el.tag == "note":
            cur.append(el)
        elif el.tag in ("backup", "forward") and cur:
            out.setdefault(int(cur[0].findtext("staff") or 1), []).append(cur)
            cur = []
    if cur:
        out.setdefault(int(cur[0].findtext("staff") or 1), []).append(cur)
    return out


def _length(els: list) -> int:
    return sum(int(n.findtext("duration") or 0) for n in els if n.find("chord") is None and n.find("grace") is None)


def apply_swaps(root: etree._Element, ct: list[Track], swaps: dict) -> etree._Element:
    """A copy of the copista tree with the voted bars written in.  ``swaps``: {(slot, bar index): (name, streams)}."""
    new = copy.deepcopy(root)
    if not swaps:
        return new
    parts = new.findall("part")
    by_part: dict[int, dict[int, dict]] = {}
    for (slot, i), (_name, streams) in swaps.items():
        by_part.setdefault(ct[slot].part, {}).setdefault(i, {})[ct[slot].staff] = streams
    for pi, bars in by_part.items():
        normalise_part(parts[pi])
        measures = parts[pi].findall("measure")
        staves = sorted(t.staff for t in ct if t.part == pi)
        multi = len(staves) > 1
        for i, new_streams in bars.items():
            m = measures[i]
            old = _blocks(m)
            lead, trail, seen = [], [], False
            for el in list(m):
                if el.tag in ("note", "backup", "forward"):
                    seen = True
                    m.remove(el)
                elif not seen:
                    lead.append(el)
                else:
                    trail.append(el)
            seq: list[list[etree._Element]] = []
            for st in staves:
                if st in new_streams:
                    for r, s in enumerate(new_streams[st]):
                        seq.append(_stream_elements(s, (st - 1) * 4 + r + 1, st, multi))
                else:
                    seq.extend(old.get(st, []))
            out: list[etree._Element] = []
            cursor = 0
            for k, blk in enumerate(seq):
                if k:
                    b = etree.Element("backup")
                    etree.SubElement(b, "duration").text = str(cursor)
                    out.append(b)
                out.extend(blk)
                cursor = _length(blk)
            for k, el in enumerate(out):
                m.insert(len(lead) + k, el)
    return new


# ----------------------------------------------------------------------------- clefs: engines and image


def bottom_line_index(sign: str, line: int) -> int:
    """Diatonic index (octave * 7 + step, C = 0) of the pitch on the bottom line of a staff with this clef (octave sign not included)."""
    ref = {"G": 32, "F": 24, "C": 28}[sign]  # G4, F3, C4 sit on the clef's own line
    return ref - 2 * (line - 1)


def reclef_staff(part: etree._Element, staff: int, old: tuple, new: tuple) -> int:
    """Re-read the notes of one staff as if its clef were ``new`` instead of ``old`` (sign, line): every note keeps its place on the staff
    and gets the pitch that place has under the new clef; alterations that came from the key signature follow the new step, explicit
    accidentals stay.  Changes the clef element.  Returns the number of notes moved."""
    shift = bottom_line_index(*new[:2]) - bottom_line_index(*old[:2])
    moved = 0
    fifths = 0
    order_sharps, order_flats = "FCGDAEB", "BEADGCF"

    def key_alter(step: str) -> int:
        if fifths > 0:
            return 1 if step in order_sharps[:fifths] else 0
        if fifths < 0:
            return -1 if step in order_flats[:-fifths] else 0
        return 0

    for m in part.findall("measure"):
        f = m.find("attributes/key/fifths")
        if f is not None and f.text is not None:
            fifths = int(f.text)
        for n in m.findall("note"):
            if int(n.findtext("staff") or 1) != staff:
                continue
            p = n.find("pitch")
            if p is None:
                continue
            step, octave = p.findtext("step"), int(p.findtext("octave"))
            alter = int(float(p.findtext("alter") or 0))
            idx = octave * 7 + "CDEFGAB".index(step) + shift
            nstep, noct = "CDEFGAB"[idx % 7], idx // 7
            if alter == key_alter(step):
                alter = key_alter(nstep)
            p.find("step").text, p.find("octave").text = nstep, str(noct)
            al = p.find("alter")
            if alter:
                if al is None:
                    al = etree.Element("alter")
                    p.find("step").addnext(al)
                al.text = str(alter)
            elif al is not None:
                p.remove(al)
            moved += 1
    for c in part.iter("clef"):
        if int(c.get("number", "1")) == staff:
            c.find("sign").text = new[0]
            ln = c.find("line")
            if ln is None:
                ln = etree.SubElement(c, "line")
            ln.text = str(new[1])
            if new[0] != "G":
                for o in c.findall("clef-octave-change"):
                    c.remove(o)
    return moved


GLYPH_CONFIDENT = (0.6, 0.12)  # image alone decides: correlation and margin to the runner-up
GLYPH_SUPPORT = (0.45, 0.05)  # image breaks a tie between the engines when it names one of them with at least this correlation and margin


def choose_clef(copista: tuple, homr: tuple, glyph: tuple | None) -> tuple[tuple, str]:
    """The clef (sign, line) of a staff from the two engines and the image.  ``glyph``: (name, correlation, margin) of ``clef.glyph_clef``.
    The image decides alone when it is confident; otherwise two agreeing engines decide; otherwise the image breaks the tie when it
    names one of them; otherwise copista."""
    from .clef import GLYPHS

    c, h = copista[:2], homr[:2]
    g = GLYPHS[glyph[0]] if glyph and glyph[0] in GLYPHS else None
    if g and glyph[1] >= GLYPH_CONFIDENT[0] and glyph[2] >= GLYPH_CONFIDENT[1]:
        return g, "image" if g not in (c, h) else ("image + engines" if c == h == g else "image + one engine")
    if c == h:
        return c, "both engines"
    if g and glyph[1] >= GLYPH_SUPPORT[0] and glyph[2] >= GLYPH_SUPPORT[1] and g == h:
        return h, "image sides with homr"
    return c, "copista (engines differ, image unsure)" if not g else "copista"


def relabel_staff(part: etree._Element, staff: int, new: tuple) -> None:
    """Change the clef sign and line of a staff without touching a pitch (the engine's pitches did not follow its clef label)."""
    for c in part.iter("clef"):
        if int(c.get("number", "1")) == staff:
            c.find("sign").text = new[0]
            ln = c.find("line")
            if ln is None:
                ln = etree.SubElement(c, "line")
            ln.text = str(new[1])
            if new[0] != "G":
                for o in c.findall("clef-octave-change"):
                    c.remove(o)


def _agreement(a: list, b: list) -> int:
    n = min(len(a), len(b))
    return sum(1 for i in range(n) if a[i] and a[i] == b[i])


def unify_clefs(rc, rh, ct, ht, glyphs: dict | None, rep: "PageVote", skip: set | frozenset = frozenset()) -> bool:
    """Choose each staff's clef (``choose_clef``: both engines and the image) and make the two trees carry it.

    The clef is a *label*: an engine's pitches do not always follow it (a misread label over correctly read notes is common on pages
    whose first system shows old clefs), and the later steps (octave rules, voice names) read the label.  So a staff is changed only
    when re-reading its notes under the chosen clef makes the two engines' pitches agree in at least two more bars than before
    (evidence that the pitches followed the wrong label); the label and the notes then change together.  Where the choice differs
    from an engine's label without that evidence nothing is touched: the staff is reported (``label_differs``) and the confidence
    note tells the user.  Returns True when the copista tree changed."""
    changed = False
    cparts, hparts = rc.findall("part"), rh.findall("part")
    for c, h in zip(ct, ht):
        if c.slot in skip:
            continue
        glyph = (glyphs or {}).get(c.slot)
        want, basis = choose_clef(c.clef, h.clef, glyph)
        entry = {"slot": c.slot, "copista": list(c.clef[:2]), "homr": list(h.clef[:2]), "image": glyph[0] if glyph else None,
                 "image_score": round(glyph[1], 2) if glyph else None, "chosen": list(want), "basis": basis, "pitches_moved": []}
        rep.clef_choices.append(entry)
        todo = [(t, p) for t, p in ((c, cparts), (h, hparts)) if t.clef[:2] != want]
        if todo:
            # would re-reading an engine's notes under the chosen clef make the engines agree where they did not?
            variants = {}
            for moved in ([], [c], [h], [c, h]):
                if any(t.clef[:2] == want for t in moved):
                    continue
                bags = {}
                for t, parts in ((c, cparts), (h, hparts)):
                    if t in moved:
                        tmp = copy.deepcopy(parts[t.part])
                        reclef_staff(tmp, t.staff, t.clef, want)
                        bags[t.slot, id(t)] = _pitch_bags(read_tracks_part(tmp, t.staff))
                    else:
                        bags[t.slot, id(t)] = _pitch_bags(t.bars)
                variants[tuple(id(t) for t in moved)] = (moved, _agreement(bags[c.slot, id(c)], bags[h.slot, id(h)]))
            base = variants[()][1]
            best = max(variants.values(), key=lambda v: (v[1], -len(v[0])))
            reread = best[0] if best[1] >= base + 2 else []
            for t, parts in todo:
                if t in reread:
                    reclef_staff(parts[t.part], t.staff, t.clef, want)
                    entry["pitches_moved"].append("copista" if t is c else "homr")
                    changed |= t is c
                    t.clef = (want[0], want[1], t.clef[2])
                else:
                    entry.setdefault("label_differs", []).append("copista" if t is c else "homr")
        if c.clef[2] != h.clef[2]:
            _match_octave_convention(hparts[h.part], c, h, rep)
    return changed


def read_tracks_part(part: etree._Element, staff: int) -> list:
    """The bars of one staff of one part (a tree of its own), for a what-if reading."""
    root = etree.Element("score-partwise")
    root.append(copy.deepcopy(part))
    t = [x for x in read_tracks(root) if x.staff == staff]
    return t[0].bars if t else []


def _pitch_bags(bars: list) -> list:
    return [Counter(p for s in b.streams for e in s.notes() for p in e.pitches) for b in bars]


def _match_octave_convention(hpart: etree._Element, c: Track, h: Track, rep: "PageVote") -> None:
    """The engines gave a staff different clef octave signs (copista G8, homr G, or the reverse): one wrote the sounding pitches, the other
    the written ones.  Homr's staff is moved by the octave under which most bars of the two engines hold the same pitches (a shift
    needs at least two bars alike and more than unmoved) and gets copista's octave sign, so the two readings compare."""
    from .clef import set_octave_change, shift_staff

    cb, hb = _pitch_bags(c.bars), _pitch_bags(h.bars)
    n = min(len(cb), len(hb))
    agree = {k: sum(1 for i in range(n) if cb[i] and cb[i] == Counter({p + k: v for p, v in hb[i].items()})) for k in (0, 12, -12)}
    k = max((0, 12, -12), key=lambda x: (agree[x], -abs(x)))
    if k and agree[k] < 2:
        k = 0
    if k:
        shift_staff(hpart, h.staff, k)
    set_octave_change(hpart, h.staff, c.clef[2])
    rep.clef_choices.append({"slot": c.slot, "octave_sign": f"copista {c.clef[2]}, homr {h.clef[2]}: homr's pitches moved {k // 12:+d} octave "
                                                                f"(bars alike: {agree[0]} unmoved, {agree[12]} up, {agree[-12]} down)", "basis": "octave convention"})
    h.clef = (h.clef[0], h.clef[1], c.clef[2])


def _sms_tree(xml_s: bytes, rc0, ct0, rep: "PageVote", skip: set) -> tuple[bytes | None, set]:
    """The sheet-music-scanner reading laid out on copista's slots, and the slots it may not vote on: two voices in a bar of the staff,
    a clef outside its list, a line it could not read, or a clef the two engines do not agree on (nothing is re-read or moved: a
    disagreement on the clef means one of them has the staff wrong and the vote has no evidence which)."""
    from . import sms

    n = len(ct0)
    try:
        xml = sms.regroup(xml_s, n)
    except sms.SmsError as e:
        rep.skipped.append({"slot": None, "reason": f"sms: {e}"})
        return None, set()
    ok, why = sms.eligible_slots(ct0)
    for slot, reason in why.items():
        rep.skipped.append({"slot": slot, "reason": f"sms not used: {reason}"})
    blocked = set(why)
    for i, reason in sms.bad_lines(xml).items():
        slot = i % n
        if slot not in blocked:
            rep.skipped.append({"slot": slot, "reason": f"sms not used: a line could not be read ({reason})"})
        blocked.add(slot)
    return xml, blocked


def vote_page(xml_c: bytes, xml_h: bytes, syllables: dict | None = None, glyphs: dict | None = None,
              skip: set | frozenset = frozenset(), second: str = "homr") -> PageVote:
    """Vote one page: ``PageVote.xml`` is the copista tree with the chosen clefs and the voted bars (None when nothing changed).
    ``syllables``: {(staff slot, bar index): n} (``syllable_counts``); ``glyphs``: {staff slot: (name, score, margin)} (``clef.printed_glyph``);
    ``skip``: staff slots that are accompaniment (left as copista wrote them).  ``second``: "homr", or "sms" (the sheet-music-scanner
    reader, ``scorescan/sms.py``): then ``xml_h`` is its MusicXML, only single-voice staves with a supported clef both engines agree on are
    voted, and clefs are never re-read (the engine's own limits, see ``sms.py``)."""
    from . import musicxml as mx

    rc0 = mx.parse(xml_c)
    rep = PageVote(second=second)
    ct0 = read_tracks(rc0)
    fill_skip: set = set()
    if second == "sms":
        xml_h, blocked = _sms_tree(xml_h, rc0, ct0, rep, set(skip))
        if xml_h is None:
            return rep
        rh0 = mx.parse(xml_h)
        ht0 = read_tracks(rh0)
        for c, h in zip(ct0, ht0):
            if c.slot not in blocked and c.clef[:2] != h.clef[:2]:
                blocked.add(c.slot)
                rep.skipped.append({"slot": c.slot, "reason": f"sms not used: clef differs (copista {c.clef[:2]}, sms {h.clef[:2]})"})
        skip = frozenset(set(skip) | blocked)
        fill_skip = blocked
    else:
        rh0 = mx.parse(xml_h)
        ht0 = read_tracks(rh0)
    if len(ct0) != len(ht0):
        rep.skipped.append({"slot": None, "reason": f"copista found {len(ct0)} staves, {second} {len(ht0)}: not voted"})
        return rep
    clef_changed = False if second == "sms" else unify_clefs(rc0, rh0, ct0, ht0, glyphs, rep, skip)
    # the trees as the engines wrote them (clefs unified), short bars handled the way the pipeline will handle them
    rc, rh = copy.deepcopy(rc0), copy.deepcopy(rh0)
    sc = rhythm.fix_short_bars(rc, first_page=True)
    sh = rhythm.fix_short_bars(rh, first_page=True)
    ct, ht = read_tracks(rc, sc.lengths), read_tracks(rh, sh.lengths)
    for e in rep.clef_choices:  # the singable range is judged by the clef chosen from the engines and the image, not by a possibly misread label
        if e.get("chosen") and e["slot"] < len(ct):
            ct[e["slot"]].clef = (e["chosen"][0], e["chosen"][1], ct[e["slot"]].clef[2])
    swaps = vote_tracks(ct, ht, syllables, rep, skip, fill_skip)
    if swaps:
        rep.xml = mx.tostring(apply_swaps(rc0, ct, swaps))  # the engine's own tree (clefs unified), not the short-bar-fixed one
    elif clef_changed:
        rep.xml = mx.tostring(rc0)
    return rep


def syllable_counts(reader, plan, n_measures: int) -> dict | None:
    """{(staff slot, measure index): syllables of the first printed verse standing in that bar} from the lyric reader's cache
    (the strips were read for the page already), or None when the image's bars do not add up to the score's measures (the lyric
    step itself refuses such a page).  A word spread over several notes counts once, so the counts can only be too low."""
    voice_pi = [i for i, v in enumerate(plan.voice) if v]
    if not voice_pi:
        return None
    slots = sorted({plan.slots[i][0] for i in voice_pi})
    bars = [reader.bars(si, plan.joined_bars, slots) for si in range(len(reader.systems))]
    if sum(len(b) - 1 for b in bars) != n_measures:
        return None
    out: dict = {}
    first = 0
    incomplete = getattr(reader, "incomplete_systems", set())
    for si, b in enumerate(bars):
        if si in incomplete:
            first += len(b) - 1
            continue
        sp = reader.systems[si][0].space
        for slot in slots:
            line = next((ln for ln in reader.lines(si, slot) if ln), None)
            if not line:
                continue
            for k in range(len(b) - 1):
                lo = b[k] if k else b[k] + 6.0 * sp  # the clef, key and time signature zone holds no words
                n = sum(1 for t in line if lo <= t["x"] < b[k + 1])
                if n:
                    out[(slot, first + k)] = n
        first += len(b) - 1
    return out
