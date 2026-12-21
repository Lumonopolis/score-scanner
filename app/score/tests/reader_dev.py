# A verbatim copy of scorescan/reader.py as shipped in the first hosted version (only the two imports made absolute): the reference for the source="image" equality test.
# Do not edit.
"""Engine choice per staff: the sheet-music-scanner reader is the score wherever it may read; copista stays for everything else.

``merge_page(copista MusicXML, the reader's reading, the page's layout, ...)`` -> ``Merge``:

  * which reader line is which staff of copista's tree: by geometry (``sms.assign_lines``: system and staff index from the page's own
    layout), never by the position in a list; lines and systems that do not correspond exactly are left out and reported;
  * which staves are eligible: single voice in every bar of the staff, clef G2, G2_8vb, F4, C3, C4 (or C1 / C2 where the app's glyph
    classifier is confident: the reader writes the positions right and the clef name wrong, ``sms.confident_c_clefs``), and the reader's clef
    token agreeing with the app's clef (copista's label); a staff the reader could not read whole (a line that did not convert) is out;
  * on an eligible staff every bar the reader read replaces copista's bar; where the two readings **differ** the bar is tinted (a disagreement
    is a doubt the singer should see; ``doubts`` kind ``readers``).  Bars that the alignment cannot pair stay copista's, untinted;
  * copista stays for two-voice staves, keyboard, other clefs and whatever else is not eligible (nothing is dropped).

The previous second-reader vote (``vote.py`` with ``second="sms"``) kept copista unless its bar failed a check; copista's wrong bars pass every
check, so that gained almost nothing.  Here no check decides: the reader is the more accurate engine on the staves it may read
(0.16 % vs 28.4 % of the notes wrong on 81 phone photos; 20 vs 79 wrong voice-bars on open-score pages, never the same bar), and the
second reading is used to *show doubt*, not to choose.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from lxml import etree

from scorescan import musicxml as mx
from scorescan import rhythm, sms, vote

MIN_ALIGNED = 0.7  # share of copista's bars of a staff that must pair with a reader bar, else the staff is not read by the reader


@dataclass
class Merge:
    xml: bytes | None = None  # copista's tree with the reader's bars written in; None when nothing changed
    bars: int = 0  # bars of eligible staves
    agree: int = 0
    replaced: int = 0  # bars taken from the reader that differ from copista's (tinted)
    kept: int = 0  # bars left copista's (not aligned, or the reader's bar could not be written)
    doubtful: list = field(default_factory=list)  # [(slot, bar number)] where the two readers differ
    eligible: list = field(default_factory=list)
    skipped: list = field(default_factory=list)  # [{"slot": slot | None, "reason": ...}]
    c_clefs: dict = field(default_factory=dict)
    assignment: dict = field(default_factory=dict)
    reader_slots: dict = field(default_factory=dict)  # slot -> bars taken (any bar of an eligible staff)
    votes: list = field(default_factory=list)
    rebuilt: dict | None = None  # the page was rebuilt from the reader alone (``alone_xml`` info)
    guard: str | None = None  # photo: why the reader's page was not trusted on its own (bars that do not add up, clefs that disagree): copista's path, every bar tinted
    unfit: list = field(default_factory=list)  # bar numbers of a reader-alone page whose notes do not add up to the bar (tinted)
    doubt_all: list = field(default_factory=list)  # bar numbers of the page's final tree to tint under ``guard``

    def as_dict(self) -> dict:
        return {"engine": "sms", "bars": self.bars, "agree": self.agree, "replaced": self.replaced, "kept": self.kept,
                "doubtful": [{"slot": s, "bar": n} for s, n in self.doubtful], "eligible_slots": self.eligible, "skipped": self.skipped,
                "c_clefs": {str(k): v for k, v in self.c_clefs.items()}, "assignment": self.assignment, "rebuilt": self.rebuilt,
                "changed_bars": [v for v in self.votes if v["choice"] == "sms"], "guard": self.guard, "unfit_bars": self.unfit}


def staff_clefs(root, part: int, staff: int) -> set:
    """Every (sign, line, octave change) clef of one staff of a tree, wherever in the part it is written."""
    out = set()
    for c in root.findall("part")[part].iter("clef"):
        if int(c.get("number", "1")) == staff:
            out.add((c.findtext("sign"), int(c.findtext("line") or 0), int(c.findtext("clef-octave-change") or 0)))
    return out


def alone_xml(read: dict, gray) -> tuple[bytes, dict]:
    """The page from the reader alone, with the structure its own geometry gives: staves per system = the size every system has (the most common size when
    they differ; 1 when no system line is seen, i.e. a single line of music or a part), systems that do not have that many staves left out and reported.
    Returns (MusicXML, {"slots_per_system", "used", "left_out"})."""
    from collections import Counter

    from scorescan import layout

    lines = read["lines"]
    boxes = [l["box"] for j, l in enumerate(lines)]
    staves = [layout.Staff([int(round(y)) for y in b["ys"]], int(b["x0"]), int(b["x1"])) for b in boxes]
    page = layout.Page(gray, layout._binarize(gray), staves, 0.0)
    sizes = Counter(len(g) for g in layout.joined_groups(page)) if staves else Counter()
    n = sizes.most_common(1)[0][0] if sizes else 1
    asg = sms.assign_lines(read, gray, n)
    if n > 1:
        # the staves of one system have the same bars: if the lines grouped into systems do not (a photo's dark edge strip "joins" every staff into one system),
        # the grouping is not believed and the lines are one line of music
        by_sys: dict = {}
        for j, (sy, sl) in enumerate(zip(asg.systems, asg.slots)):
            if sl is not None:
                by_sys.setdefault(sy, []).append(sms.count_bars(lines[j]["checked"]))
        same = sum(1 for v in by_sys.values() if max(v) == min(v))
        if not by_sys or same < 0.8 * len(by_sys):
            n = 1
            asg = sms.assign_lines(read, gray, 1)
    xml = sms.lines_to_musicxml([l["checked"] for l in lines], n_slots=n, slots=asg.slots)
    return xml, {"slots_per_system": n, "used": asg.used(), "lines": len(lines), "left_out": [w for _j, w in asg.reasons]}


def alone_if_sound(read: dict, gray) -> tuple[bytes, dict] | None:
    """``alone_xml`` when the reader's reading can stand alone: at least 90 % of its bars add up (its own arithmetic), every clef it wrote is one it may read, and
    every staff slot of a multi-staff layout carries one clef through all its lines (a reader that misreads the clef at the start of one system is not trusted);
    None otherwise, with the reason in the second place of ``why_not``."""
    q = sms.read_quality(read)
    lines = [l["checked"] for l in read["lines"]]
    if not q["bars"] or q["bars_ok"] < 0.9 * q["bars"]:
        return None
    if any(t[5:] not in sms.SUPPORTED_CLEFS for l in lines for t in l if t.startswith("clef-")):
        return None
    xml, info = alone_xml(read, gray)
    bad = sms.bad_lines(xml)
    if len(bad) > 0.2 * max(len(lines), 1):   # lines that could not be turned into notes (no clef read, a stray token): their bars are missing; a few are reported, many are not a reading
        return None
    info["bad_lines"] = {str(k): v for k, v in bad.items()}
    if info["slots_per_system"] == 1:   # one line of music (a part): its clef may change from line to line
        return xml, info
    slots = sms.slots_of(xml)
    per: dict = {}
    for toks, sl in zip(lines, slots):
        if sl is None:
            continue
        cl = {t for t in toks if t.startswith("clef-")}
        if len(cl) > 1:
            return None
        per.setdefault(sl, set()).update(cl)
    if any(len(v) > 1 for v in per.values()):
        return None
    return xml, info


PHOTO_MIN_FIT = 0.9  # share of the reader's bars that must add up (its own arithmetic) for a photo to be the reader's alone
PHOTO_MAX_UNFIT_TREE = 0.1  # ... and the same of the bars of the tree written from its tokens (a bar's notes against the time signature)
PHOTO_MAX_CHORD_BARS = 0.6  # a photo whose bars are mostly chords is two voices on a staff read as one (double stops of a string part are a third of the bars at most): not the reader's alone


def unfit_bars(xml: bytes) -> tuple[list, int]:
    """([bar numbers whose notes do not add up to the time signature in force, on any staff of the tree], bars with notes): the reader's own arithmetic seen from the written
    tree.  The first and the last bar of a staff may be short (a pickup, the end of the piece) and are only unfit when they are *longer* than the bar."""
    root = mx.parse(xml)
    bad, total = [], 0
    for t in vote.read_tracks(root):
        last = len(t.bars) - 1
        for k, b in enumerate(t.bars):
            if not any(s.notes() for s in b.streams) or not b.beats or not b.beat_type:
                continue
            total += 1
            want = b.beats * 4 * vote.D // b.beat_type
            for st in b.streams:
                if st.notes() and (st.length > want or (st.length < want and k not in (0, last))):
                    bad.append(b.number)
                    break
    return bad, total


def clef_chain(lines: list) -> dict:
    """The clefs of the page's lines in reading order: a clef in force at the end of a line (the last clef token on it, a mid-line change included) is the clef the
    next line starts with.  Where that fails the clefs *disagree* (a reader that misreads the clef at the start of one line moves its notes by an octave or a sixth).
    -> {"guard": why not or None, "outlier": index of the one edge line whose clef and key signature do not continue the page's (the first or the last line, which a
    photo's frame often cuts in half) or None}.  A clef that changes inside a line and is carried on is a real change of clef, not a disagreement."""
    first, last, key = [], [], []
    for l in lines:
        ct = [t[5:] for t in l if t.startswith("clef-")]
        first.append(ct[0] if ct else None)
        last.append(ct[-1] if ct else None)
        key.append(next((t for t in l if t.startswith("key-")), None))
    if any(c is None for c in first):
        return {"guard": "a line of the reader has no clef", "outlier": None}
    breaks = [j for j in range(1, len(lines)) if first[j] != last[j - 1]]
    if not breaks:
        return {"guard": None, "outlier": None}
    edge = {1: 0, len(lines) - 1: len(lines) - 1}.get(breaks[0]) if len(breaks) == 1 and len(lines) >= 3 else None
    if edge is not None and key[edge] != key[1 if edge == 0 else len(lines) - 2]:
        return {"guard": None, "outlier": edge}
    clefs = sorted({c for l in lines for c in [t[5:] for t in l if t.startswith("clef-")]})
    return {"guard": f"the reader's clefs disagree across the page ({', '.join(clefs)}; line {breaks[0] + 1} does not start with the clef line {breaks[0]} ends with)", "outlier": None}


def photo_page(read: dict, gray) -> tuple[bytes | None, dict]:
    """A phone photo whose staves the reader's own finder reads as single staves of one voice: the page is the reader's alone, with its systems, bars and clefs.
    -> (MusicXML, info) when it can stand, (None, {"guard": why not}) otherwise.  Page-level doubt guard, any of which declines the page (copista's path and a tint then):
      * fewer than ``PHOTO_MIN_FIT`` of the reader's bars add up (the reader's own measure check, and the tree written from its tokens);
      * a clef it may not read (anything off ``sms.SUPPORTED_CLEFS``), or clefs that disagree across the systems of the page (a reader that misreads the clef at one
        system's start moves every note of it by an octave or a sixth);
      * the finder joined staves into systems of two or more (keyboard, closed score: two voices on a staff are copista's to find), or bars that are mostly chords."""
    lines = [l["checked"] for l in read["lines"]]
    if not lines:
        return None, {"guard": "the reader found no staff"}
    q = sms.read_quality(read)
    if not q["bars"]:
        return None, {"guard": "the reader found no bar"}
    if q["bars_ok"] < PHOTO_MIN_FIT * q["bars"]:
        return None, {"guard": f"the reader's bars do not add up on {q['failed']} of {q['bars']} bars"}
    chain = clef_chain(lines)
    if chain["guard"]:
        return None, {"guard": chain["guard"]}
    outlier = chain["outlier"]   # an edge line of the picture (a neighbouring system cut by the frame) whose clef and key do not continue the page's: tinted, not trusted
    clefs = {t[5:] for j, l in enumerate(lines) if j != outlier for t in l if t.startswith("clef-")}
    if not clefs:
        return None, {"guard": "the reader wrote no clef"}
    off = sorted(clefs - sms.SUPPORTED_CLEFS)
    if off:
        return None, {"guard": f"clef {off[0]} is not one the reader may read"}
    n_bars = sum(sms.count_bars(l) for l in lines)
    chord_bars = 0
    for l in lines:
        cur = False
        for t in l:
            if t.startswith("chord"):
                cur = True
            elif t in sms.BARLINES:
                chord_bars += cur
                cur = False
        chord_bars += cur
    if chord_bars > PHOTO_MAX_CHORD_BARS * max(n_bars, 1):
        return None, {"guard": f"{chord_bars} of {n_bars} bars hold chords: two voices on a staff"}
    xml, info = alone_xml(read, gray)
    if info["slots_per_system"] != 1:
        return None, {"guard": f"the finder joins the staves into systems of {info['slots_per_system']} (keyboard, closed score)"}
    bad = sms.bad_lines(xml)
    if len(bad) > 0.2 * len(lines):
        return None, {"guard": f"{len(bad)} of {len(lines)} lines could not be made into notes"}
    unfit, total = unfit_bars(xml)
    cut: list = []   # the outlier line's bars: tinted whatever they add up to, and not counted against the page
    if outlier is not None:   # its bars are the first or the last ones of the part
        numbers = [m.get("number") for m in mx.parse(xml).find("part").findall("measure")]
        before = sum(sms.count_bars(l) for l in lines[:outlier])
        cut = numbers[before: before + sms.count_bars(lines[outlier])]
        info["outlier_line"] = outlier
    rest = [n for n in unfit if n not in cut]
    if total - len(cut) > 0 and len(rest) > PHOTO_MAX_UNFIT_TREE * (total - len(cut)):
        return None, {"guard": f"the notes of {len(rest)} of {total - len(cut)} bars do not add up to the bar"}
    info["bad_lines"] = {str(k): v for k, v in bad.items()}
    unfit = sorted(set(unfit) | set(cut), key=lambda n: int(n) if str(n).isdigit() else 0)
    info["unfit"] = unfit
    info["why"] = "photo"
    return xml, info


REBUILD_SHARE = 0.3  # copista found less than 1 - this of the bars the reader read, and every staff is eligible: the page is the reader's
COPISTA_NOISE_FILL = 0.6  # copista's bars hardly add up: whatever voices it believes in are artefacts of misreading
COPISTA_UNFIT_FILL = 0.9  # copista's voices adding up to their bars: below this its reading of the page is not a reference (a choir page it reads well is above 0.9)


def copista_complete(xml_c: bytes, lines: list, gray=None, read: dict | None = None) -> str | None:
    """Why copista's reading of the page is complete and consistent (None when it is not): several staves, every staff with the same bars, the bars add up to the
    time signature (``COPISTA_UNFIT_FILL``), and the reader finds no more bars than copista has (``REBUILD_SHARE``: a reader that sees much more than copista wrote
    shows copista lost systems, a part photographed as parallel staves).  Such a reading is never replaced by the reader's page, photographed or not: the reader's page (its own finder's
    structure) is allowed only when copista's reading fails these checks.  A page the reader reads bars of better is still merged bar by bar, on its eligible staves."""
    ct0 = vote.read_tracks(mx.parse(xml_c))
    if len(ct0) < 2:
        return None
    counts = {len(t.bars) for t in ct0}
    if len(counts) != 1 or 0 in counts:
        return None
    rc = mx.parse(xml_c)
    rs = rhythm.fix_short_bars(rc, first_page=True)
    fill = vote.fill_rate(vote.read_tracks(rc, rs.lengths))
    if fill < COPISTA_UNFIT_FILL:
        return None
    if sum(len(t.bars) for t in ct0) < (1 - REBUILD_SHARE) * sum(sms.count_bars(l) for l in lines):
        return None
    # the picture must not contradict the structure: its systems have copista's number of staves, or no system is drawn anywhere (a part, or a print whose finder
    # joins nothing) and the reader finds clearly fewer bars than copista has.  A part photographed as parallel staves (copista's staves are lines of one part, so the
    # reader finds the same bars it did, in systems of another size) is not a complete reading however well its bars add up.
    if gray is not None and read is not None:
        sizes = set(sms.system_sizes(read, gray))
        c_total, r_total = sum(len(t.bars) for t in ct0), sum(sms.count_bars(l) for l in lines)
        if sizes != {len(ct0)} and not (sizes == {1} and c_total >= 1.2 * r_total):
            return None
    return f"copista read {len(ct0)} staves of {counts.pop()} bars each, {100 * fill:.0f} % of them adding up to their bars"


def merge_page(xml_c: bytes, read: dict, gray, glyphs: dict | None = None, skip: set | frozenset = frozenset(), photo: bool = False) -> Merge:
    """``read``: the reader's reading of the page (``SmsBackend.read_lines``); ``gray``: the picture the reader read (its staff boxes are in these
    pixels; the straightened page or the raw photo); ``glyphs``: {slot: ``clef.printed_glyph``}; ``skip``: accompaniment slots (never read by the
    reader); ``photo``: the page is a phone photo.

    A photo whose staves are all single staves of one voice by the reader's own finder (``photo_page``) is the reader's alone: its systems, bars and clefs make the
    page, copista's tree is not consulted (what the reader lacks, the lyric positions and the part names, the assembly takes from the picture).  When the page-level
    guard declines it, the page goes the way every page goes (below) and ``Merge.guard`` says why: every bar is then tinted, never a confident wrong page."""
    complete = copista_complete(xml_c, [l["checked"] for l in read["lines"]], gray, read) if read["lines"] else None
    if complete:   # never the reader's page, photographed or not: the reader's bars go into copista's staves it may read, nothing else changes
        out = _merge_page(xml_c, read, gray, glyphs, skip, rebuild=False)
        out.skipped.append({"slot": None, "reason": f"{complete}: the page stays copista's"})
        return out
    if photo and read["lines"]:
        xml, info = photo_page(read, gray)
        if xml is not None:
            out = Merge(xml=xml, rebuilt=info, unfit=info["unfit"])
            out.skipped.append({"slot": None, "reason": "phone photo: every staff is a single voice by the reader's finder, the page is the reader's alone"})
            return out
        out = Merge()   # exactly copista's reading, nothing of the reader's (no bars, no structure): tinted
        out.guard = info["guard"]
        part = mx.parse(xml_c).find("part")
        out.doubt_all = [m.get("number") for m in part.findall("measure")] if part is not None else []
        out.skipped.append({"slot": None, "reason": f"phone photo: the reader's page is not trusted on its own ({info['guard']}); copista's reading, every bar tinted"})
        return out
    return _merge_page(xml_c, read, gray, glyphs, skip)


def _merge_page(xml_c: bytes, read: dict, gray, glyphs: dict | None = None, skip: set | frozenset = frozenset(), rebuild: bool = True) -> Merge:
    rc0 = mx.parse(xml_c)
    ct0 = vote.read_tracks(rc0)
    out = Merge()
    n = len(ct0)
    lines = [l["checked"] for l in read["lines"]]
    if not lines:
        out.skipped.append({"slot": None, "reason": "the reader found no staff on the page"})
        return out
    # copista's tree covers far fewer bars than the reader read, and every staff of it is one the reader may read: a photographed part read as parallel staves, a page
    # copista lost systems of.  Its structure is no reference for the reader's lines then (and the geometry cannot be matched to it): the page is the reader's alone.
    ok_all, _why = sms.eligible_slots(ct0)
    c_bars, r_bars = sum(len(t.bars) for t in ct0) / max(n, 1), sum(sms.count_bars(l) for l in lines)
    if rebuild and set(ok_all) == {t.slot for t in ct0} and not (set(skip) & set(ok_all)) and c_bars * n < (1 - REBUILD_SHARE) * r_bars:
        alone = alone_if_sound(read, gray)
        if alone:
            out.xml, out.rebuilt = alone
            out.skipped.append({"slot": None, "reason": f"copista read {sum(len(t.bars) for t in ct0)} of the reader's {r_bars} bars: the page is the reader's alone"})
            return out
    # copista's own bars do not add up (a photo it cannot read) while the reader's do, and the reader's clefs are all ones it may read: copista's structure is
    # noise, the page is the reader's alone
    rc_ = copy.deepcopy(rc0)
    rs_ = rhythm.fix_short_bars(rc_, first_page=True)
    c_fill = vote.fill_rate(vote.read_tracks(rc_, rs_.lengths))
    # copista's reading is unfit; the page is the reader's alone only if that cannot lose a second voice: every copista staff is one the reader may read, or copista's
    # bars hardly add up at all, or the picture shows no system line anywhere although copista believes in systems of several staves (a part, not a choir page)
    no_systems = n > 1 and set(sms.system_sizes(read, gray)) == {1}
    if rebuild and c_fill < COPISTA_UNFIT_FILL and (len(ok_all) == n or c_fill < COPISTA_NOISE_FILL or no_systems) and (alone := alone_if_sound(read, gray)):
        out.xml, out.rebuilt = alone
        out.skipped.append({"slot": None, "reason": f"only {100 * c_fill:.0f} % of copista's voices add up to their bars, the reader's bars do: the page is the reader's alone"})
        return out
    asg = sms.assign_lines(read, gray, n)
    out.assignment = {"mode": asg.mode, "systems": asg.n_systems, "lines": len(lines), "used": asg.used(),
                      "left_out": [{"line": j, "why": w} for j, w in asg.reasons]}
    for j, why in asg.reasons:
        out.skipped.append({"slot": None, "reason": f"sms line not used: {why}"})
    if not asg.used():
        out.skipped.append({"slot": None, "reason": "no line of the reader corresponds to a staff of the score"})
        alone = alone_if_sound(read, gray) if rebuild and len(ok_all) == n else None   # every staff of copista's tree is one the reader may read: nothing is lost by taking its structure
        if alone:
            out.xml, out.rebuilt = alone
            out.skipped.append({"slot": None, "reason": "copista's staves do not match the picture's systems: the page is the reader's alone"})
        return out
    out.c_clefs = sms.confident_c_clefs(glyphs, sms.first_clefs(lines, asg.slots))
    lines = sms.set_slot_clefs(lines, asg.slots, out.c_clefs)
    try:
        xml_s = sms.lines_to_musicxml(lines, n_slots=n, slots=asg.slots)
    except sms.SmsError as e:
        out.skipped.append({"slot": None, "reason": f"sms: {e}"})
        return out
    ok, why = sms.eligible_slots(ct0, out.c_clefs)
    for slot, reason in why.items():
        out.skipped.append({"slot": slot, "reason": f"sms not used: {reason}"})
    blocked = set(why) | set(skip)
    slot_of = sms.slots_of(xml_s)
    for i, reason in sms.bad_lines(xml_s).items():
        if slot_of[i] is not None and slot_of[i] not in blocked:
            out.skipped.append({"slot": slot_of[i], "reason": f"sms not used: a line could not be read ({reason})"})
        if slot_of[i] is not None:
            blocked.add(slot_of[i])
    rh0 = mx.parse(xml_s)
    ht0 = vote.read_tracks(rh0)
    if len(ht0) != n:
        out.skipped.append({"slot": None, "reason": f"the reader's tree has {len(ht0)} staves, copista's {n}"})
        return out
    for c, h in zip(ct0, ht0):
        if c.slot in blocked:
            continue
        if not h.bars:
            blocked.add(c.slot)
            out.skipped.append({"slot": c.slot, "reason": "sms not used: no line of the reader was matched to this staff"})
        elif c.slot not in out.c_clefs and c.clef[:2] != h.clef[:2]:
            blocked.add(c.slot)
            out.skipped.append({"slot": c.slot, "reason": f"sms not used: clef differs (copista {c.clef[:2]}, sms {h.clef[:2]})"})
        elif c.slot not in out.c_clefs and c.clef[2] != h.clef[2]:  # G2 and G2_8vb: the same lines, an octave apart; one of the two missed the small 8
            blocked.add(c.slot)
            out.skipped.append({"slot": c.slot, "reason": f"sms not used: clef octave sign differs (copista {c.clef}, sms {h.clef})"})
    # every clef the staff carries, not only the first: a reader that misreads the clef at the start of one system (LilyPond's smaller clefs) would move every
    # note of that system by an octave or a sixth, and the bar by bar comparison would call them different notes in the right clef
    for c, h in zip(ct0, ht0):
        if c.slot in blocked:
            continue
        cs, hs = staff_clefs(rc0, c.part, c.staff), staff_clefs(rh0, h.part, h.staff)
        if c.slot in out.c_clefs:
            hs = {(c_[0], c_[1], 0) for c_ in cs} if len(hs) == 1 else hs
            cs = {(x[0], x[1], 0) for x in cs}
        if cs != hs:
            blocked.add(c.slot)
            out.skipped.append({"slot": c.slot, "reason": f"sms not used: the clefs of the staff differ (copista {sorted(cs)}, sms {sorted(hs)})"})
    use = [t.slot for t in ct0 if t.slot not in blocked]
    out.eligible = use
    if not use:
        return out
    rc, rh = copy.deepcopy(rc0), copy.deepcopy(rh0)
    sc = rhythm.fix_short_bars(rc, first_page=True)
    sh = rhythm.fix_short_bars(rh, first_page=True)
    ct, ht = vote.read_tracks(rc, sc.lengths), vote.read_tracks(rh, sh.lengths)
    swaps: dict = {}
    extra = total_h = 0
    unaligned = False
    for c, h in zip(ct, ht):
        if c.slot not in use:
            continue
        al = vote.align_bars(c.bars, h.bars)
        matched = [(i, j) for i, j in al if i is not None and j is not None]
        if len(c.bars) != len(h.bars) and len(matched) < MIN_ALIGNED * max(len(c.bars), 1):
            out.eligible.remove(c.slot)
            out.skipped.append({"slot": c.slot, "reason": f"sms not used: bars cannot be aligned ({len(c.bars)} copista, {len(h.bars)} sms)"})
            unaligned = True
            continue
        done = set()
        extra += len(h.bars) - len(matched)
        total_h += len(h.bars)
        for i, j in matched:
            cb, hb = c.bars[i], h.bars[j]
            done.add(i)
            out.bars += 1
            if cb.key() == hb.key():
                out.agree += 1
                out.votes.append({"slot": c.slot, "bar": cb.number, "choice": "agree"})
            elif cb.problem or hb.problem:
                out.kept += 1
                out.doubtful.append((c.slot, cb.number))
                out.votes.append({"slot": c.slot, "bar": cb.number, "choice": "copista", "why": cb.problem or hb.problem})
            else:
                out.replaced += 1
                out.doubtful.append((c.slot, cb.number))
                swaps[(c.slot, i)] = ("sms", hb.streams)
                out.votes.append({"slot": c.slot, "bar": cb.number, "choice": "sms"})
        for i, b in enumerate(c.bars):
            if i not in done:
                out.bars += 1
                out.kept += 1
    if rebuild and (extra or unaligned) and len(ok_all) == n and not (set(skip) & set(ok_all)):
        # the reader read bars copista has no counterpart for, or copista's bars cannot be matched, on a page whose every staff the reader may read (a photographed part
        # read as parallel staves, a lost system): copista's structure is no reference, so the page is the reader's alone by what its own geometry shows
        alone = alone_if_sound(read, gray)
        if alone:
            out.xml, out.rebuilt = alone
            out.doubtful, out.replaced = [], 0
            out.skipped.append({"slot": None, "reason": f"copista and the reader do not have the same bars ({extra} the reader read that copista did not, bars not aligned: {unaligned}): the page is the reader's alone"})
            return out
    if extra:
        out.skipped.append({"slot": None, "reason": f"the reader read {extra} bars that copista has no counterpart for: not added (copista's staves keep their bar count)"})
    if swaps:
        new = vote.apply_swaps(rc0, ct, swaps)
    else:
        new = copy.deepcopy(rc0)
    relabeled = False
    for slot, name in out.c_clefs.items():
        if slot in out.eligible and ct0[slot].clef[:2] != ("C", int(name[1])):
            parts = new.findall("part")
            vote.relabel_staff(parts[ct0[slot].part], ct0[slot].staff, ("C", int(name[1])))
            relabeled = True
    if swaps or relabeled:
        out.xml = mx.tostring(new)
    return out
