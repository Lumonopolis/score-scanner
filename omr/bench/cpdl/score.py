"""Page-level scoring of a recognised MusicXML against a human (CPDL) transcription.

What is counted
---------------
*Voice lines.* Both scores are reduced to the same canonical lines: for every vocal part, staff and MusicXML voice one
line; a line written with chords is split into one layer per chord rank (highest note = layer 0, ...), so "S and A as
chords on one staff" and "S and A as two parts" give the same two lines. Keyboard parts (name or no lyrics + grand staff)
are one line per staff with all voices merged and are scored apart from the vocal lines (`keyboard`).
Pitches are written (printed) pitch: OMR reads printed notation directly without applying `<transpose>`. Tenor octave
conventions (whether stored pitches include a treble-8 shift) are reported as an *octave-offset voice* and scored both
strictly and convention-aware (`wrong_convention`).
Ties are merged into one note on both sides; grace notes are ignored; rests are not notes.

*Alignment.* Measures: DP over per-measure pitch-multiset similarity (gaps allowed, so one missed or invented bar costs
only that bar). Voices: optimal one-to-one assignment (Hungarian) of predicted lines to ground-truth lines by the number of
(measure, pitch) pairs they share. Notes: per measure, edit alignment of the (pitch, duration) sequences.

*Wrong notes* per ground-truth voice and page = substitutions (pitch or duration wrong) + missing + extra, in matched
measures, + all notes of ground-truth measures the prediction lacks (missing) + notes of predicted measures with no
ground-truth counterpart (extra, attributed to the voice their line was matched to) + notes of a ground-truth voice the
prediction has no line for. A note whose (pitch, duration) is right but whose onset is wrong (a rest misread) is counted
only in measures whose note sequence is otherwise identical (so a single inserted note does not also charge every note after it),
one per run of consecutive notes shifted by the same amount (one misread rest = one wrong).
Predicted lines matched to no ground-truth voice are reported (`spurious_lines`, `spurious_notes`) and add to `page_wrong`.

*Note accuracy* = 1 - wrong / ground-truth notes (can be negative if the output is mostly invented).

*Lyrics.* (Ground truth: a voice of a part that has no syllable at all takes the part's other voices' syllables at the same onset, since a printed lyric line serves all voices of the staff.) On aligned note pairs (same position after note alignment, any pitch/duration), per verse number (verses are
ranked in order so "1","2" vs "2","3" is still verse 1, 2): a shown syllable is right if its normalised text (case-folded,
letters/digits only) equals the ground truth's. `lyric_accuracy_shown` = right / shown syllables (shown = every predicted
syllable, including those on notes the ground truth does not have); `lyric_not_shown` = ground-truth syllables with no
predicted syllable on the aligned note / ground-truth syllables.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from statistics import median
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment

STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
KEYBOARD = re.compile(r"piano|organ|organo|orgue|keyboard|klavier|clavier|accomp|cembalo|harpsichord|\bpno\b|\borg\b|\bkbd\b|reduction|rehearsal|harp|lute|liuto|continuo|basso\s*cont",
                      re.I)


@dataclass
class Note:
    onset: Fraction
    dur: Fraction
    pitch: int
    lyrics: dict = field(default_factory=dict)   # verse key -> normalised text


@dataclass
class Line:
    id: str
    kind: str                       # "vocal" | "keyboard"
    measures: list                  # list[list[Note]] (one entry per measure of the score)
    clef_oct: int = 0               # clef-octave-change printed on the line's staff (-1: the small 8 under a treble clef), most common over its notes

    def n_notes(self) -> int:
        return sum(len(m) for m in self.measures)


class ScoreError(ValueError):
    pass


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").casefold()
    return "".join(ch for ch in s if ch.isalnum())


def _strip_ns(root: ET.Element) -> ET.Element:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def parse_xml(data: bytes | str) -> ET.Element:
    if isinstance(data, str):
        data = data.encode("utf-8")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as e:
        raise ScoreError(f"not well-formed MusicXML: {e}") from e
    root = _strip_ns(root)
    if root.tag == "score-timewise":
        raise ScoreError("score-timewise MusicXML is not supported (convert to partwise)")
    if root.tag != "score-partwise":
        raise ScoreError(f"root element is <{root.tag}>, expected <score-partwise>")
    return root


def _text(el: ET.Element | None) -> str:
    return (el.text or "").strip() if el is not None else ""


def _lyrics(note: ET.Element) -> list[tuple[str | None, str]]:
    out = []
    for ly in note.findall("lyric"):
        txt = "".join(t.text or "" for t in ly.findall("text"))
        if norm_text(txt):
            out.append((ly.get("number"), norm_text(txt)))
    return out


def _part_info(root: ET.Element) -> dict[str, str]:
    names = {}
    for sp in root.findall("part-list/score-part"):
        nm = _text(sp.find("part-name")) or _text(sp.find("part-abbreviation")) or _text(sp.find("score-instrument/instrument-name"))
        names[sp.get("id")] = nm
    return names


def read_part(part: ET.Element, clef_oct: dict | None = None) -> tuple[dict, int, bool]:
    """-> ({(staff, voice): [per-measure list of raw notes (onset, dur, pitch, tiestart, tiestop, lyrics)]}, n_measures, has_lyrics)
    ``clef_oct`` (optional out-parameter) receives {staff: Counter of the clef-octave-change in force at each note}."""
    divisions = 1
    cur_oct: dict[int, int] = {}
    lines: dict[tuple[int, str], list[list]] = defaultdict(list)
    n_meas = 0
    has_lyr = False
    for m in part.findall("measure"):
        n_meas += 1
        for ln in lines.values():
            ln.append([])
        pos = Fraction(0)
        last_start = Fraction(0)
        for el in m:
            if el.tag == "attributes":
                d = el.find("divisions")
                if d is not None and _text(d):
                    divisions = max(1, int(float(_text(d))))
                for cl in el.findall("clef"):
                    co = cl.find("clef-octave-change")
                    cur_oct[int(cl.get("number") or 1)] = int(float(_text(co) or 0)) if co is not None else 0
            elif el.tag == "backup":
                pos -= Fraction(int(_text(el.find("duration")) or 0), divisions)
            elif el.tag == "forward":
                pos += Fraction(int(_text(el.find("duration")) or 0), divisions)
            elif el.tag == "note":
                is_chord = el.find("chord") is not None
                if el.find("grace") is not None:
                    continue
                dur = Fraction(int(float(_text(el.find("duration")) or 0)), divisions)
                start = last_start if is_chord else pos
                if not is_chord:
                    last_start = pos
                    pos += dur
                if el.find("rest") is not None or el.find("pitch") is None:
                    continue
                p = el.find("pitch")
                alter = float(_text(p.find("alter")) or 0)
                midi = 12 * (int(_text(p.find("octave"))) + 1) + STEP[_text(p.find("step")).upper()] + int(round(alter))
                key = (int(_text(el.find("staff")) or 1), _text(el.find("voice")) or "1")
                if clef_oct is not None:
                    clef_oct.setdefault(key[0], Counter())[cur_oct.get(key[0], 0)] += 1
                if key not in lines:
                    lines[key] = [[] for _ in range(n_meas)]
                ties = {t.get("type") for t in el.findall("tie")}
                ly = _lyrics(el)
                has_lyr |= bool(ly)
                lines[key][-1].append((start, dur, midi, "start" in ties, "stop" in ties, ly))
    return dict(lines), n_meas, has_lyr


def _merge_ties(measures: list[list]) -> list[list[Note]]:
    """Merge tied notes (same pitch, tie stop continuing a tie start); the merged note sits in the measure it starts in."""
    out: list[list[Note]] = [[] for _ in measures]
    open_: dict[int, Note] = {}
    for mi, notes in enumerate(measures):
        for (start, dur, midi, t_start, t_stop, ly) in sorted(notes, key=lambda n: (n[0], n[2])):
            if t_stop and midi in open_:
                open_[midi].dur += dur
                if t_start:
                    continue
                del open_[midi]
                continue
            n = Note(start, dur, midi, {})
            _attach_lyrics(n, ly)
            out[mi].append(n)
            if t_start:
                open_[midi] = n
            else:
                open_.pop(midi, None)
    return out


def _attach_lyrics(n: Note, ly: list[tuple[str | None, str]]):
    for i, (num, txt) in enumerate(ly):
        n.lyrics[num if num is not None else str(i + 1)] = txt


def _layers(measures: list[list[Note]]) -> list[list[list[Note]]]:
    """Split a line with chords into one line per chord rank (highest pitch first)."""
    k = 1
    for notes in measures:
        c = Counter(n.onset for n in notes)
        if c:
            k = max(k, max(c.values()))
    if k == 1:
        return [measures]
    layers = [[[] for _ in measures] for _ in range(k)]
    for mi, notes in enumerate(measures):
        by = defaultdict(list)
        for n in notes:
            by[n.onset].append(n)
        for onset, grp in by.items():
            for r, n in enumerate(sorted(grp, key=lambda x: -x.pitch)):
                layers[r][mi].append(n)
    return [[sorted(m, key=lambda n: n.onset) for m in layer] for layer in layers]


def lines_of(root: ET.Element, share_lyrics: bool = False) -> tuple[list[Line], int]:
    names = _part_info(root)
    out: list[Line] = []
    n_measures = 0
    for part in root.findall("part"):
        pid = part.get("id", "?")
        coct: dict = {}
        raw, n_meas, has_lyr = read_part(part, coct)
        n_measures = max(n_measures, n_meas)
        if not raw:
            continue
        name = names.get(pid, "") or pid
        staves = {s for s, _ in raw}
        keyboard = bool(KEYBOARD.search(name)) or (len(staves) >= 2 and not has_lyr)
        # pad ragged lists
        for k in raw:
            raw[k] += [[] for _ in range(n_meas - len(raw[k]))]
        if keyboard:
            for st in sorted(staves):
                merged = [[] for _ in range(n_meas)]
                for (s, v), ms in raw.items():
                    if s == st:
                        for i, notes in enumerate(ms):
                            merged[i].extend(notes)
                out.append(Line(f"{pid}:{name}:staff{st}", "keyboard", _merge_ties(merged)))
            continue
        mine = []
        for (st, v), ms in sorted(raw.items()):
            tied = _merge_ties(ms)
            for r, layer in enumerate(_layers(tied)):
                mine.append(Line(f"{pid}:{name}:s{st}v{v}" + (f"r{r}" if len(_layers(tied)) > 1 else ""), "vocal", layer,
                                 coct[st].most_common(1)[0][0] if coct.get(st) else 0))
        if share_lyrics:
            _share_lyrics(mine)
        out.extend(mine)
    return out, n_measures


def _share_lyrics(lines: list[Line]):
    """A printed lyric line under a staff belongs to every voice of that part: a line of this part that carries no syllable at all
    takes the syllables of the part's other lines at the same (measure, onset). Ground truth only (the app's output is taken as shown)."""
    has = [any(n.lyrics for m in l.measures for n in m) for l in lines]
    if not any(has) or all(has):
        return
    src: dict = {}
    for l, h in zip(lines, has):
        if h:
            for mi, m in enumerate(l.measures):
                for n in m:
                    if n.lyrics:
                        src.setdefault((mi, n.onset), n.lyrics)
    for l, h in zip(lines, has):
        if not h:
            for mi, m in enumerate(l.measures):
                for n in m:
                    if (mi, n.onset) in src:
                        n.lyrics = dict(src[(mi, n.onset)])


# ---------------------------------------------------------------- alignment
def _sig(lines: list[Line], i: int) -> Counter:
    c = Counter()
    for ln in lines:
        for n in ln.measures[i] if i < len(ln.measures) else []:
            c[n.pitch] += 1
    return c


def _dice(a: Counter, b: Counter) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 2 * sum((a & b).values()) / (sum(a.values()) + sum(b.values()))


def align_measures(gt: list[Line], pred: list[Line], n_gt: int, n_pr: int, gap: float = 0.35) -> list[tuple[int | None, int | None]]:
    """Global alignment of bar sequences; returns pairs (gt_idx|None, pred_idx|None) in order."""
    sg = [_sig(gt, i) for i in range(n_gt)]
    sp = [_sig(pred, j) for j in range(n_pr)]
    sim = np.array([[_dice(a, b) for b in sp] for a in sg]) if n_gt and n_pr else np.zeros((n_gt, n_pr))
    D = np.zeros((n_gt + 1, n_pr + 1))
    B = np.zeros((n_gt + 1, n_pr + 1), dtype=np.int8)
    for i in range(1, n_gt + 1):
        D[i, 0] = -gap * i; B[i, 0] = 1
    for j in range(1, n_pr + 1):
        D[0, j] = -gap * j; B[0, j] = 2
    for i in range(1, n_gt + 1):
        for j in range(1, n_pr + 1):
            opts = (D[i - 1, j - 1] + sim[i - 1, j - 1] - 0.15, D[i - 1, j] - gap, D[i, j - 1] - gap)
            k = int(np.argmax(opts))
            D[i, j] = opts[k]; B[i, j] = k
    i, j, path = n_gt, n_pr, []
    while i > 0 or j > 0:
        b = B[i, j] if i > 0 and j > 0 else (1 if i > 0 else 2)
        if b == 0:
            path.append((i - 1, j - 1)); i -= 1; j -= 1
        elif b == 1:
            path.append((i - 1, None)); i -= 1
        else:
            path.append((None, j - 1)); j -= 1
    return path[::-1]


def _tok(n: Note):
    return (n.pitch, n.dur)


def align_notes(g: list[Note], p: list[Note]):
    """Edit alignment of (pitch, dur) tokens: returns list of (g_note|None, p_note|None) pairs; sub = pair with different tokens."""
    a = sorted(g, key=lambda n: (n.onset, n.pitch))
    b = sorted(p, key=lambda n: (n.onset, n.pitch))
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = i
    for j in range(1, m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0 if _tok(a[i - 1]) == _tok(b[j - 1]) else 1
            D[i][j] = min(D[i - 1][j - 1] + sub, D[i - 1][j] + 1, D[i][j - 1] + 1)
    i, j, out = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (0 if _tok(a[i - 1]) == _tok(b[j - 1]) else 1):
            out.append((a[i - 1], b[j - 1])); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            out.append((a[i - 1], None)); i -= 1
        else:
            out.append((None, b[j - 1])); j -= 1
    return out[::-1]


def _line_overlap(g: Line, p: Line, mpairs) -> float:
    """Similarity used to pair lines: shared pitch classes at the best constant shift (unshifted weight 1.0,
    non-zero constant shift 0.85 so unshifted voices win while transposed/wrong-clef voices still find their line),
    plus 0.5 per shared (onset, duration) and 0.01 per exact pitch."""
    shift_totals = [0] * 12
    rhythm = 0.0
    exact = 0.0
    for gi, pj in mpairs:
        if gi is None or pj is None or gi >= len(g.measures) or pj >= len(p.measures):
            continue
        a, b = g.measures[gi], p.measures[pj]
        ca = Counter(n.pitch % 12 for n in a)
        cb = Counter(n.pitch % 12 for n in b)
        shift_totals[0] += sum((ca & cb).values())
        for k in range(1, 12):
            shift_totals[k] += sum(min(cnt, cb[(pc + k) % 12]) for pc, cnt in ca.items())
        rhythm += 0.5 * sum((Counter((n.onset, n.dur) for n in a) & Counter((n.onset, n.dur) for n in b)).values())
        exact += 0.01 * sum((Counter(n.pitch for n in a) & Counter(n.pitch for n in b)).values())
    return max(float(shift_totals[0]), 0.85 * max(shift_totals[1:], default=0)) + rhythm + exact


def voice_offset(g: Line, p: Line, mpairs) -> tuple[int, float]:
    """Most common pitch difference (pred - gt) over note pairs of equal-length bars, and the share of pairs having it.
    A whole voice off by a constant (octave-clef convention, a misread clef) shows up here."""
    d = Counter()
    for gi, pj in mpairs:
        if gi is None or pj is None or gi >= len(g.measures) or pj >= len(p.measures):
            continue
        a = sorted(g.measures[gi], key=lambda n: (n.onset, n.pitch)); b = sorted(p.measures[pj], key=lambda n: (n.onset, n.pitch))
        if len(a) == len(b):
            for x, y in zip(a, b):
                d[y.pitch - x.pitch] += 1
    if not d:
        return 0, 0.0
    k, c = d.most_common(1)[0]
    return k, c / sum(d.values())


def _shifted(p: Line, k: int) -> Line:
    return Line(p.id, p.kind, [[Note(n.onset, n.dur, n.pitch - k, n.lyrics) for n in m] for m in p.measures], p.clef_oct)


def assign_lines(gt: list[Line], pred: list[Line], mpairs) -> dict[int, int]:
    """gt index -> pred index (one-to-one, maximising shared (measure, pitch) notes; zero-overlap pairs are not assigned
    unless nothing else is possible: then they are paired in order so a fully wrong voice is still a wrong voice, not a missing one)."""
    if not gt or not pred:
        return {}
    W = np.array([[_line_overlap(g, p, mpairs) for p in pred] for g in gt], dtype=float)
    r, c = linear_sum_assignment(-W)
    out = {int(i): int(j) for i, j in zip(r, c) if W[i, j] > 0}
    # leftover lines: pair in order, nearest in position (a voice that is entirely wrong still has a line)
    free_g = [i for i in range(len(gt)) if i not in out]
    used = set(out.values())
    free_p = [j for j in range(len(pred)) if j not in used]
    for i, j in zip(free_g, free_p):
        out[i] = j
    return out


# ---------------------------------------------------------------- scoring
@dataclass
class _Acc:
    gt_notes: int = 0
    wrong: int = 0
    sub_pitch: int = 0
    sub_dur: int = 0
    sub_both: int = 0
    missing: int = 0
    extra: int = 0
    onset: int = 0
    by_measure: dict = field(default_factory=dict)   # gt measure index (-1: invented bars) -> wrong notes


def _score_pair(g: Line, p: Line | None, mpairs, ly: dict | None):
    a = _Acc(gt_notes=g.n_notes())
    for gi, pj in mpairs:
        gn = g.measures[gi] if gi is not None and gi < len(g.measures) else []
        pn = (p.measures[pj] if p is not None and pj is not None and pj < len(p.measures) else []) if p is not None else []
        if gi is None:                       # predicted bar with no ground-truth bar: extra notes
            a.extra += len(pn); a.wrong += len(pn)
            a.by_measure[-1] = a.by_measure.get(-1, 0) + len(pn)
            if ly is not None:
                ly["shown"] += sum(len(n.lyrics) for n in pn)
            continue
        al = align_notes(gn, pn)
        edits = 0
        for x, y in al:
            if x is None:
                a.extra += 1; edits += 1
            elif y is None:
                a.missing += 1; edits += 1
            elif _tok(x) != _tok(y):
                edits += 1
                if x.pitch != y.pitch and x.dur != y.dur:
                    a.sub_both += 1
                elif x.pitch != y.pitch:
                    a.sub_pitch += 1
                else:
                    a.sub_dur += 1
        if edits == 0:
            shifts = [y.onset - x.onset for x, y in al]
            edits = sum(1 for k, d in enumerate(shifts) if d != 0 and (k == 0 or shifts[k - 1] != d))   # one rest error shifts a run of notes: 1 edit
            a.onset += edits
        a.wrong += edits
        a.by_measure[gi] = edits
        if ly is not None:
            for x, y in al:
                if x is not None and y is not None:
                    _lyric_pair(x, y, ly)
                elif x is not None:
                    ly["gt"] += len(x.lyrics); ly["missing"] += len(x.lyrics)
                elif y is not None:
                    ly["shown"] += len(y.lyrics)
    return a


def _verse_rank(lines: list[Line]) -> dict[str, int]:
    keys = set()
    for ln in lines:
        for m in ln.measures:
            for n in m:
                keys.update(n.lyrics)
    def k(s):
        return (0, int(s)) if re.fullmatch(r"\d+", s) else (1, s)
    return {s: i for i, s in enumerate(sorted(keys, key=k))}


def _lyric_pair(x: Note, y: Note, ly: dict):
    rg, rp = ly["rank_gt"], ly["rank_pred"]
    gv = {rg[k]: t for k, t in x.lyrics.items()}
    pv = {rp[k]: t for k, t in y.lyrics.items()}
    ly["gt"] += len(gv)
    ly["shown"] += len(pv)
    for v, t in gv.items():
        if v not in pv:
            ly["missing"] += 1
        elif pv[v] == t:
            ly["right"] += 1
    for v in pv:
        if v not in gv:
            pass   # shown with no GT syllable on that note: counted in shown, never right


def score_page(gt_xml: bytes | str, pred_xml: bytes | str, seconds: float | None = None) -> dict:
    """Score one page. Raises ScoreError for unreadable input (never returns a silent zero)."""
    gl, ng = lines_of(parse_xml(gt_xml), share_lyrics=True)
    pl, npr = lines_of(parse_xml(pred_xml))
    if not any(l.kind == "vocal" for l in gl):
        raise ScoreError("ground truth has no vocal lines")
    mpairs = align_measures(gl, pl, ng, npr)
    res = {"gt_measures": ng, "pred_measures": npr, "measures_matched": sum(1 for a, b in mpairs if a is not None and b is not None),
           "seconds": seconds, "voices": [], "keyboard": None}
    lyr = {"gt": 0, "shown": 0, "right": 0, "missing": 0}
    lyr["rank_gt"] = _verse_rank([l for l in gl if l.kind == "vocal"])
    lyr["rank_pred"] = _verse_rank([l for l in pl if l.kind == "vocal"])
    spurious = []
    for kind in ("vocal", "keyboard"):
        G = [l for l in gl if l.kind == kind]
        P = [l for l in pl if l.kind == kind]
        amap = assign_lines(G, P, mpairs) if G else {}
        used = set(amap.values())
        for gi, g in enumerate(G):
            p = P[amap[gi]] if gi in amap else None
            a = _score_pair(g, p, mpairs, lyr if kind == "vocal" else None)
            off, share = voice_offset(g, p, mpairs) if p is not None else (0, 0.0)
            const = off != 0 and share >= 0.8
            alt = _score_pair(g, _shifted(p, off), mpairs, None).wrong if const and off % 12 == 0 else a.wrong
            # Convention: a tenor staff printed with the small 8 (clef-octave-change -1) is stored by one file with the sounding pitches
            # and by the other with the written ones.  Where the two files disagree on the clef's octave change, the voice is also scored
            # with the other file's pitches moved by that octave; the convention-aware count is the smaller of the two (never worse).
            conv, cshift = a.wrong, 0
            if kind == "vocal" and p is not None and g.clef_oct != p.clef_oct:
                cshift = 12 * (p.clef_oct - g.clef_oct)
                alt_c = _score_pair(g, _shifted(p, cshift), mpairs, None).wrong
                if alt_c < conv:
                    conv = alt_c
                else:
                    cshift = 0
            row = {"voice": g.id, "wrong_convention": conv, "convention_shift": -cshift, "pred_line": p.id if p else None, "gt_notes": a.gt_notes, "wrong": a.wrong,
                   "missing": a.missing, "extra": a.extra, "pitch": a.sub_pitch, "duration": a.sub_dur, "pitch_and_duration": a.sub_both,
                   "onset_only": a.onset, "offset": off if const else 0, "offset_share": round(share, 3), "wrong_octave_forgiven": alt, "by_measure": {str(k): v for k, v in a.by_measure.items() if v}, "accuracy": (1 - a.wrong / a.gt_notes) if a.gt_notes else None}
            if kind == "vocal":
                res["voices"].append(row)
            else:
                row["wrong_octave_forgiven"] = row["wrong"]
                res.setdefault("keyboard_voices", []).append(row)
        for pj, p in enumerate(P):
            if pj not in used:
                spurious.append({"line": p.id, "kind": kind, "notes": p.n_notes()})
    kb = res.pop("keyboard_voices", [])
    if kb:
        gn = sum(r["gt_notes"] for r in kb); w = sum(r["wrong"] for r in kb)
        res["keyboard"] = {"gt_notes": gn, "wrong": w, "accuracy": (1 - w / gn) if gn else None, "lines": len(kb),
                           "offsets": [r["offset"] for r in kb if r["offset_share"] >= 0.8]}
    vs = res["voices"]
    # per measure: did the *pooled* vocal notes (pitch, duration) agree even where single voices did not? -> voice-assignment errors
    gv = [l for l in gl if l.kind == "vocal"]; pv = [l for l in pl if l.kind == "vocal"]
    info = []
    for gi, pj in mpairs:
        if gi is None or pj is None:
            info.append({"gt": gi, "pred": pj, "pooled_equal": False})
            continue
        cg = Counter((n.pitch, n.dur) for l in gv if gi < len(l.measures) for n in l.measures[gi])
        cp = Counter((n.pitch, n.dur) for l in pv if pj < len(l.measures) for n in l.measures[pj])
        info.append({"gt": gi, "pred": pj, "pooled_equal": cg == cp})
    res["measure_info"] = info
    res["spurious_lines"] = len(spurious)
    res["spurious_notes"] = sum(s["notes"] for s in spurious if s["kind"] == "vocal")
    res["gt_notes"] = sum(v["gt_notes"] for v in vs)
    res["page_wrong"] = sum(v["wrong"] for v in vs) + res["spurious_notes"]
    res["page_wrong_convention"] = sum(v["wrong_convention"] for v in vs) + res["spurious_notes"]
    res["note_accuracy"] = 1 - res["page_wrong"] / res["gt_notes"] if res["gt_notes"] else None
    res["max_voice_wrong"] = max((v["wrong"] for v in vs), default=0)
    res["lyrics"] = {"gt_syllables": lyr["gt"], "shown": lyr["shown"], "right": lyr["right"], "missing": lyr["missing"],
                     "accuracy_shown": lyr["right"] / lyr["shown"] if lyr["shown"] else None,
                     "not_shown": lyr["missing"] / lyr["gt"] if lyr["gt"] else None}
    return res


def aggregate(pages: list[dict]) -> dict:
    """Gate numbers over scored pages (rows from score_page; pages the app failed on must be passed as failures by the caller)."""
    vw = [v["wrong"] for p in pages for v in p["voices"]]
    pw = [p["page_wrong"] for p in pages]
    gt = sum(p["gt_notes"] for p in pages)
    ls = sum(p["lyrics"]["shown"] for p in pages)
    lg = sum(p["lyrics"]["gt_syllables"] for p in pages)
    secs = sorted(p["seconds"] for p in pages if p.get("seconds") is not None)
    def q(xs, f):   # nearest-rank percentile (counts are integers; no interpolation between two error counts)
        xs = sorted(xs)
        return float(xs[max(0, -(-len(xs) * f // 100) - 1)]) if xs else None
    vf = [v.get("wrong_octave_forgiven", v["wrong"]) for p in pages for v in p["voices"]]
    vc = [v.get("wrong_convention", v["wrong"]) for p in pages for v in p["voices"]]
    return {"pages": len(pages), "voices": len(vw), "gt_notes": gt,
            "octave_offset_voices": sum(1 for p in pages for v in p["voices"] if v.get("offset", 0) % 12 == 0 and v.get("offset", 0) != 0),
            "wrong_per_voice_median_octave_forgiven": median(vf) if vf else None, "wrong_per_voice_p90_octave_forgiven": q(vf, 90),
            "wrong_per_voice_median_convention": median(vc) if vc else None, "wrong_per_voice_p90_convention": q(vc, 90),
            "note_accuracy_pooled_convention": 1 - sum(p.get("page_wrong_convention", p["page_wrong"]) for p in pages) / gt if gt else None,
            "convention_voices": sum(1 for p in pages for v in p["voices"] if v.get("convention_shift", 0)),
            "wrong_per_voice_median": median(vw) if vw else None, "wrong_per_voice_p90": q(vw, 90), "wrong_per_voice_max": max(vw, default=None),
            "voices_zero_wrong": sum(1 for w in vw if w == 0) / len(vw) if vw else None,
            "wrong_per_page_median": median(pw) if pw else None, "wrong_per_page_p90": q(pw, 90),
            "note_accuracy_pooled": 1 - sum(pw) / gt if gt else None,
            "note_accuracy_pooled_capped": 1 - sum(min(p["page_wrong"], p["gt_notes"]) for p in pages) / gt if gt else None,
            "note_accuracy_page_median": median([p["note_accuracy"] for p in pages if p["note_accuracy"] is not None]) if pages else None,
            "lyric_accuracy_shown": sum(p["lyrics"]["right"] for p in pages) / ls if ls else None,
            "lyric_not_shown": sum(p["lyrics"]["missing"] for p in pages) / lg if lg else None,
            "seconds_median": median(secs) if secs else None, "seconds_p90": q(secs, 90), "seconds_max": secs[-1] if secs else None}


def transposed_by(row: dict) -> int | None:
    """If every matched voice (and keyboard line that has a constant offset) of the page is off by the same non-octave interval, the
    printed edition and the MusicXML are in different keys: a same-edition failure, not an engine error. Needs >= 2 constant-offset lines."""
    vs = row["voices"]
    if row.get("failed") or any(v["pred_line"] is None for v in vs):
        return None
    offs = [v["offset"] if v["offset_share"] >= 0.8 else None for v in vs] + list((row.get("keyboard") or {}).get("offsets", []))
    if len(offs) >= 2 and None not in offs and len(set(offs)) == 1 and offs[0] % 12 != 0:
        return offs[0]
    return None


def failed_page(gt_xml: bytes | str, error: str, seconds: float | None = None) -> dict:
    """Result row for a page the app did not return a score for: every ground-truth note is missing (never skipped)."""
    gl, ng = lines_of(parse_xml(gt_xml))
    voc = [l for l in gl if l.kind == "vocal"]
    if not voc:
        raise ScoreError("ground truth has no vocal lines")
    vs = [{"voice": l.id, "pred_line": None, "gt_notes": l.n_notes(), "wrong": l.n_notes(), "missing": l.n_notes(), "extra": 0, "pitch": 0,
           "duration": 0, "pitch_and_duration": 0, "onset_only": 0, "offset": 0, "offset_share": 0.0, "wrong_octave_forgiven": l.n_notes(), "by_measure": {}, "accuracy": 0.0 if l.n_notes() else None} for l in voc]
    n = sum(v["gt_notes"] for v in vs)
    syl = sum(len(x.lyrics) for l in voc for m in l.measures for x in m)
    return {"gt_measures": ng, "pred_measures": 0, "measures_matched": 0, "seconds": seconds, "voices": vs, "keyboard": None, "spurious_lines": 0,
            "spurious_notes": 0, "gt_notes": n, "page_wrong": n, "note_accuracy": 0.0, "max_voice_wrong": max(v["wrong"] for v in vs),
            "measure_info": [], "failed": error,
            "lyrics": {"gt_syllables": syl, "shown": 0, "right": 0, "missing": syl, "accuracy_shown": None, "not_shown": 1.0 if syl else None}}
