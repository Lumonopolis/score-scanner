"""Rhythm-aware evaluation of a recognised voice against ground truth.

Reuses the benchmark's note-level F1 machinery (``omr/bench/metrics/note_f1.py``: notes as (pitch, onset, duration) per
measure, Needleman-Wunsch measure alignment, micro F1) and adds

* a transposition (the page is printed in another key than the ground truth) and a duration scale (the page writes
  half notes where the ground truth writes quarters, same bar count), estimated from the data, and
* an error typing per aligned measure: wrong duration, missing note, extra rest (a rest where the ground truth has a
  note), extra note, wrong pitch, missing / extra measure.
"""
from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path

BENCH = Path(__file__).resolve().parents[3] / "omr" / "bench" / "metrics" / "note_f1.py"
_nf = None


def bench():
    """The benchmark's note_f1 module, loaded from the repository (it is stdlib-only)."""
    global _nf
    if _nf is None:
        if not BENCH.exists():
            raise FileNotFoundError(f"benchmark metrics not found at {BENCH}")
        spec = importlib.util.spec_from_file_location("sp_bench_note_f1", BENCH)
        _nf = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = _nf  # dataclasses look the module up by name
        spec.loader.exec_module(_nf)
    return _nf


def to_et(el) -> ET.Element:
    """lxml element -> xml.etree element (the benchmark code uses the stdlib tree)."""
    from lxml import etree
    return ET.fromstring(etree.tostring(el))


def measure_rests(part: ET.Element) -> list[list[tuple[Fraction, Fraction]]]:
    """Per measure: rests as (onset, duration) in quarter notes (same walk as ``note_f1.part_measures``)."""
    return [r for r, _ in measure_rests_lengths(part)]


def measure_rests_lengths(part: ET.Element) -> list[tuple[list[tuple[Fraction, Fraction]], Fraction]]:
    """Per measure: (rests as (onset, duration), length = longest extent) in quarter notes."""
    divisions = None
    out = []
    for m in part.findall("measure"):
        rests = []
        pos = Fraction(0)
        last = Fraction(0)
        longest = Fraction(0)
        for el in m:
            if el.tag == "attributes" and el.findtext("divisions"):
                divisions = Fraction(el.findtext("divisions"))
            elif el.tag == "note":
                dur = Fraction(el.findtext("duration") or 0) / divisions
                chord = el.find("chord") is not None
                start = last if chord else pos
                if not chord:
                    last = pos
                    pos += dur
                if el.find("rest") is not None and el.find("grace") is None:
                    rests.append((start, dur))
            elif el.tag == "backup":
                pos -= Fraction(el.findtext("duration")) / divisions
            elif el.tag == "forward":
                pos += Fraction(el.findtext("duration")) / divisions
            longest = max(longest, pos)
        out.append((rests, longest))
    return out


def canonical(notes: list[Counter], rests: list, lengths: list[Fraction]):
    """Merge neighbouring short measures that together fill a bar, so editions that print a barline in a different
    place (a double bar after a fermata, a split phrase) compare bar for bar. Applied identically to both sides."""
    bar = max(lengths) if lengths else Fraction(0)
    n2, r2, l2 = [], [], []
    i = 0
    while i < len(notes):
        if i + 1 < len(notes) and lengths[i] < bar and lengths[i + 1] < bar and lengths[i] + lengths[i + 1] == bar:
            c = Counter(notes[i])
            for (p, o, d), k in notes[i + 1].items():
                c[(p, o + lengths[i], d)] += k
            n2.append(c)
            r2.append(rests[i] + [(o + lengths[i], d) for o, d in rests[i + 1]])
            l2.append(bar)
            i += 2
        else:
            n2.append(notes[i]); r2.append(rests[i]); l2.append(lengths[i])
            i += 1
    return n2, r2, l2


def _total(ms: list[Counter]) -> Fraction:
    return sum((d * c for m in ms for (_, _, d), c in m.items()), Fraction(0))


def estimate_scale(gt: list[Counter], pred: list[Counter]) -> Fraction:
    """Factor to multiply predicted durations by to match the ground truth's unit (a power of two)."""
    tg, tp = _total(gt), _total(pred)
    if not tg or not tp:
        return Fraction(1)
    best = min((Fraction(2) ** k for k in range(-3, 4)), key=lambda s: abs(float(tp * s / tg) - 1.0))
    return best


def estimate_transposition(gt: list[Counter], pred: list[Counter]) -> int:
    """Semitone shift of the ground truth that best matches the predicted pitch bag (0 when nothing beats 0)."""
    g = Counter(p for m in gt for (p, _, _), c in m.items() for _ in range(c))
    q = Counter(p for m in pred for (p, _, _), c in m.items() for _ in range(c))
    best = max(range(-12, 13), key=lambda s: (sum((Counter({k + s: v for k, v in g.items()}) & q).values()), -abs(s)))
    return best


def _shift(ms, shift, scale, drop_pitch=False):
    out = []
    for m in ms:
        c = Counter()
        for (p, o, d), n in m.items():
            c[(0 if drop_pitch else p + shift, o * scale, d * scale)] += n
        out.append(c)
    return out


def classify(gt_notes: Counter, pred_notes: Counter, pred_rests: list) -> Counter:
    """Error types of one aligned measure (counts of notes). Exact (pitch, onset, duration) matches are removed first."""
    g = Counter(gt_notes)
    p = Counter(pred_notes)
    common = g & p
    g.subtract(common)
    p.subtract(common)
    g = +g
    p = +p
    errs: Counter = Counter()

    def take(pred_key):
        p[pred_key] -= 1
        if p[pred_key] <= 0:
            del p[pred_key]

    for (gp, go, gd), n in list(g.items()):
        for _ in range(n):
            hit = next((k for k in p if k[1] == go and k[0] == gp), None)  # same pitch + onset, other duration
            if hit:
                errs["wrong_duration"] += 1
                take(hit)
                continue
            hit = next((k for k in p if k[1] == go and k[2] == gd), None)  # same onset + duration, other pitch
            if hit:
                errs["wrong_pitch"] += 1
                take(hit)
                continue
            hit = next((k for k in p if k[1] == go), None)  # same onset, both differ
            if hit:
                errs["wrong_duration"] += 1
                take(hit)
                continue
            if any(r0 <= go < r0 + rd for r0, rd in pred_rests):
                errs["extra_rest"] += 1
            else:
                errs["missing_note"] += 1
    if sum(p.values()):
        errs["extra_note"] += sum(p.values())
    return errs


def evaluate_voice(gt_part: ET.Element, pred_part: ET.Element, transpose: int | None = None,
                   scale: Fraction | None = None) -> dict:
    """Note F1 (pitch+onset+duration), rhythm F1 (onset+duration) and typed measure errors of one voice."""
    nf = bench()
    g = nf.part_measures(gt_part)
    p = nf.part_measures(pred_part)
    gl = [l for _, l in measure_rests_lengths(gt_part)]
    pr = measure_rests_lengths(pred_part)
    rests, pl = [r for r, _ in pr], [l for _, l in pr]
    sc = scale if scale is not None else estimate_scale(g, p)
    tr = transpose if transpose is not None else estimate_transposition(g, _shift(p, 0, sc))
    gs = _shift(g, tr, Fraction(1))
    ps = _shift(p, 0, sc)
    ps_rests = [[(o * sc, d * sc) for o, d in ms] for ms in rests]
    gs, _, _ = canonical(gs, [[] for _ in gs], gl)
    ps, ps_rests, _ = canonical(ps, ps_rests, [x * sc for x in pl])
    full, rhy = nf.PRF(), nf.PRF()
    errors: Counter = Counter()
    bad_measures: Counter = Counter()
    exact = 0
    pairs = nf.align_measures(gs, ps)
    per_measure = []
    for gi, pi in pairs:
        gc = gs[gi] if gi is not None else Counter()
        pc = ps[pi] if pi is not None else Counter()
        tp = sum((gc & pc).values())
        full.tp += tp
        full.fn += sum(gc.values()) - tp
        full.fp += sum(pc.values()) - tp
        gr = _shift([gc], 0, Fraction(1), True)[0]
        pr = _shift([pc], 0, Fraction(1), True)[0]
        t2 = sum((gr & pr).values())
        rhy.tp += t2
        rhy.fn += sum(gr.values()) - t2
        rhy.fp += sum(pr.values()) - t2
        if gi is None:
            errors["extra_measure"] += 1
            bad_measures["extra_measure"] += 1
            per_measure.append((gi, pi, {"extra_measure": 1}))
            continue
        if pi is None:
            errors["missing_measure"] += 1
            bad_measures["missing_measure"] += 1
            per_measure.append((gi, pi, {"missing_measure": 1}))
            continue
        e = classify(gc, pc, ps_rests[pi])
        per_measure.append((gi, pi, dict(e)))
        if gc == pc:
            exact += 1
        for k, v in e.items():
            if v:
                errors[k] += v
                bad_measures[k] += 1
    # a measure whose rhythm (onset, duration) agrees with the ground truth, whatever the pitches
    rhythm_exact = sum(1 for gi, pi, _ in per_measure
                       if gi is not None and pi is not None and
                       _shift([gs[gi]], 0, Fraction(1), True)[0] == _shift([ps[pi]], 0, Fraction(1), True)[0])
    return {"note_f1": round(full.f1, 3), "rhythm_f1": round(rhy.f1, 3), "scale": str(sc), "transpose": tr,
            "gt_measures": len(gs), "pred_measures": len(ps), "measures_exact": exact,
            "measures_rhythm_exact": rhythm_exact,
            "errors_notes": dict(errors), "errors_measures": dict(bad_measures), "per_measure": per_measure}
