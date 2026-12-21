"""Note-level F1 per part after measure alignment.

A note is (midi pitch, onset, duration), onset/duration in quarter-note units
(Fraction, exact) with onset relative to the start of its measure. Rests, grace
notes and ties-as-merged are NOT special-cased: every non-grace, non-rest <note>
counts as written (tied notes count separately). Parts are paired by order.
Measures of the prediction are aligned to ground-truth measures with a
Needleman-Wunsch DP over note-multiset similarity, so a missed or hallucinated
measure costs only that measure instead of shifting the rest of the part.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction

_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
Note = tuple[int, Fraction, Fraction]


def _pitch(el: ET.Element) -> int:
    step = el.findtext("step")
    octave = el.findtext("octave")
    if step not in _STEP or octave is None:
        raise ValueError(f"bad <pitch>: step={step!r} octave={octave!r}")
    alter = el.findtext("alter")
    a = round(float(alter)) if alter else 0
    return 12 * (int(octave) + 1) + _STEP[step] + a


def part_measures(part: ET.Element) -> list[Counter]:
    """One Counter of notes per measure."""
    divisions = None
    out: list[Counter] = []
    for m in part.findall("measure"):
        notes: Counter = Counter()
        pos = Fraction(0)
        last_start = Fraction(0)
        for el in m:
            if el.tag == "attributes":
                d = el.findtext("divisions")
                if d:
                    divisions = Fraction(d)
            elif el.tag == "note":
                if divisions is None:
                    raise ValueError(f"measure {m.get('number')}: note before <divisions>")
                dur_t = el.findtext("duration")
                dur = Fraction(dur_t) / divisions if dur_t else Fraction(0)
                chord = el.find("chord") is not None
                start = last_start if chord else pos
                if not chord:
                    last_start = pos
                    pos += dur
                if el.find("rest") is not None or el.find("grace") is not None:
                    continue
                p = el.find("pitch")
                if p is None:
                    continue  # unpitched
                notes[(_pitch(p), start, dur)] += 1
            elif el.tag == "backup":
                pos -= Fraction(el.findtext("duration")) / divisions
            elif el.tag == "forward":
                pos += Fraction(el.findtext("duration")) / divisions
        out.append(notes)
    return out


def _sim(a: Counter, b: Counter) -> float:
    if not a and not b:
        return 0.5  # two empty measures match weakly (better than a gap)
    inter = sum((a & b).values())
    return inter / (sum(a.values()) + sum(b.values()) - inter)


def align_measures(gt: list[Counter], pred: list[Counter], gap: float = 0.0) -> list[tuple[int | None, int | None]]:
    """Global alignment; returns (gt_index|None, pred_index|None) pairs in order."""
    n, m = len(gt), len(pred)
    S = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        S[i][0] = S[i - 1][0] - gap
    for j in range(1, m + 1):
        S[0][j] = S[0][j - 1] - gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            S[i][j] = max(S[i - 1][j - 1] + _sim(gt[i - 1], pred[j - 1]),
                          S[i - 1][j] - gap, S[i][j - 1] - gap)
    i, j, path = n, m, []
    while i or j:
        if i and j and abs(S[i][j] - (S[i - 1][j - 1] + _sim(gt[i - 1], pred[j - 1]))) < 1e-12:
            path.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i and abs(S[i][j] - (S[i - 1][j] - gap)) < 1e-12:
            path.append((i - 1, None)); i -= 1
        else:
            path.append((None, j - 1)); j -= 1
    return path[::-1]


@dataclass
class PRF:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else (1.0 if not self.fn else 0.0)

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else (1.0 if not self.fp else 0.0)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def add(self, o: "PRF") -> None:
        self.tp += o.tp; self.fp += o.fp; self.fn += o.fn

    def as_dict(self) -> dict:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "precision": self.precision,
                "recall": self.recall, "f1": self.f1}


def score_part(gt: ET.Element | None, pred: ET.Element | None) -> PRF:
    g = part_measures(gt) if gt is not None else []
    p = part_measures(pred) if pred is not None else []
    r = PRF()
    for gi, pi in align_measures(g, p):
        gc = g[gi] if gi is not None else Counter()
        pc = p[pi] if pi is not None else Counter()
        tp = sum((gc & pc).values())
        r.tp += tp
        r.fn += sum(gc.values()) - tp
        r.fp += sum(pc.values()) - tp
    return r


def score_scores(gt_root: ET.Element, pred_root: ET.Element) -> dict:
    gp, pp = gt_root.findall("part"), pred_root.findall("part")
    per_part, total = [], PRF()
    for k in range(max(len(gp), len(pp))):
        r = score_part(gp[k] if k < len(gp) else None, pp[k] if k < len(pp) else None)
        total.add(r)
        per_part.append({"part": k, **r.as_dict()})
    return {"parts": per_part, "micro": total.as_dict(),
            "macro_f1": sum(x["f1"] for x in per_part) / len(per_part) if per_part else 0.0,
            "n_parts_gt": len(gp), "n_parts_pred": len(pp)}
