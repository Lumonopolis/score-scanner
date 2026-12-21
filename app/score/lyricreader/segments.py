"""Cut a line crop at its wide gaps (hymnal print: syllables spread to the notes, 3-6 em of paper between them).

The reader is trained on lines whose syllables are a few em apart; a 2,500 px crop with 275 px of paper between syllables is far outside that.
``split_wide_gaps`` finds the columns without ink in the line's x-height band, joins the small marks inside a gap (hyphens, extender lines) to the
syllable before them, and cuts at gaps wider than ``GAP_H`` times the crop height. Each segment crop keeps a margin of paper like a training line.
``LineReader.read`` reads every segment with all views and joins the readings in order (``join_readings``).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

GAP_H = 2.0        # a gap is wide when it is at least this many crop heights (the crop is ~1.25 em high: 2.5 em of paper); 1.2 cut words apart and read worse on the 9 hymnal lines (50 vs 37 errors of 77 at best view)
MARGIN_H = 0.5     # paper kept on both sides of a segment (crop heights), limited to half the gap
MARK_H = 0.15      # ink whose rows span less than this share of the crop height is a mark (hyphen, extender), not a letter
MARK_W = 1.5       # a mark wider than this (crop heights) is not a hyphen either; it is read as part of the next syllable's gap anyway
MIN_SEGMENT_H = 0.12  # a segment narrower than this (crop heights) is noise


@dataclass
class Segment:
    x0: int            # crop columns [x0, x1) of the segment including its paper margin
    x1: int
    ink0: int          # first ink column of the letters, and the column after the last one
    ink1: int
    hyphen_after: bool  # a hyphen-like mark sits in the gap after this segment (the line goes on within the word)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def ink_columns(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """(binary ink image without long horizontal rules, ink mask per column of the line's band, band rows)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = (cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1] > 0)
    rules = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(1.5 * h)), 1))) > 0
    binary = binary & ~rules  # staff lines, long extender lines
    prof = binary.sum(1).astype(np.float32)
    lo, hi = int(0.2 * h), max(int(0.2 * h) + 1, int(0.85 * h))
    peak = int(np.argmax(prof[lo:hi])) + lo
    dense = prof >= 0.35 * max(prof[peak], 1.0)
    a = b = peak
    while a > 0 and dense[a - 1]:
        a -= 1
    while b < h - 1 and dense[b + 1]:
        b += 1
    return binary, a, b


def split_wide_gaps(gray: np.ndarray, gap_h: float = GAP_H) -> list[Segment]:
    """Segments of a line crop (left to right). One segment covering the whole crop when no gap is wide enough (or nothing is found)."""
    h, w = gray.shape[:2]
    whole = [Segment(0, w, 0, w - 1, False)]
    if h < 8 or w < 3 * h:
        return whole
    binary, a, b = ink_columns(gray)
    pad = int(round(0.15 * h))
    band = binary[max(0, a - pad): min(h, b + 1 + pad)]
    col = band.sum(0) >= 1
    # remove isolated speckles: a cluster has to hold some ink
    clusters = []
    for x0, x1 in _runs(col):
        ys, xs = np.nonzero(binary[:, x0:x1])
        if len(ys) < max(4, 0.004 * h * h):
            continue
        clusters.append({"x0": x0, "x1": x1, "y0": int(ys.min()), "y1": int(ys.max()), "n": len(ys)})
    if len(clusters) < 2:
        return whole
    # tall ink = letters; flat ink (hyphens, extender lines) = marks
    for c in clusters:
        c["mark"] = (c["y1"] - c["y0"] + 1) < MARK_H * h and (c["x1"] - c["x0"]) < MARK_W * h
    letters = [c for c in clusters if not c["mark"]]
    if len(letters) < 2:
        return whole
    cur = [letters[0]]
    groups = []
    for prev, nxt in zip(letters, letters[1:]):
        if nxt["x0"] - prev["x1"] >= gap_h * h:
            groups.append((cur, prev, nxt))
            cur = [nxt]
        else:
            cur.append(nxt)
    if not groups:
        return whole
    groups.append((cur, None, None))
    bounds = [(members[0]["x0"], members[-1]["x1"]) for members, _, _ in groups]
    out = []
    m = int(round(MARGIN_H * h))
    for k, (ink0, ink1) in enumerate(bounds):
        left_gap = (ink0 - bounds[k - 1][1]) if k else 2 * m
        right_gap = (bounds[k + 1][0] - ink1) if k + 1 < len(bounds) else 2 * m
        marks = [c for c in clusters if c["mark"] and ink1 <= c["x0"] and c["x1"] <= (bounds[k + 1][0] if k + 1 < len(bounds) else w)
                 and c["y0"] < b - 0.1 * h]  # a hyphen sits above the baseline (an extender line is on it)
        hyphen = bool(marks) and k + 1 < len(bounds)
        right_ink = max([ink1] + [c["x1"] for c in marks]) if hyphen else ink1
        x0 = max(0, ink0 - min(m, left_gap // 2))
        x1 = min(w, right_ink + min(m, max(1, (right_gap - (right_ink - ink1)) // 2)))
        if ink1 - ink0 < MIN_SEGMENT_H * h:
            continue
        out.append(Segment(int(x0), int(x1), int(ink0), int(ink1), hyphen))
    return out if len(out) >= 2 else whole


def join_readings(parts: list[tuple[Segment, object]]):
    """Join the per-segment readings of ONE view (``parts``: [(segment, lyrics.Hyp or None)]) into one Hyp: syllables in order, positions as given by the parts,
    a hyphen set on the last syllable of a segment whose gap held a hyphen-like mark. A segment that gave no reading is skipped."""
    from scorescan.lyrics import Hyp
    syl, pos, marg, rawm, leaks, confs, minp = [], [], [], [], [], [], 1.0
    source = ""
    for seg, h in parts:
        if h is None:
            continue
        source = source or h.source
        s = list(h.syl)
        if seg.hyphen_after and s:
            s[-1] = (s[-1][0], True)
        syl += s
        pos += list(h.pos)
        marg += h.margins
        rawm += h.margins_raw
        leaks += h.leaks
        confs.append(h.conf)
        minp = min(minp, h.minp)
    if not syl:
        return None
    name = source.replace("crnn-", "crnn-seg-", 1)
    conf = float(np.exp(np.mean(np.log(np.maximum(confs, 1e-3)))))
    return Hyp(syl, name, "", conf, pos, minp=minp, margins=marg, leaks=leaks, margins_raw=rawm)
