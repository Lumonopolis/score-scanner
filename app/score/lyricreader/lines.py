"""Find the printed lyric lines of a strip (the band under a staff) without OCR: row-ink profile -> x-height bands -> crops.

A lyric line is a band of rows whose ink is dense (the x-height zone); ascenders and descenders make the profile fall off on both sides.
Stacked verses are separated at the profile's valleys. The crop is cut from the band the way the trainer's crops are cut:
about 0.9 em above the baseline and 0.35 em below it (em estimated from the x-height), so a part of the verse above / below can show.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

XH_PER_EM = 0.46  # x-height / em of the book faces (0.40-0.47)


@dataclass
class Band:
    y_top: int       # crop rows in strip coordinates
    y_bot: int
    baseline: float
    x_height: float
    x0: int          # ink extent
    x1: int


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask.tolist() + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    return out


def find_lines(strip: np.ndarray, sp: float, min_width_sp: float = 2.0) -> list[Band]:
    """``strip``: gray uint8 under a staff; ``sp``: staff space in pixels (scale of the page). Returns bands top to bottom."""
    if strip.ndim == 3:
        strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    h, w = strip.shape
    if h < 4 or w < 4:
        return []
    blur = cv2.GaussianBlur(strip, (3, 3), 0)
    binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1] > 0
    # long horizontal rules (staff remnants, ledger lines, slurs seen flat) are not text
    rules = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(6 * sp)), 1))) > 0
    binary = binary & ~rules
    prof = binary.sum(1).astype(np.float32)
    k = max(1, int(round(0.12 * sp)))
    prof = np.convolve(prof, np.ones(k) / k, mode="same")
    nz = prof[prof > 0]
    if len(nz) < 3:
        return []
    ref = float(np.percentile(nz, 95))
    bands: list[tuple[int, int]] = []
    for a, b in _runs(prof >= 0.3 * ref):
        # split a tall run (two verses with no empty row between them) at its profile minimum
        if b - a > 1.4 * sp:
            seg = prof[a:b]
            cut = int(np.argmin(seg[int(0.3 * len(seg)): int(0.7 * len(seg))])) + int(0.3 * len(seg)) + a
            bands += [(a, cut), (cut, b)]
        else:
            bands.append((a, b))
    merged: list[tuple[int, int]] = []
    for a, b in bands:
        if merged and a - merged[-1][1] < 0.18 * sp:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    out = []
    for a, b in merged:
        xh = b - a
        if xh < 0.2 * sp or xh > 1.5 * sp:
            continue
        cols = np.where(binary[max(0, a - int(0.3 * xh)): min(h, b + int(0.3 * xh))].any(0))[0]
        if len(cols) == 0 or cols[-1] - cols[0] < min_width_sp * sp:
            continue
        em = xh / XH_PER_EM
        base = float(b)
        out.append(Band(max(0, int(round(base - 0.9 * em))), min(h, int(round(base + 0.35 * em))), base, float(xh), int(cols[0]), int(cols[-1])))
    return out
