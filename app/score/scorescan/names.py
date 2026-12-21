"""Part names printed in the left margin of the first system ("Soprano.", "S. A.", "Piano", "Ten. Bass").

Each staff of the first system gets a crop between the page edge and the first staff line; the brace/bracket and
anything that spans the crop vertically is removed, the rest is OCR'd (Tesseract, word boxes). Texts that are not
voice names or keyboard names (a title, a tempo mark, noise) are kept in ``raw`` but not interpreted.
"""
from __future__ import annotations

import re

import cv2
import numpy as np
import pytesseract

from . import choir, layout


def margin_texts(gray: np.ndarray, staff: layout.Staff, langs: str = "eng") -> list[str]:
    """OCR candidates for the text left of a staff (different page-segmentation modes read short labels differently)."""
    sp = staff.space
    x1 = int(staff.x0 - 0.4 * sp)
    x0 = max(0, int(staff.x0 - 16 * sp))
    if x1 - x0 < 2.5 * sp:
        return []
    y0 = max(0, int(staff.top - 1.2 * sp))
    y1 = min(gray.shape[0], int(staff.bottom + 1.2 * sp))
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    _, b = cv2.threshold(cv2.GaussianBlur(crop, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    clean = np.full_like(b, 255)
    ink = 0
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if h >= 0.85 * b.shape[0] and w < 3 * sp:  # brace, bracket, barline: spans the whole crop
            continue
        if h > 3.5 * sp:
            continue
        clean[lab == i] = 0
        ink += area
    if ink < 0.15 * sp * sp:
        return []
    scale = max(1.0, 36.0 / max(sp, 1.0))
    big = cv2.resize(clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    out = []
    for cfg in ("--psm 6", "--psm 7", "--psm 11"):
        d = pytesseract.image_to_data(big, lang=langs, config=cfg, output_type=pytesseract.Output.DICT)
        words = [t.strip() for t, c in zip(d["text"], d["conf"]) if t.strip() and float(c) >= 40]
        if words:
            out.append(" ".join(words))
    return out


def read_labels(page: layout.Page, first_system: list[layout.Staff], langs: str = "eng") -> tuple[dict, dict]:
    """-> (labels, raw): slot -> voice names (possibly empty), slot -> raw OCR text."""
    labels, raw = {}, {}
    for slot, st in enumerate(first_system):
        cands = margin_texts(page.gray, st, langs)
        for t in cands:
            names = choir.parse_label(t)
            if names:
                labels[slot], raw[slot] = names, t
                break
        else:
            if cands:
                raw[slot] = cands[0]
    return labels, raw
