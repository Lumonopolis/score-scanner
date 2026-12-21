"""Constructed choir scores for tests: MusicXML shaped like OMR output (one part per printed staff, voices 1/2 with
stems) and matching drawn pages (staves, per-staff barlines, margin names, one lyric line)."""
from __future__ import annotations

import cv2
import numpy as np
from lxml import etree

SP = 12
NAMES_MIDI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def midi(p: str) -> int:  # "C5"
    return (int(p[-1]) + 1) * 12 + NAMES_MIDI[p[0]]


def _note(parent, pitch: str | None, dur=1, voice=1, stem=None, chord=False, staff=None, typ="quarter"):
    n = etree.SubElement(parent, "note")
    if chord:
        etree.SubElement(n, "chord")
    if pitch is None:
        etree.SubElement(n, "rest")
    else:
        p = etree.SubElement(n, "pitch")
        etree.SubElement(p, "step").text = pitch[0]
        etree.SubElement(p, "octave").text = pitch[-1]
    etree.SubElement(n, "duration").text = str(dur)
    etree.SubElement(n, "voice").text = str(voice)
    etree.SubElement(n, "type").text = typ
    if stem:
        etree.SubElement(n, "stem").text = stem
    if staff:
        etree.SubElement(n, "staff").text = str(staff)
    return n


def _attrs(m, clef, staves=None, octave=None, divisions=1):
    a = etree.SubElement(m, "attributes")
    etree.SubElement(a, "divisions").text = str(divisions)
    k = etree.SubElement(a, "key")
    etree.SubElement(k, "fifths").text = "0"
    t = etree.SubElement(a, "time")
    etree.SubElement(t, "beats").text = "4"
    etree.SubElement(t, "beat-type").text = "4"
    if staves:
        etree.SubElement(a, "staves").text = str(staves)
    clefs = clef if isinstance(clef, list) else [clef]
    for i, c in enumerate(clefs, start=1):
        ce = etree.SubElement(a, "clef", number=str(i)) if staves else etree.SubElement(a, "clef")
        sign, line = ("G", "2") if c.startswith("G") else ("F", "4") if c == "F" else ("C", "3")
        etree.SubElement(ce, "sign").text = sign
        etree.SubElement(ce, "line").text = line
        if c == "G8":
            etree.SubElement(ce, "clef-octave-change").text = "-1"


def score(parts: list[dict]) -> etree._Element:
    """parts: [{"name":..., "clef": "G"|"F"|"G8"|["G","F"], "staves": 1|2, "measures": [spec, ...]}] where a measure spec is
    {"v1": [pitch|None]*4, "v2": [...]|None, "stems": True, "chords": False, "staff2": {"v1":..,"v2":..}}."""
    root = etree.Element("score-partwise", version="3.1")
    pl = etree.SubElement(root, "part-list")
    for i, p in enumerate(parts, start=1):
        sp = etree.SubElement(pl, "score-part", id=f"P{i}")
        etree.SubElement(sp, "part-name").text = p.get("name", f"Part {i}") if p.get("name") is not None else ""
    for i, p in enumerate(parts, start=1):
        part = etree.SubElement(root, "part", id=f"P{i}")
        staves = p.get("staves", 1)
        for mi, spec in enumerate(p["measures"], start=1):
            m = etree.SubElement(part, "measure", number=str(mi))
            if mi == 1:
                _attrs(m, p["clef"], staves if staves > 1 else None)
            _fill(m, spec, staff=1 if staves > 1 else None)
            if staves > 1 and spec.get("staff2"):
                bk = etree.SubElement(m, "backup")
                etree.SubElement(bk, "duration").text = "4"
                _fill(m, spec["staff2"], staff=2)
    return root


def _fill(m, spec, staff):
    v1, v2 = spec.get("v1"), spec.get("v2")
    stems = spec.get("stems", True)
    chord_lower = spec.get("chord_lower")  # list parallel to v1: lower pitch sharing v1's stem
    for k, pch in enumerate(v1):
        _note(m, pch, voice=1, stem="up" if stems and pch else None, staff=staff)
        if chord_lower and chord_lower[k]:
            _note(m, chord_lower[k], voice=1, stem="up" if stems else None, chord=True, staff=staff)
    if v2:
        bk = etree.SubElement(m, "backup")
        etree.SubElement(bk, "duration").text = "4"
        for pch in v2:
            _note(m, pch, voice=2, stem="down" if stems and pch else None, staff=staff)


def to_bytes(root) -> bytes:
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8")


# ---- the same score as a drawn page

def draw_staff(img, y_top, x0, x1):
    for i in range(5):
        cv2.line(img, (x0, y_top + i * SP), (x1, y_top + i * SP), 0, 2)


def closed_page(bars, lyric_rows, labels=None, staves=2, width=1300, gap=110, piano_pair=False, lyric_below_bass=False):
    """One system: ``staves`` choir staves, each with its own barlines (not joined), a left system line, margin
    labels (list of text per staff or None), lyric text under the first staff. Optional piano pair (joined barlines)."""
    height = 60 + staves * (4 * SP + gap) + (2 * (4 * SP) + 80 if piano_pair else 0) + 100
    img = np.full((height, width), 255, np.uint8)
    x0, x1 = bars[0], bars[-1]
    tops = [60 + i * (4 * SP + gap) for i in range(staves)]
    for t in tops:
        draw_staff(img, t, x0, x1)
        for b in bars:
            cv2.line(img, (b, t), (b, t + 4 * SP), 0, 2)
    cv2.line(img, (x0, tops[0]), (x0, tops[-1] + 4 * SP), 0, 2)
    if piano_pair:
        pt = [tops[-1] + 4 * SP + gap, tops[-1] + 8 * SP + gap + 50]
        for t in pt:
            draw_staff(img, t, x0, x1)
        for b in bars:
            cv2.line(img, (b, pt[0]), (b, pt[1] + 4 * SP), 0, 2)
        cv2.line(img, (x0, pt[0]), (x0, pt[1] + 4 * SP), 0, 2)
    for t, lab in zip(tops, labels or []):
        if lab:
            cv2.putText(img, lab, (max(5, x0 - 20 - 14 * len(lab) - 10), t + 3 * SP), cv2.FONT_HERSHEY_DUPLEX, 0.8, 0, 2,
                        cv2.LINE_AA)
    ly = tops[-1 if lyric_below_bass else 0] + 4 * SP + 3 * SP + 6
    for text, x in lyric_rows:
        cv2.putText(img, text, (x, ly), cv2.FONT_HERSHEY_DUPLEX, 0.9, 0, 2, cv2.LINE_AA)
    return img
