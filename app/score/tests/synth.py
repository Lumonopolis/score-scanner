"""Build a constructed score page (image + matching MusicXML) with known lyrics, for tests."""
from __future__ import annotations

import cv2
import numpy as np
from lxml import etree

SP = 12  # staff space in pixels


def draw_staff(img, y_top, x0, x1):
    for i in range(5):
        cv2.line(img, (x0, y_top + i * SP), (x1, y_top + i * SP), 0, 2)


def make_page(syllable_rows, bars, notes_per_measure_x, width=1300, voice_top=100, gap=130):
    """One system: voice staff, then a piano pair. ``syllable_rows`` = list of (text, x) drawn under the voice staff.
    Returns the grayscale image."""
    img = np.full((620, width, 3), 255, np.uint8)[:, :, 0].copy()
    x0, x1 = bars[0], bars[-1]
    tops = [voice_top, voice_top + 4 * SP + gap, voice_top + 8 * SP + gap + 70]
    for t in tops:
        draw_staff(img, t, x0, x1)
    for b in bars:  # system line / barlines; across the piano pair only (as in print)
        cv2.line(img, (b, tops[1]), (b, tops[2] + 4 * SP), 0, 2)
        cv2.line(img, (b, tops[0]), (b, tops[0] + 4 * SP), 0, 2)
    cv2.line(img, (x0, tops[0]), (x0, tops[2] + 4 * SP), 0, 2)
    for xs in notes_per_measure_x:  # noteheads on the voice staff
        for x in xs:
            cv2.ellipse(img, (x, tops[0] + 2 * SP), (7, 5), -20, 0, 360, 0, -1)
            cv2.line(img, (x + 6, tops[0] + 2 * SP), (x + 6, tops[0] - 2 * SP), 0, 2)
    ly = tops[0] + 4 * SP + 3 * SP + 6
    for text, x in syllable_rows:
        cv2.putText(img, text, (x, ly), cv2.FONT_HERSHEY_DUPLEX, 0.9, 0, 2, cv2.LINE_AA)
    return img


def make_xml(measures: list[list[str]], fifths=0) -> bytes:
    """Voice part (1 staff) of quarter notes, one list of step names per measure, plus a 2-staff piano part."""
    root = etree.Element("score-partwise", version="3.1")
    pl = etree.SubElement(root, "part-list")
    for pid, name in (("P1", "Voice"), ("P2", "Piano")):
        sp = etree.SubElement(pl, "score-part", id=pid)
        etree.SubElement(sp, "part-name").text = name
    for pid in ("P1", "P2"):
        part = etree.SubElement(root, "part", id=pid)
        for mi, steps in enumerate(measures, start=1):
            m = etree.SubElement(part, "measure", number=str(mi))
            if mi == 1:
                a = etree.SubElement(m, "attributes")
                etree.SubElement(a, "divisions").text = "1"
                k = etree.SubElement(a, "key")
                etree.SubElement(k, "fifths").text = str(fifths)
                t = etree.SubElement(a, "time")
                etree.SubElement(t, "beats").text = str(len(steps))
                etree.SubElement(t, "beat-type").text = "4"
                if pid == "P2":
                    etree.SubElement(a, "staves").text = "2"
            for s in steps:
                n = etree.SubElement(m, "note")
                if pid == "P1":
                    p = etree.SubElement(n, "pitch")
                    etree.SubElement(p, "step").text = s
                    etree.SubElement(p, "octave").text = "4"
                else:
                    p = etree.SubElement(n, "pitch")
                    etree.SubElement(p, "step").text = "C"
                    etree.SubElement(p, "octave").text = "3"
                etree.SubElement(n, "duration").text = "1"
                etree.SubElement(n, "voice").text = "1"
                etree.SubElement(n, "type").text = "quarter"
                if pid == "P2":
                    etree.SubElement(n, "staff").text = "1"
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8")
