"""Draw the clefs the glyph classifier (scorescan.clef.glyph_clef) compares against, with Verovio (LGPL, SMuFL font Leipzig, SIL OFL) and
Chromium, and store them as scorescan/data/clef_templates.npz.  Needs: pip install verovio playwright; the Chromium of Playwright.

    python tools/make_clef_templates.py [--chromium PATH]   (default: Playwright's own Chromium)
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scorescan import clef  # noqa: E402

CLEFS = {"G2": ("G", 2), "F4": ("F", 4), "C1": ("C", 1), "C2": ("C", 2), "C3": ("C", 3), "C4": ("C", 4)}


def xml(sign, line):
    return ('<?xml version="1.0"?><score-partwise version="3.1"><part-list><score-part id="P1"><part-name></part-name></score-part></part-list>'
            '<part id="P1"><measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key>'
            f'<clef><sign>{sign}</sign><line>{line}</line></clef></attributes><note><rest/><duration>4</duration></note></measure></part></score-partwise>')


def render_all(chromium):
    import verovio
    from playwright.sync_api import sync_playwright

    out = {}
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=chromium, args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 760, "height": 300}, device_scale_factor=2)
        for name, (sign, line) in CLEFS.items():
            tk = verovio.toolkit()
            tk.setOptions({"scale": 100, "pageWidth": 700, "pageHeight": 300, "adjustPageHeight": True})
            assert tk.loadData(xml(sign, line)), name
            pg.set_content('<html><body style="margin:0;background:#fff">' + tk.renderToSVG(1) + "</body></html>")
            png = pg.screenshot()
            g = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
            out[name] = (g < 128).astype(np.uint8) * 255
        b.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chromium", default=None)
    a = ap.parse_args()
    data = {}
    for name, ink in render_all(a.chromium).items():
        for k, v in clef.template_from_render(ink, name).items():
            data[f"{name}__{k}"] = v
        print(name, {k: v.shape for k, v in clef.template_from_render(ink, name).items()})
    np.savez_compressed(HERE.parent / "scorescan" / "data" / "clef_templates.npz", **data)


if __name__ == "__main__":
    main()
