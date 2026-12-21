"""Pages drawn by Verovio from known MusicXML, with the true box of every measure: ground truth for ``scorescan.barmap``.

A page image made this way has exactly the bars of the score, in a layout a choral edition (CPDL) uses: open or closed
score, one to four staves per system, lyrics under the staves, one to four pages.  ``render`` returns, per page, the grey
image and the measure boxes read from the drawing itself (``getBoundingClientRect`` of every ``g.measure``)."""
from __future__ import annotations

import gzip
import os
from pathlib import Path

import cv2
import numpy as np
import verovio

CHROMIUM = os.environ.get("CHROMIUM_PATH", "")
HTML = "<!doctype html><body style='margin:0;background:#fff'>{svg}</body>"


def load(path: Path) -> str:
    data = path.read_bytes()
    return (gzip.decompress(data) if path.suffix == ".gz" else data).decode("utf-8")


def render(xml: str, page_w=2100, page_h=2970, scale=45, zoom=2.5, noise=0.0, blur=0.0, **opts) -> list[dict]:
    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": page_w, "pageHeight": page_h, "scale": scale, "footer": "none", "header": "auto", "breaks": "auto", "font": "Leipzig", **opts})
    if not tk.loadData(xml):
        raise RuntimeError("verovio could not load the score: " + tk.getLog()[-300:])
    svgs = [tk.renderToSVG(i + 1) for i in range(tk.getPageCount())]
    from playwright.sync_api import sync_playwright
    out = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROMIUM if CHROMIUM and Path(CHROMIUM).exists() else None, args=["--no-sandbox"])
        for svg in svgs:
            pg = b.new_page(viewport={"width": 100, "height": 100}, device_scale_factor=zoom)
            pg.set_content(HTML.format(svg=svg))
            size = pg.evaluate("(() => { const s = document.querySelector('svg'); const r = s.getBoundingClientRect(); return [r.width, r.height]; })()")
            pg.set_viewport_size({"width": int(size[0]), "height": int(size[1])})
            # a measure's box = its staff lines (barline to barline); the measure group itself also holds slurs and syllables that overhang
            boxes = pg.evaluate("""[...document.querySelectorAll('g.measure')].map(g => {
                let l = 1e9, r = -1e9, t = 1e9, b = -1e9;
                for (const p of g.querySelectorAll(':scope > g.staff > path')) { const q = p.getBoundingClientRect(); l = Math.min(l, q.left); r = Math.max(r, q.right); t = Math.min(t, q.top); b = Math.max(b, q.bottom); }
                return [l, r, t, b]; })""")
            png = pg.screenshot(full_page=False)
            pg.close()
            img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
            boxes = [[v * zoom for v in bx] for bx in boxes]
            if blur:
                img = cv2.GaussianBlur(img, (0, 0), blur)
            if noise:
                rng = np.random.default_rng(1)
                img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
            out.append({"gray": img, "boxes": boxes})
        b.close()
    return out
