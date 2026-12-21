"""Score preview with Verovio (MusicXML -> SVG pages)."""
from __future__ import annotations

import threading

import verovio

# Verovio's toolkit is not safe to create or use from several threads at once (Gradio runs handlers in a
# thread pool), and the font must be initialised explicitly with an absolute resource path.
_LOCK = threading.Lock()
_RESOURCES = verovio.toolkit().getResourcePath()


def render_svg(xml: bytes, width: int = 1500, scale: int = 45, max_pages: int = 12) -> list[str]:
    with _LOCK:
        tk = verovio.toolkit(False)
        tk.setResourcePath(_RESOURCES)
        if not tk.setOptions({"pageWidth": width, "pageHeight": 2200, "scale": scale, "adjustPageHeight": True,
                              "svgViewBox": True, "breaks": "auto", "footer": "none", "header": "none",
                              "font": "Leipzig"}):
            raise RuntimeError("Verovio rejected the options")
        if not tk.loadData(xml.decode("utf-8")):
            raise RuntimeError("Verovio could not load the MusicXML: " + tk.getLog()[-400:])
        n = tk.getPageCount()
        return [tk.renderToSVG(i) for i in range(1, min(n, max_pages) + 1)]
