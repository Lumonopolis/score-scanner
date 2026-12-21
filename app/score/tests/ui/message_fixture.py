"""A message as the app sends it to the player (``app.py: _msg``), made from files in the repository: the hymn scan, the score read
from it, tinted bars, and the bar-to-page mapping ``barmap`` makes from the scan itself.  Lets the player be tested end to end without
an OMR engine: the mapping and the player are the real ones, the score is the stored reading."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scorescan import barmap, doubts, lyrics  # noqa: E402

NAMES = ["Soprano", "Alto", "Tenor", "Bass"]
SLOTS = [[0], [0], [1], [1]]


def message(xml_path: Path, jpg: Path, flagged: dict[int, list] | None = None, n_measures: int | None = None, scan: int = 1) -> str:
    """``flagged``: bar -> list of kinds (the bar is tinted for every part), or bar -> (kinds, [part indexes]) for a doubt about those parts only."""
    xml = xml_path.read_text()
    g = cv2.imread(str(jpg), cv2.IMREAD_GRAYSCALE)
    n = n_measures or xml.count("<measure ") // 4
    rd = lyrics.PageReader(g, 2)
    plan = lyrics.PartPlan(SLOTS, [True] * 4, share=True, joined_bars=False)
    pm = barmap.map_page(1, g, rd, plan, n)
    d = doubts.Doubts()
    for bar, spec in (flagged or {}).items():
        kinds, parts = spec if isinstance(spec, tuple) else (spec, [None])
        for k in kinds:
            for p in parts:
                d.add(bar, k, p)
    msg = {"seq": 1, "kind": "final", "note": "Ready. Choose your part, then press play.", "scan": scan, "xml": xml, "doubts": d.as_dict(),
           "sources": barmap.as_message([pm], dict(zip(NAMES, SLOTS)))}
    return json.dumps(msg)
