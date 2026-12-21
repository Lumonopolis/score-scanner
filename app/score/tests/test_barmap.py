"""Bar n of the score <-> its box on the page image (``scorescan.barmap``).

Ground truth: pages drawn by Verovio from known MusicXML (CPDL-style: open and closed choral scores, voice and piano,
one to four systems staves, lyrics, one to four pages, some with noise and blur), where the true box of every measure is
read from the drawing.  Pass condition per bar: the mapped box covers the true bar (>= 85 % overlap in x, same system)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
pytest.importorskip("playwright")
pytest.importorskip("verovio")
import barmap_render as R  # noqa: E402
from scorescan import barmap, layout, lyrics, musicxml as mx  # noqa: E402

ENGRAVE = HERE / "data" / "engrave"
SMOKE = HERE.parents[2] / "omr" / "baselines" / "smoke" / "gt"


def plan_for(xml: str) -> lyrics.PartPlan:
    """The plan the pipeline makes: a part with one staff is a voice, with two a keyboard; closed scores are not drawn here."""
    root = mx.parse(xml.encode())
    plan = lyrics.default_plan(root)
    kb_last = len(plan.slots[-1]) >= 2
    return lyrics.PartPlan(plan.slots, plan.voice, share=len(plan.slots) > 1 and all(plan.voice), joined_bars=kb_last or not all(plan.voice))


CASES = [  # (id, source, render options)
    ("hymn-018-4staff", ENGRAVE / "bcb1922-018-hail-jesu-christ.musicxml.gz", {}),
    ("hymn-015-narrow", ENGRAVE / "bcb1922-015-all-my-heart.musicxml.gz", {"page_w": 1700, "scale": 42}),
    ("hymn-020-noise", ENGRAVE / "bcb1922-020-morning-star.musicxml.gz", {"noise": 14.0, "blur": 0.8}),
    ("hymn-048-wide", ENGRAVE / "bcb1922-048-o-come-and-mourn.musicxml.gz", {"page_w": 2400, "page_h": 2600, "scale": 38}),
    ("evh-l108", ENGRAVE / "evh-l108.musicxml.gz", {}),
    ("evh-l168-small", ENGRAVE / "evh-l168.musicxml.gz", {"scale": 36}),
    ("evh-l278", ENGRAVE / "evh-l278.musicxml.gz", {"blur": 0.6}),
    ("evh-l284", ENGRAVE / "evh-l284.musicxml.gz", {"page_w": 1900}),
    ("evh-l30", ENGRAVE / "evh-l30.musicxml.gz", {"noise": 10.0}),
    ("evh-l360", ENGRAVE / "evh-l360.musicxml.gz", {"page_w": 2200, "scale": 40}),
    ("evh-l361-long", ENGRAVE / "evh-l361.musicxml.gz", {"page_h": 1700}),   # its last page is one 2-bar system, too short for the layout step: reported as unmapped
    ("evh-l375", ENGRAVE / "evh-l375.musicxml.gz", {}),
    ("lied-forelle-voice-piano", SMOKE / "forelle-d550d-p1.musicxml", {}),
    ("lied-schumann-voice-piano", SMOKE / "cschumann-op13-1-p1.musicxml", {"scale": 40}),
]


def mapped_boxes(maps):
    """bar -> (page, x0, x1, y0, y1) in page pixels, from the strips (the inverse of the cut)."""
    out, bar = {}, 0
    for pm in maps:
        if pm.status != "ok":
            for _ in range(pm.n_measures):
                bar += 1
                out[bar] = None
            continue
        for st in pm.strips:
            x0, y0, k = st.origin
            for i in range(len(st.bar_xs) - 1):
                bar += 1
                out[bar] = (pm.page, st.bar_xs[i] / k + x0, st.bar_xs[i + 1] / k + x0, y0, y0 + st.h / k)
    return out


def check_source(path: Path, **opts) -> tuple[int, int, list]:
    xml = R.load(path)
    pages = R.render(xml, **opts)
    plan = plan_for(xml)
    total = sum(len(p["boxes"]) for p in pages)
    assert total == len(mx.parse(xml.encode()).find("part").findall("measure")), "the drawing has the score's measures"
    maps = []
    for i, p in enumerate(pages, start=1):
        try:
            rd = lyrics.PageReader(p["gray"], sum(len(s) for s in plan.slots))
        except layout.LayoutError:   # what the pipeline does: no reader, the page is reported as not mappable
            rd = None
        maps.append(barmap.map_page(i, p["gray"], rd, plan, len(p["boxes"])))
    got = mapped_boxes(maps)
    truth, bar, wrong, matched = {}, 0, [], 0
    for i, p in enumerate(pages, start=1):
        for l, r, t, b in p["boxes"]:
            bar += 1
            truth[bar] = (i, l, r, t, b)
    for n, t in truth.items():
        g = got[n]
        if g is None:
            continue
        matched += 1
        ov = max(0.0, min(g[2], t[2]) - max(g[1], t[1])) / max(1.0, t[2] - t[1])
        same_system = g[0] == t[0] and g[3] <= (t[3] + t[4]) / 2 <= g[4]
        if ov < 0.85 or not same_system:
            wrong.append((n, round(ov, 2), same_system))
    return len(truth), matched, wrong


@pytest.mark.parametrize("name,path,opts", CASES, ids=[c[0] for c in CASES])
def test_bar_boxes_match_the_measure_numbers(name, path, opts):
    if not path.exists():
        pytest.skip(f"{path.name} is not in this checkout (the OpenScore Lieder smoke pages are kept out of the public repository)")
    n, matched, wrong = check_source(path, **opts)
    assert not wrong, f"{name}: bars mapped to the wrong place: {wrong}"
    assert matched >= n - (1 if "long" in name else 0), f"{name}: only {matched} of {n} bars could be mapped (the rest reported as unmatched)"


def test_an_unmatched_page_is_reported_not_guessed():
    """A page whose image has another number of bars than the score must not get bar boxes (a crop of the wrong bar is worse than none)."""
    xml = R.load(ENGRAVE / "bcb1922-018-hail-jesu-christ.musicxml.gz")
    p = R.render(xml)[0]
    plan = plan_for(xml)
    rd = lyrics.PageReader(p["gray"], 4)
    pm = barmap.map_page(1, p["gray"], rd, plan, len(p["boxes"]) + 3)
    assert pm.status == "unmatched" and "different number of bars" in pm.reason and not pm.strips and pm.page_jpeg
    boxes = barmap.bar_boxes([pm])
    assert len(boxes) == len(p["boxes"]) + 3 and all(b["unmatched"] for b in boxes)
