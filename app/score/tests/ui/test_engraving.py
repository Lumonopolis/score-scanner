"""Engraving at phone and desktop width: lyric text must not overlap, notes and words must be readable.

Fixtures (tests/data/engrave, made by tools/make_engrave_fixtures.py): the 4 sample pages and the first 10 clean pages as the
app reads them, with a permissive lyric gate and, where a page has (almost) no lyrics, two verses of syllables of very
different widths put under the real notes - the worst case for overlapping text.  The page is drawn by the real player in
headless Chromium; every lyric syllable's text box is read back from the rendered SVG (getBoundingClientRect, in screen px).

Box = the text's layout box shrunk by 10 % at the top and the bottom: that is the line gap, not ink (the stacked verses of
Verovio's own layout touch at that level; letters never do).  Horizontally the full box counts.
"""
import functools
import gzip
import http.server
import os
import socketserver
import threading
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHROMIUM = os.environ.get("CHROMIUM_PATH", "")
FIXTURES = sorted((ROOT / "tests" / "data" / "engrave").glob("*.musicxml.gz"))
# a phone draws my part alone by default (view "part") and the full score when asked ("phone-full"); wider screens draw the full score
CASES = {"phone": (390, None), "phone-full": (390, "full"), "tablet": (768, None), "desktop": (1280, None)}

MEASURE_JS = """
() => {
  const px = (e) => { const svg = e.ownerSVGElement, vb = svg.viewBox.baseVal; return svg.getBoundingClientRect().width / vb.width; };
  const boxes = [];
  for (const g of document.querySelectorAll('.sp-score g.syl')) {
    const t = g.querySelector(':scope > text'); if (!t) continue;
    const txt = t.textContent.replace(/\\s+/g, ' ').trim(); if (!txt) continue;
    const r = t.getBoundingClientRect(), sys = g.closest('g.system');
    boxes.push({ x0: r.left, x1: r.right, y0: r.top + 0.1 * r.height, y1: r.bottom - 0.1 * r.height, txt, sys: sys ? sys.id : '', h: r.height });
  }
  const pairs = [];
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
    const a = boxes[i], b = boxes[j]; if (a.sys !== b.sys) continue;
    const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0), oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
    if (ox > 0.5 && oy > 0.5) pairs.push([a.txt, b.txt, +ox.toFixed(1), +oy.toFixed(1)]);
  }
  // inside the page: no syllable beyond the score's left or right edge
  const wrap = document.querySelector('.sp-scorewrap').getBoundingClientRect();
  const outside = boxes.filter((b) => b.x0 < wrap.left - 1 || b.x1 > wrap.right + 1).map((b) => b.txt);
  // note size: distance between the first two lines of the first staff, in px
  const lines = [...document.querySelectorAll('.sp-score g.staff')[0].querySelectorAll(':scope > path')].slice(0, 2)
    .map((p) => +p.getAttribute('d').match(/M\\d+ (\\d+)/)[1]);
  const staffSpace = (lines[1] - lines[0]) * px(document.querySelector('.sp-score g.staff'));
  const sizes = boxes.map((b) => b.h).sort((a, b) => a - b);
  return { n: boxes.length, pairs, outside, staffSpace, lyricHeight: sizes[Math.floor(sizes.length / 2)] || 0, nudge: scorePlayer.engrave.lyrics, tier: scorePlayer.engrave.tier,
           scrollW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth };
}
"""


@pytest.fixture(scope="module")
def server():
    class Q(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), functools.partial(Q, directory=str(ROOT)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROMIUM if CHROMIUM and Path(CHROMIUM).exists() else None, args=["--no-sandbox"])
        yield b
        b.close()


def measure(browser, server, width, view=None):
    ctx = browser.new_context(viewport={"width": width, "height": 844})
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "404" not in m.text else None)   # (favicon) e.g. Verovio: "Unsupported option"
    page.goto(f"{server}/static/score_player/demo.html")
    page.wait_for_function("window.scorePlayer && scorePlayer.tk && scorePlayer.audio.synth", timeout=60000)
    if view:
        page.evaluate("v => { scorePlayer.viewChoice = v; }", view)
    out = {}
    for f in FIXTURES:
        page.evaluate("x => scorePlayer.update(x)", gzip.decompress(f.read_bytes()).decode())
        page.wait_for_function("scorePlayer.measures.length > 0 && scorePlayer.xml", timeout=60000)
        page.wait_for_timeout(150)
        out[f.name.split(".")[0]] = page.evaluate(MEASURE_JS)
    ctx.close()
    assert not errors, errors
    return out


@pytest.fixture(scope="module")
def results(browser, server):
    assert len(FIXTURES) == 14, "tests/data/engrave: run tools/make_engrave_fixtures.py"
    return {name: measure(browser, server, w, view) for name, (w, view) in CASES.items()}


@pytest.mark.parametrize("case", list(CASES))
def test_no_lyric_text_boxes_intersect(results, case):
    tier = case.split("-")[0]
    for page_id, r in results[case].items():
        assert r["tier"] == tier
        assert r["n"] > (10 if case == "phone" else 20), (page_id, "fixture has no lyrics to test")
        assert not r["pairs"], (case, page_id, r["pairs"][:5])
        assert not r["outside"], (case, page_id, r["outside"][:5])
        assert r["nudge"]["stuck"] == 0, (case, page_id, r["nudge"])


@pytest.mark.parametrize("case", list(CASES))
def test_notes_and_words_are_readable(results, case):
    floor_space = {"phone": 9.0, "phone-full": 7.5, "tablet": 8.0, "desktop": 7.2}[case]    # px between staff lines (the full score on a phone is an overview)
    for page_id, r in results[case].items():
        assert r["staffSpace"] >= floor_space, (case, page_id, r["staffSpace"])
        assert r["lyricHeight"] >= 12.5, (case, page_id, r["lyricHeight"])  # layout-box height of a syllable: about a 12 px font
        assert r["scrollW"] <= r["clientW"] + 1, (case, page_id, "horizontal scroll")


def test_nudging_stays_small_on_the_real_pages_at_phone_width(results):
    """A syllable is moved to clear its neighbour, never far from its note: real lyric pages stay within 40 px."""
    for page_id in ("bcb1922-015-all-my-heart", "bcb1922-018-hail-jesu-christ", "bcb1922-048-o-come-and-mourn"):
        assert results["phone"][page_id]["nudge"]["maxShiftPx"] <= 40, results["phone"][page_id]["nudge"]


def test_without_the_nudge_the_fixtures_do_overlap(browser, server):
    """The check is not vacuous: with the nudging switched off the same pages have overlapping lyric boxes at phone width."""
    ctx = browser.new_context(viewport={"width": 390, "height": 844})
    page = ctx.new_page()
    page.goto(f"{server}/static/score_player/demo.html")
    page.wait_for_function("window.scorePlayer && scorePlayer.tk && scorePlayer.audio.synth", timeout=60000)
    page.evaluate("scorePlayer._nudgeLyrics = () => ({ rows: 0, moved: 0, maxShiftPx: 0, stuck: 0 }); scorePlayer.viewChoice = 'full'")
    f = next(x for x in FIXTURES if "018" in x.name)
    page.evaluate("x => scorePlayer.update(x)", gzip.decompress(f.read_bytes()).decode())
    page.wait_for_function("scorePlayer.measures.length > 0 && scorePlayer.xml", timeout=60000)
    page.wait_for_timeout(150)
    r = page.evaluate(MEASURE_JS)
    ctx.close()
    assert r["pairs"], "expected overlaps without the nudge"


@pytest.mark.parametrize("width", [390, 1280])
def test_alto_hyphens_clear_both_syllables(browser, server, width):
    phone = width == 390
    page = browser.new_page(viewport={"width": width, "height": 844}, has_touch=phone, is_mobile=phone)
    page.goto(f"{server}/static/score_player/demo.html")
    page.wait_for_function("window.scorePlayer && scorePlayer.tk && scorePlayer.audio.synth")
    fixture = next(f for f in FIXTURES if "all-my-heart" in f.name)
    page.evaluate("x => scorePlayer.update(x)", gzip.decompress(fixture.read_bytes()).decode())
    choose = page.tap if phone else page.click
    choose(".sp-voice[data-part=Alto]")
    if not phone:
        choose(".sp-full")
    page.wait_for_function("scorePlayer.view === 'part'")
    for start, end in [("Sweet", "est"), ("sing", "ing"), ("ring", "ing")]:
        syllable = page.locator(".sp-score g.syl").filter(has_text=start).first
        following = syllable.locator("xpath=following::*[name()='g' and @class='syl'][1]")
        assert following.text_content().strip() == end
        dash = syllable.locator("rect")
        assert dash.count() == 1, (width, start)
        left, mark, right = (el.bounding_box() for el in (syllable.locator("text"), dash, following.locator("text")))
        assert mark["width"] >= 2 and mark["height"] > 0
        assert left["x"] + left["width"] < mark["x"] < right["x"] - mark["width"]
    page.context.close()
