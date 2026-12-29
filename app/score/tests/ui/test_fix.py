"""Check a bar against your page and fix it (static/score_player: bar sheet, edit.js), in headless Chromium, desktop 1280x800 and
phone 390x844.  The message the player gets is the app's own (``message_fixture``): the real hymn scan, the stored reading of it, tinted
bars, and the bar-to-page mapping made by ``scorescan.barmap`` from the scan.  No OMR engine is involved; the player and the mapping are real.

Flow (both sizes): open a tinted bar, compare with the crop of the page, fix a pitch and a length, hear it, undo, mark as checked, download
the MusicXML and read the fix in it.  Every step takes a screenshot (tests/ui/screenshots/fix-*.png)."""
import functools
import http.server
import os
import re
import socketserver
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import sync_playwright  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import message_fixture as MF  # noqa: E402

CHROMIUM = os.environ.get("CHROMIUM_PATH", "")
SHOTS = HERE / "screenshots"
XML = ROOT / "tests" / "data" / "player" / "hail-jesu-christ.musicxml"
JPG = ROOT / "tests" / "data" / "satb" / "bcb1922-018-hail-jesu-christ.jpg"
FLAGGED = {3: ["vote"], 7: (["length"], [1]), 11: ["lyrics"]}      # bar 7 only for the Alto (part index 1)
SIZES = {"desktop": dict(viewport={"width": 1280, "height": 800}),
         "mobile": dict(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)}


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
def message():
    return MF.message(XML, JPG, FLAGGED)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROMIUM if CHROMIUM and Path(CHROMIUM).exists() else None,
                               args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
        yield b
        b.close()


def open_player(browser, server, message, size):
    ctx = browser.new_context(accept_downloads=True, **SIZES[size])
    page = ctx.new_page()
    page.errors = []
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.on("console", lambda m: page.errors.append(m.text) if m.type == "error" and "404" not in m.text else None)
    page.route(lambda u: u.endswith("/__msg__") and "?" not in u, lambda r: r.fulfill(body=message, content_type="application/json"))
    page.goto(f"{server}/static/score_player/demo.html?message=/__msg__")
    page.wait_for_selector(".sp-play:not([disabled])", timeout=30000)
    return page


def shot(page, size, name):
    SHOTS.mkdir(exist_ok=True)
    page.screenshot(path=str(SHOTS / f"fix-{size}-{name}.png"))


def dbg(page):
    return page.evaluate("scorePlayer.debug()")


def tap_center(page, selector):
    """A finger on the middle of the element (touch on the phone, click on the desktop), after scrolling it into view."""
    page.locator(selector).first.scroll_into_view_if_needed()
    box = page.locator(selector).first.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    if page.evaluate("'ontouchstart' in window"):
        page.touchscreen.tap(x, y)
    else:
        page.mouse.click(x, y)


def tap(page, selector):
    page.locator(selector).first.scroll_into_view_if_needed()
    page.locator(selector).first.tap() if page.evaluate("'ontouchstart' in window") else page.locator(selector).first.click()


def notes_of(xml: str, part: int, measure: int):
    """[(step, alter, octave, quarters, type)] of one part's measure (the n-th), chords ignored; lengths in quarter notes so a score
    whose divisions the editor scaled still compares equal."""
    from lxml import etree
    root = etree.fromstring(xml.encode())
    pe = root.findall("part")[part]
    div = float(pe.find(".//divisions").text)
    m = pe.findall("measure")[measure - 1]
    out = []
    for n in m.findall("note"):
        p = n.find("pitch")
        out.append((None if p is None else p.findtext("step"), None if p is None else p.findtext("alter"), None if p is None else int(p.findtext("octave")),
                    int(n.findtext("duration")) / div, n.findtext("type")))
    return out


@pytest.mark.parametrize("size", ["desktop", "mobile"])
def test_check_and_fix_flow(browser, server, message, size, tmp_path):
    p = open_player(browser, server, message, size)
    d = dbg(p)
    assert d["sources"]["matched"] == 14 and d["bars"] == 14
    # the counter: bars to check in my part (Soprano): 3 and 11; bar 7 is the Alto's
    assert d["flagged"] == [3, 11] and d["doubtBoxes"] == 2
    if size == "desktop":
        tap(p, ".sp-checks > summary")
    assert "2 bars to check in Soprano" in p.text_content(".sp-legend")
    tap(p, ".sp-voice[data-part=Alto]")
    assert dbg(p)["flagged"] == [3, 7, 11] and "3 bars to check in Alto" in p.text_content(".sp-legend")
    tap(p, ".sp-voice[data-part=Soprano]")
    p.wait_for_function("scorePlayer.debug().flagged.length === 2")
    shot(p, size, "01-tinted-bars")

    # 1. a tinted bar opens its close-up at once: your page next to the engraved bar
    tap_center(p, ".sp-doubtbox[data-bar='3']")
    p.wait_for_selector(".sp-sheet:not([hidden])")
    p.wait_for_function("scorePlayer.lastCrop && scorePlayer.lastCrop.bar === 3")
    assert "Bar 3" in p.inner_text(".sp-sheet-title") and p.inner_text(".sp-note-text") == "Readings disagree"
    crop = p.evaluate("scorePlayer.lastCrop")
    assert crop["key"] == "p1s0" and not crop["page"] and crop["w"] >= 200 and crop["h"] >= 90   # readable: at least 200 x 90 css px
    ink = p.evaluate("(() => { const c = document.querySelector('.sp-src-canvas'); const g = c.getContext('2d'); const d = g.getImageData(0, 0, c.width, c.height).data; let dark = 0; for (let i = 0; i < d.length; i += 4) if (d[i] < 110) dark++; return dark / (d.length / 4); })()")
    assert 0.02 < ink < 0.5, ink                                                     # the canvas holds music, not white or black
    assert p.locator(".sp-eng-svg svg g.note").count() >= 2 and p.locator(".sp-selbox").count() == 1
    shot(p, size, "02-bar-opened")
    sheet = p.locator(".sp-sheet").bounding_box()
    vp = SIZES[size]["viewport"]
    assert sheet["x"] >= -1 and sheet["x"] + sheet["width"] <= vp["width"] + 1
    for b in p.locator(".sp-sheet button:visible").all():   # 44 px targets
        bb = b.bounding_box()
        assert bb["height"] >= 43.5 and bb["width"] >= 43.5, (b.get_attribute("class"), bb)
    cb = p.locator(".sp-scroll").bounding_box()      # both panels are in view (the sheet needs no scrolling to compare)
    for sel in (".sp-src", ".sp-eng"):
        bb = p.locator(sel).bounding_box()
        assert bb["y"] >= cb["y"] - 1 and bb["y"] + min(bb["height"], 60) <= cb["y"] + cb["height"] + 1, (sel, bb, cb)

    # 2. fix a pitch: the first note of the Soprano's bar 3 up one step in the key, then a flat
    before = dbg(p)["sheet"]["sel"]
    base_xml = p.evaluate("scorePlayer.baseXml")
    note0 = notes_of(base_xml, 0, 3)[0]
    tap(p, ".sp-up")
    p.wait_for_function("scorePlayer.debug().ops === 1")
    p.wait_for_function("scorePlayer.debug().playing")                # the bar plays at once
    now = notes_of(p.evaluate("scorePlayer.workXml()"), 0, 3)[0]
    assert (now[0], now[2]) != (note0[0], note0[2]) and "→" in p.inner_text(".sp-fill")
    shot(p, size, "03-pitch-fixed")
    p.wait_for_function("!scorePlayer.debug().playing", timeout=15000)   # one bar, then it stops
    tap(p, ".sp-flat")
    p.wait_for_function("scorePlayer.debug().ops === 2")
    now2 = notes_of(p.evaluate("scorePlayer.workXml()"), 0, 3)[0]
    assert now2[1] == "-1" or now2[1] is not None and int(now2[1]) < int(now[1] or 0)

    # 3. fix a length: shorter note, the bar is short, a rest of the missing length makes it add up again
    tap(p, ".sp-len[data-q='1']")
    p.wait_for_function("scorePlayer.debug().ops === 3")
    assert p.inner_text(".sp-fill") == "Short by ¼" and p.locator(".sp-fill").get_attribute("data-ok") == "false"
    shot(p, size, "04-length-fixed-bar-short")
    tap(p, ".sp-addrest")
    p.wait_for_function("scorePlayer.debug().ops === 4")
    assert p.inner_text(".sp-fill") == "Rest added" and p.locator(".sp-fill").get_attribute("data-ok") == "true"
    shot(p, size, "05-bar-adds-up")
    ms = notes_of(p.evaluate("scorePlayer.workXml()"), 0, 3)
    assert ms[0][3] == note0[3] // 2 and any(n[0] is None for n in ms)       # the note got half as long; a rest was added
    assert "Undo 4 fixes" in p.inner_text(".sp-undo-chip")

    # 4. undo twice: the rest and the length are back to what they were
    tap(p, ".sp-sheet-undo")
    p.wait_for_function("scorePlayer.debug().ops === 3")
    tap(p, ".sp-sheet-undo")
    p.wait_for_function("scorePlayer.debug().ops === 2")
    assert notes_of(p.evaluate("scorePlayer.workXml()"), 0, 3)[0][3] == note0[3] and p.locator(".sp-fill").get_attribute("data-ok") == "true"
    shot(p, size, "06-undone")

    # 5. mark as checked: the tint goes, the counter drops, the next tinted bar opens
    tap(p, ".sp-check-bar")
    p.wait_for_function("scorePlayer.debug().flagged.length === 1")
    assert dbg(p)["flagged"] == [11] and dbg(p)["sheet"]["bar"] == 11
    assert p.locator(".sp-doubtbox[data-bar='3']").count() == 0 and "1 bar to check in Soprano" in p.text_content(".sp-legend")
    shot(p, size, "07-checked-next-bar")
    tap(p, ".sp-check-bar")
    p.wait_for_function("scorePlayer.debug().flagged.length === 0")
    assert p.locator(".sp-sheet").is_hidden() and "No bars left to check" in p.text_content(".sp-legend")
    assert p.locator(".sp-checked").count() == 1
    shot(p, size, "08-all-checked")
    p.locator(".sp-checked").wait_for(state="detached", timeout=3500)
    assert "Checked in Soprano: 3, 11." in p.text_content(".sp-legend")

    # 6. the MusicXML download carries the fixes (the two that are left) and none of the editor's ids
    if p.locator(".sp-dl-xml").is_hidden():                     # on a phone the downloads are in the practice sheet
        tap(p, ".sp-morebtn")
    with p.expect_download() as dl:
        tap(p, ".sp-dl-xml")
    xml = Path(dl.value.path()).read_text()
    got = notes_of(xml, 0, 3)[0]
    assert got == now2 or got[:3] == now2[:3], (got, now2)
    assert (got[0], got[2]) != (note0[0], note0[2]) and 'id="sp' not in xml and xml.startswith("<?xml")
    assert [notes_of(xml, i, 5) for i in (1, 2, 3)] == [notes_of(base_xml, i, 5) for i in (1, 2, 3)]     # nothing else changed
    assert not p.errors, p.errors
    p.context.close()


def test_long_press_opens_any_bar_and_tap_moves_it(browser, server, message):
    p = open_player(browser, server, message, "mobile")
    p.locator("g.measure").nth(5).scroll_into_view_if_needed()
    box = p.locator("g.measure").nth(5).bounding_box()          # bar 6: not tinted
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    p.mouse.move(x, y)
    p.mouse.down()
    p.wait_for_timeout(700)
    p.mouse.up()
    p.wait_for_selector(".sp-sheet:not([hidden])")
    assert dbg(p)["sheet"]["bar"] == 6 and p.locator(".sp-check-bar").is_hidden() and "Bar 6" in p.inner_text(".sp-sheet-title")
    assert p.evaluate("scorePlayer.lastCrop.key") == "p1s2"      # bar 6 starts the third system of the page (3 + 2 bars before it)
    p.keyboard.press("Escape")
    assert p.locator(".sp-sheet").is_hidden()
    p.context.close()


def test_other_voices_are_not_edited_and_my_part_follows_the_choice(browser, server, message):
    p = open_player(browser, server, message, "desktop")
    tap(p, ".sp-voice[data-part=Bass]")
    p.evaluate("scorePlayer.openSheet(2)")
    p.wait_for_function("scorePlayer.lastCrop && scorePlayer.lastCrop.bar === 2")
    assert "Bass" in p.inner_text(".sp-sheet-title")
    first = p.evaluate("scorePlayer.debug().sheet.sel")
    base = p.evaluate("scorePlayer.baseXml")
    tap(p, ".sp-down")
    p.wait_for_function("scorePlayer.debug().ops === 1")
    xml = p.evaluate("scorePlayer.workXml()")
    for i in (0, 1, 2):
        assert notes_of(xml, i, 2) == notes_of(base, i, 2)       # only the Bass changed
    assert notes_of(xml, 3, 2) != notes_of(base, 3, 2)
    p.context.close()


def test_a_tinted_bar_during_playback_moves_playback_and_opens_when_paused(browser, server, message):
    p = open_player(browser, server, message, "desktop")
    p.evaluate("(async () => { scorePlayer.countIn = false; await scorePlayer.play(); })()")
    p.wait_for_function("scorePlayer.debug().playing")
    tap_center(p, ".sp-doubtbox[data-bar='3']")
    assert p.locator(".sp-sheet").is_hidden() and "Pause, then tap" in p.inner_text(".sp-toast")
    p.wait_for_function("scorePlayer.debug().bar === 3 && scorePlayer.debug().playing", timeout=3000)   # the sequencer takes the new time a moment later
    p.click(".sp-play")
    tap_center(p, ".sp-doubtbox[data-bar='3']")
    p.wait_for_selector(".sp-sheet:not([hidden])")
    p.click(".sp-play-bar")                                       # hear the bar from the close-up
    p.wait_for_function("scorePlayer.debug().playing && scorePlayer.debug().bar === 3")
    p.wait_for_function("!scorePlayer.debug().playing", timeout=15000)   # one bar, then it stops
    assert dbg(p)["bar"] == 3
    p.context.close()


def test_first_bar_badge_clears_previous_lyrics(browser, server):
    import gzip
    import json

    path = ROOT / "tests/data/engrave/bcb1922-015-all-my-heart.musicxml.gz"
    msg = json.dumps({"kind": "final", "scan": 1, "xml": gzip.decompress(path.read_bytes()).decode(),
                      "doubts": {"bars": [{"bar": 14}, {"bar": 15}]}})
    p = open_player(browser, server, msg, "mobile")
    tap(p, ".sp-voice[data-part=Alto]")
    p.evaluate("scorePlayer.queue")
    p.wait_for_selector(".sp-doubtbox[data-bar='14']")
    positions = p.evaluate("""() => {
      const lyric = [...document.querySelectorAll('.sp-score g.syl text')].find(t=>t.textContent.includes('born'));
      return [lyric.getBoundingClientRect().bottom, ...[14,15].map(n=>
        document.querySelector('.sp-doubtbox[data-bar="'+n+'"] .sp-doubt-badge').getBoundingClientRect().top)];
    }""")
    assert positions[0] < min(positions[1:]), positions
    p.context.close()
