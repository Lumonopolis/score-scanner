"""The in-browser player (static/score_player) on fixed MusicXML, in headless Chromium: parts, playback, tempo, balance,
loops, count-in, exports.  No server round trip is involved: a plain static file server serves the player, which is the
point (every control must work without the Python app)."""
import functools
import http.server
import json
import os
import socketserver
import struct
import threading
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHROMIUM = os.environ.get("CHROMIUM_PATH", "")
DATA = "/tests/data/player/"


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
        b = pw.chromium.launch(executable_path=CHROMIUM if CHROMIUM and Path(CHROMIUM).exists() else None,
                               args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
        yield b
        b.close()


def open_player(browser, server, fixture, viewport=None, **kw):
    ctx = browser.new_context(viewport=viewport or {"width": 1280, "height": 900}, accept_downloads=True, **kw)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "404" not in m.text else None)
    page.goto(f"{server}/static/score_player/demo.html?xml={DATA}{fixture}")
    page.wait_for_selector(".sp-play:not([disabled])", timeout=30000)
    page.errors = errors
    return page


def dbg(page):
    return page.evaluate("scorePlayer.debug()")


def wait_for(page, expr, timeout=15000):
    page.wait_for_function(expr, timeout=timeout)


def open_panels(page):
    """The practice panel (a sheet on a phone) and its balance section are closed until asked for; most tests need them open."""
    page.evaluate("scorePlayer.toggleMore(true); document.querySelectorAll('.sp details.sp-panel').forEach(d => { d.open = true; })")


@pytest.fixture()
def choir(browser, server):
    p = open_player(browser, server, "hail-jesu-christ.musicxml")
    open_panels(p)
    yield p
    assert not p.errors, p.errors
    p.context.close()


def click_bar(p, n):
    """Click the middle of bar n (1-based) like a finger would: by coordinates, since Playwright's actionability check
    refuses g.measure (its centre lies between staff lines, where the svg itself is the hit target)."""
    box = p.locator("g.measure").nth(n - 1).bounding_box()
    p.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)


def play_no_countin(p):
    p.evaluate("(async () => { scorePlayer.countIn = false; await scorePlayer.play(); })()")
    wait_for(p, "scorePlayer.debug().rms > 0.005")


def test_parts_and_default_balance(choir):
    d = dbg(choir)
    assert [x["name"] for x in d["parts"]] == ["Soprano", "Alto", "Tenor", "Bass"]
    assert all(x["kind"] == "voice" and x["notes"] > 30 for x in d["parts"]) and d["bars"] == 14
    assert d["assumed"] and d["qbpm"] == 180          # 4/2 without tempo mark: 90 half notes per minute
    assert choir.locator(".sp-part").count() == 4


def test_play_makes_sound_moves_cursor_and_highlights(choir):
    play_no_countin(choir)
    choir.wait_for_timeout(1500)
    d = dbg(choir)
    assert d["playing"] and d["q"] > 2 and d["onNotes"] >= 1
    assert choir.locator(".sp-on").count() >= 1 and choir.locator(".sp-cursor").is_visible()
    choir.click(".sp-play")
    assert not dbg(choir)["playing"]


def test_tempo_changes_the_running_sequence_without_a_server(choir):
    choir.evaluate("scorePlayer.countIn = false")
    rates = {}
    for pct in (100, 50):
        choir.fill(".sp-tempo input", str(pct))
        choir.evaluate("scorePlayer.pause(); scorePlayer.rewind()")
        choir.evaluate("scorePlayer.play()")
        wait_for(choir, "scorePlayer.debug().rms > 0.005")
        q0, t0 = choir.evaluate("[scorePlayer.currentQ(), performance.now()]")
        choir.wait_for_timeout(1500)
        q1, t1 = choir.evaluate("[scorePlayer.currentQ(), performance.now()]")
        rates[pct] = (q1 - q0) / ((t1 - t0) / 1000)
    assert rates[100] == pytest.approx(3.0, rel=0.08)      # 180 quarter notes per minute
    assert rates[50] == pytest.approx(1.5, rel=0.08)
    assert "50%" in choir.inner_text(".sp-tempo-out")


def test_solo_mute_and_loud_preset_are_applied_at_once(choir):
    play_no_countin(choir)
    gains = lambda: {x["name"]: round(x["gain"], 2) for x in dbg(choir)["parts"]}
    choir.click(".sp-part[data-part=Alto] .sp-solo")
    g = gains()
    assert g["Alto"] > 0.5 and g["Soprano"] == g["Tenor"] == g["Bass"] == 0
    choir.click(".sp-part[data-part=Alto] .sp-solo")
    choir.click(".sp-part[data-part=Tenor] .sp-mute")
    assert gains()["Tenor"] == 0 and gains()["Bass"] > 0.5
    choir.click(".sp-part[data-part=Tenor] .sp-mute")
    choir.click(".sp-voice[data-part=Bass]")
    choir.click(".sp-hear [data-preset=loud]")
    g = gains()
    assert g["Bass"] > 0.9 and all(g[n] < 0.12 for n in ("Soprano", "Alto", "Tenor"))
    pans = {x["name"]: x["pan"] for x in dbg(choir)["parts"]}
    assert pans["Bass"] == 0 and pans["Soprano"] < 0 < pans["Tenor"]            # the others are panned apart
    choir.click(".sp-hear [data-preset=only]")
    g = gains()
    assert g["Bass"] > 0.9 and g["Soprano"] == g["Alto"] == g["Tenor"] == 0
    choir.click(".sp-hear [data-preset=without]")
    assert gains()["Bass"] == 0 and gains()["Alto"] > 0.5
    choir.click(".sp-hear [data-preset=equal]")
    assert len(set(gains().values())) == 1
    assert dbg(choir)["playing"], "balance changes must not stop playback"


def test_silent_when_everything_is_muted_and_audible_again(choir):
    play_no_countin(choir)
    for n in ("Soprano", "Alto", "Tenor", "Bass"):
        choir.click(f".sp-part[data-part={n}] .sp-mute")
    choir.wait_for_timeout(700)
    assert dbg(choir)["rms"] < 0.002
    choir.click(".sp-part[data-part=Soprano] .sp-mute")
    wait_for(choir, "scorePlayer.debug().rms > 0.004")


def test_loop_stays_in_the_selected_bars_and_survives_balance_changes(choir):
    choir.evaluate("scorePlayer.countIn = false")
    choir.fill(".sp-loop input[aria-label='Loop from bar']", "3")
    choir.fill(".sp-loop input[aria-label='Loop to bar']", "4")
    choir.check(".sp-loop > label input")
    wait_for(choir, "scorePlayer.debug().loop.on")
    start, end = choir.evaluate("[scorePlayer.measures[2].q, scorePlayer.measures[3].qEnd]")
    choir.evaluate("scorePlayer.play()")
    wait_for(choir, "scorePlayer.debug().rms > 0.005")
    choir.click(".sp-part[data-part=Soprano] .sp-mute")       # change the mix while looping
    seen, wraps, prev = [], 0, None
    for _ in range(60):
        q = choir.evaluate("scorePlayer.currentQ()")
        seen.append(q)
        if prev is not None and q < prev - 1:
            wraps += 1
        prev = q
        choir.wait_for_timeout(150)
    assert wraps >= 1, "the loop never wrapped"
    assert min(seen) >= start - 0.5 and max(seen) <= end + 0.5, (start, end, min(seen), max(seen))
    assert dbg(choir)["parts"][0]["gain"] == 0, "a loop wrap must not undo the mute"
    assert choir.locator(".sp-loopbox").count() == 2


def test_counted_loop_starts_on_the_first_beat(choir):
    choir.fill(".sp-tempo input", "70")
    choir.evaluate("scorePlayer._setLoop({on:true, a:9, b:12})")
    start = choir.evaluate("scorePlayer.measures[8].q")
    choir.click(".sp-play")
    wait_for(choir, "scorePlayer.counting")
    wait_for(choir, "!scorePlayer.counting && scorePlayer.audio.rms() > 0.005")
    assert dbg(choir)["q"] == pytest.approx(start, abs=0.4)


def test_loop_downbeats_across_tempo_changes(choir):
    tempos = [70, 110, 140, 180]
    choir.evaluate("""async tempos => {
        const p = scorePlayer, d = new DOMParser().parseFromString(p.xml, 'application/xml');
        const bars = d.querySelectorAll('part')[0].querySelectorAll('measure');
        tempos.forEach((bpm, i) => {
            const sound = d.createElement('sound');
            sound.setAttribute('tempo', bpm);
            bars[2*i].querySelector('note').before(sound);
        });
        await p.update(new XMLSerializer().serializeToString(d));
        p.countIn = false;
    }""", tempos)
    assert choir.evaluate("scorePlayer.tempoMap.map(m => Math.round(m.bpm))") == tempos
    for bar in (2, 4, 6, 8):
        choir.evaluate("bar => scorePlayer._setLoop({on:true, a:bar, b:bar+1})", bar)
        start = choir.evaluate("bar => scorePlayer.measures[bar-1].q", bar)
        choir.click(".sp-play")
        wait_for(choir, "scorePlayer.playing && scorePlayer.audio.rms() > 0.005")
        assert dbg(choir)["q"] == pytest.approx(start, abs=0.4)
        choir.click(".sp-play")


def test_pick_bars_on_the_score_sets_the_loop(choir):
    choir.click(".sp-select")
    assert "First bar" == choir.inner_text(".sp-toast")            # the instruction is next to the score, not at the top of the page
    choir.wait_for_timeout(900)                                     # the page scrolls the score into view
    click_bar(choir, 2)
    assert "Last bar" == choir.inner_text(".sp-toast")
    click_bar(choir, 3)
    wait_for(choir, "scorePlayer.debug().loop.on")
    assert dbg(choir)["loop"] == {"on": True, "a": 2, "b": 3}
    assert "Bars 2–3" == choir.inner_text(".sp-toast") and choir.inner_text(".sp-select") == "Mark bars"


def test_click_on_a_bar_seeks(choir):
    click_bar(choir, 5)
    assert dbg(choir)["bar"] == 5


def test_count_in_clicks_before_the_music(choir):
    choir.evaluate("scorePlayer.countIn = true; void scorePlayer.play()")
    wait_for(choir, "scorePlayer.debug().counting === true", 3000)
    assert "count-in" in choir.inner_text(".sp-pos").lower()
    wait_for(choir, "scorePlayer.debug().counting === false && scorePlayer.debug().rms > 0.005", 8000)
    assert dbg(choir)["q"] > 0


def test_mp3_export_is_a_real_mp3_with_the_current_mix(choir):
    choir.click(".sp-part[data-part=Soprano] .sp-solo")
    choir.fill(".sp-tempo input", "100")
    with choir.expect_download(timeout=60000) as d:
        choir.click(".sp-dl-mp3")
    path = d.value.path()
    data = Path(path).read_bytes()
    assert d.value.suggested_filename.endswith(".mp3") and len(data) > 100_000
    assert data[:3] == b"ID3" or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0), data[:4]
    info = choir.evaluate("scorePlayer.lastExport")
    assert info["seconds"] > 25 and info["rmsPeak"] > 0.01


def test_mp3_export_follows_the_tempo(choir):
    secs = {}
    for pct in (100, 50):
        choir.fill(".sp-tempo input", str(pct))
        with choir.expect_download(timeout=90000):
            choir.click(".sp-dl-mp3")
        secs[pct] = choir.evaluate("scorePlayer.lastExport.seconds")
    assert secs[50] == pytest.approx(2 * secs[100], rel=0.2)


def test_midi_and_musicxml_downloads(choir):
    with choir.expect_download() as d:
        choir.click(".sp-dl-mid")
    mid = Path(d.value.path()).read_bytes()
    assert mid[:4] == b"MThd" and struct.unpack(">H", mid[10:12])[0] >= 5
    with choir.expect_download() as d:
        choir.click(".sp-dl-xml")
    assert b"<score-partwise" in Path(d.value.path()).read_bytes()


def test_voice_and_piano_parts(browser, server):
    p = open_player(browser, server, "voice-piano.musicxml")
    open_panels(p)
    d = dbg(p)
    assert [(x["name"], x["kind"]) for x in d["parts"]] == [("Voice", "voice"), ("Piano", "piano")]
    assert d["parts"][1]["notes"] == 32                       # both piano staves
    play_no_countin(p)
    p.click(".sp-part[data-part=Voice] .sp-mute")
    assert dbg(p)["parts"][1]["gain"] > 0.5
    assert not p.errors, p.errors
    p.context.close()


def test_streamed_update_keeps_position_and_mix(choir):
    xml = (ROOT / "tests" / "data" / "player" / "hail-jesu-christ.musicxml").read_text()
    choir.click(".sp-part[data-part=Alto] .sp-mute")
    choir.evaluate("scorePlayer.seekBar(5)")
    choir.evaluate("(x) => scorePlayer.update(x + '<!-- streamed update -->', 'page 1 of 1 read')", xml)
    wait_for(choir, "document.querySelector('.sp-status').textContent.includes('page 1 of 1')")
    d = dbg(choir)
    assert d["bar"] == 5 and d["parts"][1]["mute"] is True


PHONE = dict(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
# every visible control: inside the viewport, its text not cut off, at least 44 px (the progress line and the bar sheet are not controls)
CLIPPED_JS = """(sel) => [...document.querySelectorAll(sel)].filter((e) => e.getClientRects().length && getComputedStyle(e).visibility !== 'hidden')
  .map((e) => { const r = e.getBoundingClientRect(); return { cls: String(e.className), text: e.textContent.trim().slice(0, 20), l: r.left, r: r.right, w: r.width, h: r.height,
    cut: e.scrollWidth > e.clientWidth + 1 }; })
  .filter((b) => b.l < -0.5 || b.r > innerWidth + 0.5 || b.cut || b.w < 43.5 || b.h < 39.5)"""
CONTROLS = ".sp-toolbar button, .sp-toolbar select, .sp-bar-row button, .sp-more button, .sp-more select, .sp-more summary"


def staves_per_system(p):
    return p.evaluate("[...document.querySelectorAll('.sp-score g.system')].map((s) => new Set([...s.querySelectorAll('g.staff')].map((g) => g.getAttribute('data-n'))).size)")


def test_mobile_layout_has_no_horizontal_scroll_and_large_targets(browser, server):
    p = open_player(browser, server, "hail-jesu-christ.musicxml", **PHONE)
    d = dbg(p)
    assert d["engrave"]["tier"] == "phone" and d["view"] == "part" and p.evaluate("document.querySelector('.sp-mix').open") is False
    sw, cw = p.evaluate("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")
    assert sw <= cw + 1, (sw, cw)
    assert p.evaluate("document.querySelector('.sp-bar-row').getBoundingClientRect().height") <= 60     # one row at the bottom
    assert p.evaluate(CLIPPED_JS, CONTROLS) == []
    for sel in (".sp-play", ".sp-stop", ".sp-cue", ".sp-tempo-up", ".sp-tempo-down", ".sp-morebtn", ".sp-voice", ".sp-full", ".sp-hear-box"):
        box = p.locator(sel).first.bounding_box()
        assert box["height"] >= 44 and box["width"] >= 44, (sel, box)
    shots = ROOT / "tests" / "ui" / "screenshots"
    shots.mkdir(exist_ok=True)
    p.screenshot(path=str(shots / "player-mobile-fixture.png"))
    p.click(".sp-morebtn")                                       # the practice sheet: every control reachable and whole
    assert dbg(p)["more"] and p.locator(".sp-more").is_visible() and p.locator(".sp-scrim").is_visible()
    assert p.evaluate(CLIPPED_JS, CONTROLS) == []
    for sel in (".sp-mic", ".sp-select", ".sp-tr-up", ".sp-dl-xml"):
        p.locator(sel).scroll_into_view_if_needed()
        box = p.locator(sel).bounding_box()
        assert box["height"] >= 44 and box["width"] >= 44, (sel, box)
    p.click(".sp-scrim", position={"x": 20, "y": 20})
    assert not dbg(p)["more"] and p.locator(".sp-more").is_hidden()
    p.context.close()


def test_phone_reads_my_part_and_switches_to_the_full_score(browser, server):
    p = open_player(browser, server, "hail-jesu-christ.musicxml", **PHONE)
    assert set(staves_per_system(p)) == {1}                       # my part alone, several bars a line
    per_line = p.evaluate("[...document.querySelectorAll('.sp-score g.system')].map((s) => s.querySelectorAll('g.measure').length)")
    assert len(per_line) <= 7 and max(per_line) >= 2, per_line
    first = p.evaluate("document.querySelector('.sp-score g.note').id")
    p.tap(".sp-voice[data-part=Alto]")
    wait_for(p, "scorePlayer.debug().view === 'part' && scorePlayer.myPart === 'Alto'")
    assert p.get_attribute(".sp-voice[data-part=Alto]", "aria-checked") == "true" and p.evaluate("document.querySelector('.sp-score g.note').id") != first
    click_bar(p, 5)
    assert dbg(p)["bar"] == 5                                     # bars map to the drawn part
    p.tap(".sp-full")
    wait_for(p, "scorePlayer.debug().view === 'full'")
    assert set(staves_per_system(p)) == {4} and p.get_attribute(".sp-full", "aria-pressed") == "true"
    alto = p.evaluate("[...document.querySelectorAll('.sp-score g.staff:not(.sp-other)')].map((g) => g.getAttribute('data-n'))")
    assert set(alto) == {"2"}                                     # the full score with my part in front
    assert p.evaluate("JSON.parse(localStorage.getItem('scorescan.player')).view") == "full"
    p.tap(".sp-full")
    wait_for(p, "scorePlayer.debug().view === 'part'")
    sw, cw = p.evaluate("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")
    assert sw <= cw + 1 and not p.errors, (sw, cw, p.errors)
    p.context.close()


def test_part_view_follows_playback(browser, server):
    p = open_player(browser, server, "hail-jesu-christ.musicxml", **PHONE)
    play_no_countin(p)
    p.wait_for_timeout(1500)
    d = dbg(p)
    assert d["playing"] and d["onNotes"] == 1 and p.locator(".sp-on").count() >= 1      # one staff: one sounding note lit
    cur, on, wrap = p.evaluate("[document.querySelector('.sp-cursor'), document.querySelector('.sp-on'), document.querySelector('.sp-scorewrap')].map((e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; })")
    assert wrap[1] - 1 <= cur[1] and cur[3] <= wrap[3] + 1 and cur[1] <= on[1] and on[3] <= cur[3] + 1, (cur, on, wrap)   # the cursor spans the lit note's staff
    p.click(".sp-play")
    assert not dbg(p)["playing"] and not p.errors, p.errors
    p.context.close()


def test_desktop_full_score_puts_my_part_in_front(choir):
    d = dbg(choir)
    assert d["view"] == "full" and choir.locator(".sp-more").is_visible() and choir.locator(".sp-morebtn").is_hidden()
    lit = lambda: set(choir.evaluate("[...document.querySelectorAll('.sp-score g.staff:not(.sp-other)')].map((g) => g.getAttribute('data-n'))"))
    assert lit() == {"1"}
    choir.click(".sp-voice[data-part=Tenor]")
    assert lit() == {"3"} and dbg(choir)["view"] == "full"
    slurs = choir.evaluate("[...document.querySelectorAll('.sp-score g.slur')].map((g) => g.classList.contains('sp-other'))")
    assert slurs and not all(slurs) and any(slurs)                 # slurs follow the staff they start on
    choir.click(".sp-full")
    wait_for(choir, "scorePlayer.debug().view === 'part'")
    assert set(staves_per_system(choir)) == {1}
    assert choir.evaluate(CLIPPED_JS, CONTROLS) == []


def test_full_score_ink_follows_the_live_mix(choir):
    def ink(expected):
        choir.wait_for_function("""levels => {
            const staves = [...document.querySelectorAll(".sp-score g.staff")];
            return staves.length > 0 && staves.every(g =>
                Math.abs(+getComputedStyle(g).opacity - levels[+g.dataset.n - 1]) < .005);
        }""", arg=expected, timeout=3000)

    choir.click(".sp-voice[data-part=Alto]")
    for preset, levels in [("equal", [1, 1, 1, 1]), ("loud", [.45, 1, .45, .45]),
                           ("only", [.12, 1, .12, .12]), ("without", [1, .12, 1, 1])]:
        choir.click(f".sp-hear [data-preset={preset}]")
        ink(levels)
    choir.click(".sp-hear [data-preset=equal]")
    choir.click(".sp-part[data-part=Tenor] .sp-mute")
    ink([1, 1, .12, 1])
    choir.click(".sp-part[data-part=Bass] .sp-solo")
    ink([.12, .12, .12, 1])


def test_open_local_file_does_not_need_the_server(browser, server, tmp_path):
    p = open_player(browser, server, "hail-jesu-christ.musicxml")
    f = ROOT / "tests" / "data" / "player" / "voice-piano.musicxml"
    p.set_input_files(".sp-open-input", str(f))
    wait_for(p, "scorePlayer.debug().parts.length === 2")
    p.context.close()


def test_score_renders_and_downloads_work_when_audio_worklet_fails(browser, server):
    ctx = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
    p = ctx.new_page()
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.add_init_script("AudioWorklet.prototype.addModule = () => Promise.reject(new Error('blocked'));")
    p.goto(f"{server}/static/score_player/demo.html?xml={DATA}hail-jesu-christ.musicxml")
    p.wait_for_selector(".sp-scorewrap svg", timeout=15000)
    assert dbg(p)["bars"] == 14 and len(dbg(p)["parts"]) == 4
    assert p.locator(".sp-dl-xml").is_enabled() and p.locator(".sp-dl-mid").is_enabled()
    assert p.locator(".sp-play").is_disabled() and p.locator(".sp-dl-mp3").is_disabled()
    p.keyboard.press("Space")
    with p.expect_download() as d:
        p.click(".sp-dl-xml")
    assert b"<score-partwise" in Path(d.value.path()).read_bytes()
    with p.expect_download() as d:
        p.click(".sp-dl-mid")
    assert Path(d.value.path()).read_bytes()[:4] == b"MThd"
    assert not errors, errors
    ctx.close()


def test_transpose_sound_mode_starting_cue_and_metronome(choir):
    choir.click(".sp-voice[data-part=Soprano]")
    choir.click(".sp-cue")
    cue0 = dbg(choir)["lastCue"]
    assert cue0 and cue0["part"] == "Soprano"

    choir.click(".sp-tr-up")
    choir.click(".sp-tr-up")
    wait_for(choir, "scorePlayer.debug().transpose === 2")
    assert "+2 st" in choir.inner_text(".sp-tr-out")
    choir.click(".sp-cue")
    cue2 = dbg(choir)["lastCue"]
    assert cue2["pitch"] == cue0["pitch"] + 2

    choir.select_option(".sp-sound", "my-piano")
    wait_for(choir, "scorePlayer.debug().soundMode === 'my-piano'")
    progs = {x["name"]: x["program"] for x in dbg(choir)["parts"]}
    assert progs["Soprano"] == 0 and progs["Alto"] == 53
    choir.select_option(".sp-sound", "all-piano")
    wait_for(choir, "scorePlayer.debug().soundMode === 'all-piano'")
    assert all(x["program"] == 0 for x in dbg(choir)["parts"])

    choir.locator(".sp-practice input[type=checkbox]").nth(1).uncheck()
    with choir.expect_download() as d0:
        choir.click(".sp-dl-mid")
    tracks_before = struct.unpack(">H", Path(d0.value.path()).read_bytes()[10:12])[0]
    choir.locator(".sp-practice input[type=checkbox]").nth(2).check()
    wait_for(choir, "scorePlayer.debug().metronome === true")
    with choir.expect_download() as d1:
        choir.click(".sp-dl-mid")
    tracks_after = struct.unpack(">H", Path(d1.value.path()).read_bytes()[10:12])[0]
    assert tracks_after == tracks_before + 1


def test_share_link_roundtrip_and_all_parts_zip(choir, browser, server):
    import zipfile

    choir.click(".sp-share")
    wait_for(choir, "!!scorePlayer.debug().lastShareUrl")
    share_url = dbg(choir)["lastShareUrl"]
    assert "#score=" in share_url
    clean_url = f"{server}/static/score_player/demo.html" + share_url[share_url.index("#score="):]
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    p2 = ctx.new_page()
    p2.goto(clean_url)
    p2.wait_for_selector(".sp-scorewrap svg", timeout=20000)
    assert dbg(p2)["bars"] == 14 and len(dbg(p2)["parts"]) == 4
    ctx.close()

    with choir.expect_download(timeout=180000) as dz:
        choir.click(".sp-dl-zip")
    zp = Path(dz.value.path())
    assert dz.value.suggested_filename == "rehearsal-parts.zip"
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        assert len([n for n in names if n.endswith(".mp3")]) == 4 and "score.musicxml" in names
        for n in names:
            if n.endswith(".mp3"):
                data = zf.read(n)
                assert len(data) > 50_000 and (data[:3] == b"ID3" or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0))


def test_pitch_detector_and_live_pitch_meter_ui(choir):
    res = choir.evaluate("""() => {
      const sr = 44100, n = 2048;
      const sine = (hz) => { const b = new Float32Array(n); for (let i = 0; i < n; i++) b[i] = 0.5 * Math.sin(2 * Math.PI * hz * i / sr); return b; };
      return {
        a4: ScorePlayerModule.detectPitch(sine(440), sr),
        c4: ScorePlayerModule.detectPitch(sine(261.6256), sr),
        silence: ScorePlayerModule.detectPitch(new Float32Array(n), sr),
      };
    }""")
    assert abs(res["a4"]["midi"] - 69.0) < 0.05 and res["a4"]["name"] == "A4"
    assert abs(res["c4"]["midi"] - 60.0) < 0.05 and res["c4"]["name"] == "C4"
    assert res["silence"] is None

    target = choir.evaluate("scorePlayer._targetMidiAt(0)")
    choir.evaluate("(m) => scorePlayer.feedPitchReading({ hz: 440, midi: m, name: 'G4', rms: 0.2, clarity: 0.99 })", target)
    assert choir.locator(".sp-pitch").is_visible()
    assert choir.locator(".sp-pitch").get_attribute("data-state") == "ok"
    assert "in tune" in choir.inner_text(".sp-pitch")

    choir.evaluate("(m) => scorePlayer.feedPitchReading({ hz: 420, midi: m - 0.5, name: 'F♯4', rms: 0.2, clarity: 0.99 })", target)
    assert choir.locator(".sp-pitch").get_attribute("data-state") == "flat"
    assert "flat" in choir.inner_text(".sp-pitch")


CURSOR_ON_ONSET_JS = """() => {
  const p = scorePlayer; p._moveCursor(true);
  const E = p.viewEntries || p.entries, i = p._entryAt(p.currentQ()), on = (E[i]?.on || []).map((id) => p._byId(id)).filter(Boolean);
  const x = p.wrap.getBoundingClientRect().left + parseFloat(p.cursor.style.left) + 1.5;   // the line's centre (it is hidden while paused)
  const mine = p.view === 'full' ? p._myStaves() : null;
  const hits = on.filter((n) => { const r = (n.querySelector('.notehead') || n).getBoundingClientRect(); return x >= r.left - 1 && x <= r.right + 1; });
  const myOnsets = mine ? on.filter((n) => mine.has(n.closest('g.staff').getAttribute('data-n'))) : on;
  return { onsets: on.length, hit: hits.length > 0, mine: !myOnsets.length || hits.some((n) => myOnsets.includes(n)) };
}"""


def test_the_cursor_stands_on_the_notes_that_start_now(choir):
    """Full score, a bar where the bass holds a note while the others move: the line marks the new notes (my part's), by their noteheads."""
    choir.click(".sp-voice[data-part=Alto]")
    for bar in (2, 3, 4):
        choir.evaluate("(n) => { scorePlayer.seekBar(n); scorePlayer.posQ += 1; }", bar)   # beat 2 of the bar
        r = choir.evaluate(CURSOR_ON_ONSET_JS)
        if r["onsets"]:
            assert r["hit"] and r["mine"], (bar, r)


def test_choosing_a_part_hears_it_louder_until_a_way_of_hearing_is_chosen(choir):
    assert choir.get_attribute(".sp-hear [data-preset=equal]", "aria-checked") == "true"
    choir.click(".sp-voice[data-part=Tenor]")
    assert choir.evaluate("scorePlayer.root.dataset.preset") == "loud"
    choir.click(".sp-hear [data-preset=equal]")
    choir.click(".sp-voice[data-part=Bass]")
    assert choir.evaluate("scorePlayer.root.dataset.preset") == "equal"


def test_the_address_keeps_the_score_for_a_reload(browser, server):
    p = open_player(browser, server, "hail-jesu-christ.musicxml")
    wait_for(p, "location.hash.startsWith('#score=')")
    p.goto(p.url.replace("?xml=/tests/data/player/hail-jesu-christ.musicxml", ""))   # a bookmark: no ?xml, only the fragment
    p.wait_for_selector(".sp-play:not([disabled])", timeout=30000)
    assert dbg(p)["bars"] == 14 and len(dbg(p)["parts"]) == 4 and "opened from this link" in p.inner_text(".sp-status")
    assert not p.errors, p.errors
    p.context.close()


def test_part_view_cursor_moves_on_while_my_part_rests(browser, server):
    """My part rests for bars 4 and 5 (made silent here, as in an introduction): the line still moves into bar 5."""
    p = open_player(browser, server, "hail-jesu-christ.musicxml", **PHONE)
    p.evaluate("""async () => {
      const d = new DOMParser().parseFromString(await (await fetch('/tests/data/player/hail-jesu-christ.musicxml')).text(), 'application/xml');
      const ms = d.querySelectorAll('score-partwise > part')[1].querySelectorAll(':scope > measure');
      for (const n of [...ms[3].querySelectorAll(':scope > note'), ...ms[4].querySelectorAll(':scope > note')]) {
        n.querySelector('pitch')?.replaceWith(d.createElement('rest'));
        n.querySelectorAll('lyric, tie, notations, stem, beam, accidental').forEach((x) => x.remove());
      }
      await scorePlayer.update(new XMLSerializer().serializeToString(d));
      scorePlayer.setMyPart('Alto');
    }""")
    wait_for(p, "scorePlayer.debug().view === 'part' && scorePlayer.myPart === 'Alto'")
    inside = p.evaluate("""() => { const P = scorePlayer; P.seekBar(5); P.posQ += 1; P._moveCursor(true);
      const x = P.wrap.getBoundingClientRect().left + parseFloat(P.cursor.style.left), r = P.measureEls.get(P.measures[4].id).getBoundingClientRect();
      return x >= r.left - 2 && x <= r.right + 2; }""")
    assert inside
    p.context.close()


def test_leaving_the_player_stops_it_and_drops_the_stopped_scan(choir):
    other = (ROOT / "tests" / "data" / "player" / "voice-piano.musicxml").read_text()
    choir.evaluate("window.__st = []; scorePlayer.opts.onState = (s) => window.__st.push(s)")
    play_no_countin(choir)
    choir.evaluate("scorePlayer._scan = 7; scorePlayer.root.classList.add('sp-busy'); scorePlayer.leave()")
    assert not dbg(choir)["playing"] and choir.evaluate("window.__st.at(-1).active") is False
    choir.keyboard.press("Space")                                 # keys belong to a player on screen
    assert not dbg(choir)["playing"]
    choir.evaluate("(x) => scorePlayer.handleMessage({ seq: 99, kind: 'page', scan: 7, note: 'late page', xml: x })", other)
    choir.wait_for_timeout(500)
    assert len(dbg(choir)["parts"]) == 4 and "late page" not in choir.inner_text(".sp-status")   # the stopped scan's late page is dropped
    assert choir.evaluate("window.__st.at(-1).active") is False
    choir.evaluate("scorePlayer.resume()")
    assert choir.evaluate("window.__st.at(-1).active") is True


def test_part_view_highlights_follow_the_played_bar_when_bars_do_not_add_up(browser, server):
    """In this read score the parts' bars differ in length (the full score stretches a bar to its longest part); in the part view the
    lit notes and the line must be in the bar that is playing, bar after bar."""
    p = open_player(browser, server, "hail-jesu-christ.musicxml", **PHONE)
    wrong = p.evaluate("""() => { const P = scorePlayer, out = [];
      for (let k = 1; k < P.measures.length; k++) {
        P.posQ = P.measures[k].q + 0.25; P._moveCursor(true);
        const bar = P.measureEls.get(P.measures[k].id);
        for (const id of P.lastOn) { const n = P._byId(id); if (n.closest('g.measure') !== bar && !(n.closest('g.measure') === P.measureEls.get(P.measures[k - 1].id))) out.push([k + 1, id]); }
        const x = P.wrap.getBoundingClientRect().left + parseFloat(P.cursor.style.left), r = bar.getBoundingClientRect();
        if (x < r.left - 2 || x > r.right + 2) out.push([k + 1, 'line']);
      }
      return out; }""")
    assert wrong == [], wrong
    p.context.close()


def test_rests_without_a_type_keep_their_length(browser, server):
    """The readers write rests with no <type>; Verovio draws and plays such a rest as the whole bar (a half rest made bar 1 of this
    live reading 14 quarters long in 4/2).  Each bar plays as long as its longest part reads, and the bass's half rest stays a half rest."""
    from lxml import etree
    root = etree.parse(str(ROOT / "tests" / "data" / "player" / "all-my-heart-untyped-rests.musicxml")).getroot()
    want = []
    for part in root.findall("part"):
        div = 1.0
        for i, m in enumerate(part.findall("measure")):
            d = m.find("attributes/divisions")
            div = float(d.text) if d is not None else div
            q = sum(float(n.findtext("duration")) / div for n in m.findall("note") if n.find("chord") is None and n.find("grace") is None)
            want[i:i + 1] = [max(q, want[i] if i < len(want) else 0)]
    p = open_player(browser, server, "all-my-heart-untyped-rests.musicxml")
    lengths = p.evaluate("scorePlayer.measures.map((m) => m.qEnd - m.q)")
    assert lengths[:-1] == want[:len(lengths) - 1] and lengths[0] == 8, (lengths, want)
    assert p.evaluate("document.querySelectorAll('.sp-score g.mRest').length") == 0
    xml = p.evaluate("scorePlayer.workXml()")
    assert xml.count("<rest/><duration>8</duration><voice>1</voice><type>half</type>") >= 1   # (divisions 4 after tag)
    assert not p.errors, p.errors
    p.context.close()


def test_a_share_link_carries_no_access_token_and_opens_the_share_sheet_within_the_tap(browser, server):
    """On a private Space the page's address carries the Space's access token (?__sign=...); a shared link must not.  The share sheet
    opens inside the tap (Safari refuses it after an await), and with no clipboard (a page in a frame) the link is shown to copy by hand."""
    ctx = browser.new_context(**PHONE)
    p = ctx.new_page()
    p.goto(f"{server}/static/score_player/demo.html?xml={DATA}hail-jesu-christ.musicxml&__sign=SECRET-TOKEN")
    p.wait_for_selector(".sp-play:not([disabled])", timeout=30000)
    wait_for(p, "location.hash.startsWith('#score=')")
    p.evaluate("""() => { navigator.share = (d) => { window.__shared = { url: d.url, inTap: !!window.__tap }; return Promise.resolve(); };
                          window.__tap = true; scorePlayer.share(); window.__tap = false; }""")
    wait_for(p, "!!window.__shared")
    shared = p.evaluate("window.__shared")
    assert shared["inTap"] and "#score=" in shared["url"] and "SECRET" not in shared["url"] and "?" not in shared["url"], shared

    p.evaluate("() => { navigator.clipboard.writeText = () => Promise.reject(new DOMException('framed', 'NotAllowedError')); }")
    shown = []
    p.on("dialog", lambda d: (shown.append(d.default_value), d.dismiss()))
    p.click(".sp-morebtn")
    p.click(".sp-share")
    for _ in range(50):
        if shown:
            break
        p.wait_for_timeout(100)
    assert shown and shown[0] == p.evaluate("scorePlayer.lastShareUrl") and "SECRET" not in shown[0] and "#score=" in shown[0], shown
    assert "SECRET" in p.evaluate("location.search")          # the page's own address is left as it is
    ctx.close()
