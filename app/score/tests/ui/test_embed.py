"""The app inside a Space page on huggingface.co.  That page embeds the app in a cross-origin frame driven by iframe-resizer v4 (captured
init message: defaults with heightCalculationMethod 'lowestElement', scrolling="no") and grows the frame to the whole app, so a fixed bottom
bar would sit at the end of the score.  The app takes the visible screen instead and scrolls inside.  tests/ui/vendor/hf_space_page.html
stands in for the Space page (header 150 px on a phone, 50 px on a desktop, as measured), served from another origin than the app."""
import functools
import http.server
import socketserver
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("playwright")
pytest.importorskip("gradio")
import run_flows  # noqa: E402

VENDOR = Path(__file__).parent / "vendor"
SIZES = {"phone": (dict(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True), 150),
         "desktop": (dict(viewport={"width": 1280, "height": 900}), 50)}


@pytest.fixture(scope="module")
def pages():
    proc, app = run_flows.start_app("tests/ui/stub_app.py")
    quiet = type("Q", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), functools.partial(quiet, directory=str(VENDOR)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://localhost:{srv.server_address[1]}/hf_space_page.html", app
    srv.shutdown()
    proc.terminate()


def frame_of(page):
    page.wait_for_selector("#iFrameResizer0")
    fr = page.frame_locator("#iFrameResizer0")
    fr.locator("#ss-header .ss-brand").wait_for(timeout=60000)
    page.frames[1].wait_for_function("!!window.__sp", timeout=60000)
    return page.frames[1]


@pytest.mark.parametrize("size", ["phone", "desktop"])
def test_the_app_fills_the_visible_screen_inside_a_space_page(pages, size):
    from playwright.sync_api import sync_playwright
    parent, app = pages
    kw, header = SIZES[size]
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=run_flows.CHROMIUM if run_flows.CHROMIUM and Path(run_flows.CHROMIUM).exists() else None,
                               args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
        page = b.new_page(**kw)
        page.goto(f"{parent}?header={header}&app={app}/")
        f = frame_of(page)
        vh = page.evaluate("innerHeight")
        page.wait_for_function(f"Math.abs(document.getElementById('iFrameResizer0').getBoundingClientRect().height - {vh - header}) <= 2", timeout=10000)
        assert page.evaluate("document.scrollingElement.scrollHeight - innerHeight") <= 1          # the Space page itself has nothing to scroll

        tap = (lambda sel: f.locator(sel).first.tap()) if size == "phone" else (lambda sel: f.locator(sel).first.click())
        tap(".ss-sample")
        f.wait_for_function("(scorePlayer.events || []).some((e) => e.kind === 'final')", timeout=180000)
        f.wait_for_timeout(800)
        bar = f.evaluate("(() => { const r = document.querySelector('.sp-bar').getBoundingClientRect(); return { top: r.top, bottom: r.bottom, vh: innerHeight }; })()")
        assert abs(header + bar["bottom"] - vh) <= 2 and bar["top"] > 0, (bar, vh)              # the bottom bar sits at the bottom of the screen
        if f.evaluate("scorePlayer.view") == "part":                                            # the phone opens on one part: the full score is the long page
            tap(".sp-full")
            f.wait_for_function("scorePlayer.view === 'full'")
        assert f.evaluate("document.body.scrollHeight - document.body.clientHeight") > 200       # the score is longer than the screen and scrolls inside

        if size == "phone":
            cdp = page.context.new_cdp_session(page)
            for step in range(13):
                cdp.send("Input.dispatchTouchEvent", {
                    "type": "touchMove" if step else "touchStart",
                    "touchPoints": [{"x": 195, "y": 600 - 25 * step}],
                })
                page.wait_for_timeout(20)
            page.wait_for_timeout(100)
            cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        else:
            page.mouse.move(640, 500); page.mouse.wheel(0, 300)
        f.wait_for_function("document.body.scrollTop > 100", timeout=5000)                         # a swipe or the wheel scrolls the score
        assert page.evaluate("scrollY") == 0

        f.evaluate("() => { scorePlayer.countIn = false; scorePlayer.seekBar(1); document.body.scrollTo(0, 0); }")
        f.wait_for_timeout(300)
        f.evaluate("scorePlayer._userScrollAt = 0")                                              # the test's own scroll is not the singer's
        f.evaluate("(async () => { await scorePlayer.play(); })()")
        f.wait_for_function("scorePlayer.debug().playing")
        last = f.evaluate("scorePlayer.measures.length")
        f.evaluate(f"scorePlayer.seekBar({last - 3})")
        f.wait_for_function("""(() => { const c = scorePlayer.cursor.getBoundingClientRect(), bar = document.querySelector('.sp-bar').getBoundingClientRect();
                               return document.body.scrollTop > 100 && c.height > 0 && c.top >= 0 && c.bottom <= bar.top; })()""", timeout=8000)   # playback is followed
        if size == "desktop":                                                                    # the practice column stays beside the score
            top = f.evaluate("document.querySelector('.sp-more').getBoundingClientRect().top")
            assert 0 <= top <= 40, top
        tap(".sp-play")

        if size == "phone":
            tap(".sp-morebtn")
            f.wait_for_timeout(500)
            more = f.evaluate("(() => { const r = document.querySelector('.sp-more').getBoundingClientRect(); return { top: r.top, bottom: r.bottom, vh: innerHeight }; })()")
            assert more["top"] >= 0 and more["bottom"] <= more["vh"] + 1 and more["top"] < more["vh"] / 2, more   # the practice sheet is on screen
            tap(".sp-more-close")
        f.evaluate("document.body.scrollTo(0, 400)")
        tap(".ss-new")
        f.wait_for_function("document.body.scrollTop === 0 && !document.getElementById('ss-shell').classList.contains('ss-score')")
        assert f.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth") <= 0
        page.screenshot(path=str(Path(__file__).parent / "screenshots" / f"embed-{size}.png"))
        b.close()
