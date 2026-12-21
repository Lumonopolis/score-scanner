"""A singer's path through the real app with the stand-in engine (tests/ui/stub_app.py), phone 390x844 and desktop 1280x900: the start
screen, a sample tapped and read, my part alone or the full score, my part louder, playback followed on the score, the practice panel,
the scan's checks, a download, and back to the start screen and to the score.  Screenshots: tests/ui/screenshots/singer-*.png."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("playwright")
pytest.importorskip("gradio")
import run_flows  # noqa: E402


@pytest.fixture(scope="module")
def base():
    old = os.environ.get("GRADIO_SSR_MODE")
    os.environ["GRADIO_SSR_MODE"] = "true"   # what Hugging Face Spaces set
    try:
        proc, url = run_flows.start_app("tests/ui/stub_app.py")
    finally:
        os.environ.pop("GRADIO_SSR_MODE") if old is None else os.environ.__setitem__("GRADIO_SSR_MODE", old)
    yield url
    proc.terminate()


def test_the_app_css_wins_over_gradio_on_a_space(base):
    """Spaces turn on server rendering, whose page carries only the unscoped copy of the app CSS; Gradio's button rules then put a
    bordered, padded box around the header name and the MusicXML link.  The app keeps server rendering off."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=run_flows.CHROMIUM if run_flows.CHROMIUM and Path(run_flows.CHROMIUM).exists() else None, args=["--no-sandbox"])
        p = b.new_page(viewport={"width": 390, "height": 844})
        p.goto(base); p.wait_for_selector("#ss-header .ss-brand")
        got = p.evaluate("""() => [...document.querySelectorAll('.ss-brand, .ss-open')].map((e) => {
          const c = getComputedStyle(e); return [e.className, c.borderTopWidth, c.paddingLeft, e.getBoundingClientRect().height]; })""")
        b.close()
    assert len(got) >= 2, got
    for cls, border, pad, h in got:
        assert border == "0px" and pad == "0px", got


@pytest.mark.parametrize("name", ["singer-mobile", "singer-desktop"])
def test_singer_flow(base, name):
    flow = json.loads((Path(run_flows.HERE) / "flows" / f"{name}.json").read_text())
    res = run_flows.run_flow(flow, base)
    assert len(res) == len(flow["steps"]) and all(r["ok"] for r in res)
