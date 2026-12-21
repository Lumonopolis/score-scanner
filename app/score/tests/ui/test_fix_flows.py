"""The check-and-fix flows through the real app (upload, layout, voice split, lyric reader, checks, bar-to-page mapping, player), desktop 1280x800 and
phone 390x844, with the stand-in engine (tests/ui/stub_app.py).  Screenshots: tests/ui/screenshots/fix-{desktop,mobile}-*.png.  The flows with the
real engine (flows/desktop.json, flows/mobile.json) need copista; these need nothing but Tesseract."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("playwright")
pytest.importorskip("gradio")
import run_flows  # noqa: E402


@pytest.fixture(scope="module")
def base():
    proc, url = run_flows.start_app("tests/ui/stub_app.py")
    yield url
    proc.terminate()


@pytest.mark.parametrize("name", ["fix-desktop", "fix-mobile"])
def test_fix_flow(base, name):
    flow = json.loads((Path(run_flows.HERE) / "flows" / f"{name}.json").read_text())
    res = run_flows.run_flow(flow, base)
    assert len(res) == len(flow["steps"]) and all(r["ok"] for r in res)
