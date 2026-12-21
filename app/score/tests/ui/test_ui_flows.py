"""Playwright flows against the local app (desktop 1280x800 and mobile 390x844). Slow (one scan each)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1]))
from conftest import needs_copista  # noqa: E402

pytest.importorskip("playwright")
import run_flows  # noqa: E402

pytestmark = [pytest.mark.e2e, needs_copista]


@pytest.fixture(scope="module")
def base():
    proc, url = run_flows.start_app()
    yield url
    proc.terminate()


@pytest.mark.parametrize("name", ["desktop", "mobile"])
def test_flow(base, name):
    flow = json.loads((Path(run_flows.HERE) / "flows" / f"{name}.json").read_text())
    res = run_flows.run_flow(flow, base)
    assert len(res) == len(flow["steps"]) and all(r["ok"] for r in res)
