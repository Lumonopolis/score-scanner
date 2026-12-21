"""The replay tool (``tools/replay_photo_merge.py``) against the real benchmark files: runs only where the Sheetly benchmark is unpacked (``SHEETLY_PAGES``: the pages zip, ``SHEETLY_BUNDLE``:
the omr-benchmark zip's ``bundle/``), see ``tests/data/sheetly_photo/README.md``."""
import os
import sys
from pathlib import Path

import pytest

PAGES, BUNDLE = os.environ.get("SHEETLY_PAGES"), os.environ.get("SHEETLY_BUNDLE")
FIX = Path(__file__).parent / "data" / "sheetly_photo"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

pytestmark = pytest.mark.skipif(not (PAGES and BUNDLE), reason="SHEETLY_PAGES / SHEETLY_BUNDLE not set (the benchmark is downloaded, not in git)")


def test_the_shipped_merge_reproduces_the_shipped_apps_notes(capsys):
    import replay_photo_merge as R

    assert R.main(["fidelity", "--fixtures", str(FIX), "--photos", PAGES, "--bundle", BUNDLE, "--ids", "fiddle-strathspey,palestrina-agnus,essen-altdeu,bach-bwv66.6"]) == 0
    assert "fidelity: 4 of 4 photos give the shipped app's notes" in capsys.readouterr().out


def test_the_replayed_merge_scores_the_pieces_the_fragmented_photos_lost(tmp_path):
    import replay_photo_merge as R

    out = tmp_path / "r.json"
    R.main(["score", "--fixtures", str(FIX), "--photos", PAGES, "--bundle", BUNDLE, "--ids", "fiddle-strathspey,palestrina-agnus", "--json", str(out)])
    import json

    rows = {r["id"]: r for r in json.loads(out.read_text())["rows"]}
    assert rows["fiddle-strathspey"]["f1"] > 0.95 and rows["palestrina-agnus"]["f1"] > 0.95
