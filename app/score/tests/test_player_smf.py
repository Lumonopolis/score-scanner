"""static/score_player/smf.js: the MIDI the browser sequencer plays (round trip through the reader, loop markers, mix events)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

SMF = Path(__file__).resolve().parents[1] / "static" / "score_player" / "smf.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

SCRIPT = """
import {{ readSmf, writeSmf }} from {url};
const notes = [{{t0: 0, t1: 480, pitch: 60, vel: 90}}, {{t0: 480, t1: 960, pitch: 62, vel: 80}}, {{t0: 960, t1: 1100, pitch: 64, vel: 100}}];
const spec = {{ppq: 480, tempos: [{{tick: 0, bpm: 90}}, {{tick: 960, bpm: 120}}], timesig: {{num: 3, den: 4}},
  channels: [{{ch: 0, program: 53, volume: 100, pan: 64, notes}}, {{ch: 3, program: 0, volume: 60, pan: 10, notes: [{{t0: 0, t1: 240, pitch: 40, vel: 70}}]}}],
  loop: {{start: 480, end: 960}}, endTick: 1500, bakeMix: {bake}}};
const buf = writeSmf(spec);
const r = readSmf(buf);
const bytes = new Uint8Array(buf);
const has = (seq) => bytes.some((_, i) => seq.every((v, k) => bytes[i + k] === v));
console.log(JSON.stringify({{ppq: r.ppq, tempos: r.tempos, timesigs: r.timesigs, tracks: r.tracks.map(t => t.notes),
  loopstart: has([...new TextEncoder().encode("loopstart")]), loopend: has([...new TextEncoder().encode("loopend")]),
  cc7: has([0xb0, 7, 100]) || has([0xb3, 7, 60])}}));
"""


def run(bake):
    out = subprocess.run(["node", "--input-type=module", "-e", SCRIPT.format(url=json.dumps(SMF.as_uri()), bake=str(bake).lower())],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_round_trip_notes_tempos_loop_markers():
    r = run(False)
    assert r["ppq"] == 480 and r["timesigs"] == [{"tick": 0, "num": 3, "den": 4}]
    assert [t["tick"] for t in r["tempos"]] == [0, 960] and [round(60e6 / t["usPerQ"]) for t in r["tempos"]] == [90, 120]
    chans = [t for t in r["tracks"] if t]
    assert chans[0] == [{"t0": 0, "t1": 480, "pitch": 60, "vel": 90, "ch": 0}, {"t0": 480, "t1": 960, "pitch": 62, "vel": 80, "ch": 0},
                        {"t0": 960, "t1": 1100, "pitch": 64, "vel": 100, "ch": 0}]
    assert chans[1] == [{"t0": 0, "t1": 240, "pitch": 40, "vel": 70, "ch": 3}]
    assert r["loopstart"] and r["loopend"]


def test_live_midi_carries_no_volume_events_but_export_does():
    # a loop wrap replays controller events: live files must not contain CC7 (it would undo the mixer), exports must
    assert run(False)["cc7"] is False
    assert run(True)["cc7"] is True
