"""EngineProcess (the long-lived copista worker client) against a stub worker that speaks the same protocol."""
import json
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scorescan import omr  # noqa: E402

FIXTURE = ROOT / "tests" / "data" / "player" / "voice-piano.musicxml"

STUB = textwrap.dedent('''
    import json, os, sys, time
    from pathlib import Path
    mode = os.environ.get("STUB_START", "ok")
    if mode == "fatal":
        print(json.dumps({"event": "fatal", "error": "models missing"}), flush=True); sys.exit(2)
    print(json.dumps({"event": "ready", "device": "cpu", "load_seconds": 0.0}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req.get("op") == "quit":
            break
        name = Path(req["image"]).name
        if name == "crash.png":
            sys.stderr.write("segfault-ish\\n"); sys.stderr.flush(); os._exit(3)
        if name == "error.png":
            print(json.dumps({"event": "error", "id": req["id"], "error": "Traceback: boom"}), flush=True); continue
        if name == "hang.png":
            time.sleep(60)
        Path(req["out_dir"]).mkdir(parents=True, exist_ok=True)
        out = Path(req["out_dir"]) / (req["id"] + ".musicxml")
        out.write_text(Path(os.environ["STUB_XML"]).read_text())
        print(json.dumps({"event": "page", "id": req["id"], "xml": str(out), "timings": {"sp": req.get("sp")}}), flush=True)
''')


@pytest.fixture()
def proc(tmp_path, monkeypatch):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    monkeypatch.setenv("STUB_XML", str(FIXTURE))
    p = omr.EngineProcess(sys.executable, stub, "cpu")
    yield p
    p.close()


def _req(tmp_path, name):
    return {"id": "r", "image": str(tmp_path / name), "out_dir": str(tmp_path / "out"), "sp": 12.5}


def test_page_and_timings(proc, tmp_path):
    ev = list(proc.request(_req(tmp_path, "ok.png"), 20))
    assert [e["event"] for e in ev] == ["page"] and ev[0]["timings"] == {"sp": 12.5}
    assert proc.info["event"] == "ready"
    first_pid = proc.proc.pid
    list(proc.request(_req(tmp_path, "ok.png"), 20))
    assert proc.proc.pid == first_pid, "the worker must be reused between pages"


def test_error_event_raises_with_context_and_worker_stays_up(proc, tmp_path):
    with pytest.raises(omr.OMRError, match="error.png.*boom"):
        list(proc.request(_req(tmp_path, "error.png"), 20))
    pid = proc.proc.pid
    assert list(proc.request(_req(tmp_path, "ok.png"), 20))[0]["event"] == "page"
    assert proc.proc.pid == pid


def test_crash_reports_stderr_then_restarts(proc, tmp_path):
    with pytest.raises(omr.OMRError, match="exited.*code 3.*segfault-ish"):
        list(proc.request(_req(tmp_path, "crash.png"), 20))
    assert list(proc.request(_req(tmp_path, "ok.png"), 20))[0]["event"] == "page"


def test_timeout_kills_the_worker_and_the_next_request_works(proc, tmp_path):
    with pytest.raises(omr.OMRError, match="no answer within"):
        list(proc.request(_req(tmp_path, "hang.png"), 1.0))
    assert list(proc.request(_req(tmp_path, "ok.png"), 20))[0]["event"] == "page"


def test_fatal_start_is_reported(tmp_path, monkeypatch):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    monkeypatch.setenv("STUB_START", "fatal")
    p = omr.EngineProcess(sys.executable, stub, "cpu")
    with pytest.raises(omr.OMRError, match="did not start.*models missing"):
        list(p.request(_req(tmp_path, "ok.png"), 20))


def test_backend_unavailable_without_weights(monkeypatch):
    monkeypatch.delenv("COPISTERIA_DIR", raising=False)
    ok, why = omr.get_backend("copista").available()
    assert not ok and "COPISTERIA_DIR" in why
    with pytest.raises(omr.OMRError, match="unavailable"):
        omr.get_backend("copista").recognize_timed(Path("x.png"))
