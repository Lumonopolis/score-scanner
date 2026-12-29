"""UI text depends on where the app runs; nothing persists outside the private temp directory."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app  # noqa: E402
import tempfile  # noqa: E402


def test_text_local_vs_hosted(monkeypatch):
    for k in ("SPACE_ID", "SPACE_HOST", "SCORESCAN_HOSTED", "GRADIO_SERVER_NAME"):
        monkeypatch.delenv(k, raising=False)
    assert app.where_running() == "local"
    assert "on this computer" in app.privacy_text() and "within 35 minutes" in app.privacy_text()
    monkeypatch.setenv("SPACE_ID", "someone/score")
    assert app.where_running() == "space"
    t = app.privacy_text()
    assert "goes to this server" in t and "not passed on" in t and "on this computer" not in t
    assert "deletes it" in t and "within 35 minutes" in t
    monkeypatch.delenv("SPACE_ID")
    monkeypatch.setenv("GRADIO_SERVER_NAME", "0.0.0.0")
    assert app.where_running() == "server" and "goes to the server this page comes from" in app.privacy_text()
    assert "on this computer" not in app.privacy_text()


def test_the_35_minutes_in_the_text_are_what_the_code_does():
    """35 = the longer of (result folder: SESSION_TTL + one sweep) and (Gradio cache: CACHE_AGE + one cache sweep)."""
    assert app.SESSION_TTL == 1800 and app.CACHE_AGE == 1800 and app.CACHE_SWEEP == 300 and app.SWEEP_EVERY <= 300
    assert app.keep_minutes() == 35
    assert "within 35 minutes" in app.privacy_text("space")


def test_sweeper_removes_result_folders_after_the_age_even_when_the_page_was_closed():
    """Gradio keeps the state of a closed page for an hour; the sweeper is what makes the stated bound true."""
    import time
    old = Path(tempfile.mkdtemp(prefix="scan_"))
    new = Path(tempfile.mkdtemp(prefix="scan_"))
    (old / "score.musicxml").write_text("x")
    (new / "score.musicxml").write_text("x")
    other = Path(tempfile.mkdtemp(prefix="other_"))
    now = time.time()
    os.utime(old, (now - app.SESSION_TTL - 5,) * 2)
    gone = app.sweep_results(now)
    assert gone == [old.name] and not old.exists() and new.exists() and other.exists()
    app.sweep_results(now + app.SESSION_TTL + 10)
    assert not new.exists() and other.exists()
    other.rmdir()


def test_private_tmp_is_where_tempfiles_go():
    import tempfile
    assert Path(tempfile.gettempdir()) == app.PRIVATE_TMP
    assert os.environ["GRADIO_TEMP_DIR"].startswith(str(app.PRIVATE_TMP))


def test_msg_keeps_per_scan_id_isolated():
    import json
    a = json.loads(app._msg("status", note="a", scan_id=101))
    b = json.loads(app._msg("status", note="b", scan_id=202))
    assert a["scan"] == 101 and b["scan"] == 202 and b["seq"] > a["seq"]


def test_multi_photo_upload_loads_all_pages_in_order(tmp_path):
    from PIL import Image
    from scorescan import omr, pipeline

    p1, p2 = tmp_path / "p1.png", tmp_path / "p2.png"
    Image.new("RGB", (120, 160), (240, 240, 240)).save(p1)
    Image.new("RGB", (120, 160), (200, 200, 200)).save(p2)
    out = omr.load_pages([p1, p2], tmp_path / "work")
    assert [p.name for p in out] == ["page001.png", "page002.png"]
    assert pipeline.source_of([p1, p2]) == "image"
    assert pipeline.source_of([tmp_path / "a.pdf"]) == "pdf"
    assert app._normalize_uploads([str(p1), str(p2)]) == [p1, p2]
    assert app.camera_to_file(str(p2), [str(p1)]) == [str(p1), str(p2)]


def _snapshot(dirs):
    out = set()
    for d in dirs:
        for r, _, fs in os.walk(d):
            if "__pycache__" in r or "/.cache/huggingface" in r:
                continue
            out.update(os.path.join(r, f) for f in fs)
    return out


@pytest.mark.e2e
def test_scan_writes_nothing_outside_private_dir_and_cache_is_swept(tmp_path):
    """Run the real server with a fresh HOME and TMPDIR, scan a page through the API, list every file created."""
    from conftest import needs_copista, omr_ready
    if not omr_ready()[0]:
        pytest.skip("copista not available")
    from gradio_client import Client, handle_file
    home, tmp = tmp_path / "home", tmp_path / "tmp"
    home.mkdir(); tmp.mkdir()
    port = 7899
    env = {**os.environ, "HOME": str(home), "TMPDIR": str(tmp), "PORT": str(port), "SCORESCAN_CACHE_SWEEP": "3",
           "SCORESCAN_CACHE_AGE": "6", "OMP_NUM_THREADS": "2", "MPLCONFIGDIR": str(home / "mpl")}
    p = subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=tmp_path, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(90):
            try:
                c = Client(f"http://127.0.0.1:{port}", verbose=False)
                break
            except Exception:
                time.sleep(1)
        else:
            pytest.fail("app did not start")
        page = ROOT / "tests" / "data" / "satb" / "bcb1922-018-hail-jesu-christ.jpg"
        before = _snapshot([home, tmp_path / "cwd"]) | set()
        res = c.predict([handle_file(str(page))], "copista", "none", True, "German + English + French",
                        "Detect automatically", "", api_name="/scan")
        final = json.loads(res[0])                                 # the last message to the player: the score and the scan's checks
        assert "<score-partwise" in final["xml"] and any("choir score with Soprano, Alto, Tenor, Bass" in m for m in final["checks"]["messages"])
        during = _snapshot([tmp])
        assert during, "expected temp files under TMPDIR while the session is alive"
        # every file lives in the one private directory under TMPDIR
        privs = {Path(f).relative_to(tmp).parts[0] for f in during}
        assert len(privs) == 1 and next(iter(privs)).startswith("scorescan_private_"), privs
        new_home = _snapshot([home]) - before
        assert not [f for f in new_home if "__pycache__" not in f and "/mpl/" not in f and ".music21" not in f
                                  and "/.cache/scorescan/wordlists/" not in f]  # dictionaries made from the language packs, no user data, new_home
        # the Gradio cache (upload + result copies) is swept
        priv = tmp / next(iter(privs)) / "gradio"
        deadline = time.time() + 40
        while time.time() < deadline and any(priv.rglob("*.jpg")):
            time.sleep(2)
        assert not list(priv.rglob("*.jpg")), "uploaded page still in the cache after the sweep age"
    finally:
        p.terminate()
        p.wait(20)
    left = [x.name for x in tmp.iterdir() if not x.name.startswith("pulse-")]  # pulse-*: PulseAudio socket dir made by libfluidsynth, no data
    assert not left, f"private directory not removed at exit: {left}"


def test_onnx_runtime_leaves_no_session_file_in_tmpdir(tmp_path):
    """ONNX Runtime 1.32 writes its telemetry session to $TMPDIR/.ses on import unless ORT_DISABLE_TELEMETRY is set; scorescan sets it."""
    pytest.importorskip("onnxruntime")
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    env["TMPDIR"] = str(tmp_path)
    subprocess.run([sys.executable, "-c", "import scorescan, onnxruntime"], cwd=ROOT, env=env, check=True, capture_output=True)
    assert not list(tmp_path.iterdir())


def test_the_font_cache_is_built_before_the_server_listens(tmp_path):
    pytest.importorskip("matplotlib")
    env = {**os.environ, "MPLCONFIGDIR": str(tmp_path)}
    subprocess.run([sys.executable, "-c", "import app; app.warm_matplotlib()"], cwd=ROOT, env=env, check=True, capture_output=True)
    assert list(tmp_path.glob("fontlist-*.json"))
