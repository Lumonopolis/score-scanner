"""Speed work for photos and the hosted GPU path: first system on photos, GPU refusal fallback, timings, start-up self-check, Space parity."""
import gzip
import re
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from scorescan import layout, omr, photo, selfcheck, timing  # noqa: E402
from scorescan.pipeline import GPU_FALLBACK_NOTE, scan_stream  # noqa: E402

SATB = ROOT / "tests" / "data" / "satb"
HYMN = SATB / "bcb1922-018-hail-jesu-christ.jpg"


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    d = tmp_path_factory.mktemp("variants")
    subprocess.run([sys.executable, str(ROOT / "photo_variants.py"), str(HYMN), str(d)], check=True, capture_output=True)
    return d


@pytest.mark.parametrize("kind", ["photo", "lowlight", "tilt30", "curl"])
def test_photo_output_gives_the_first_system(photos, tmp_path, kind):
    """The photo step's page has a dark strip at the page edge and thin, resampled system lines: all four hymn systems
    (two staves each) must still be found, so the first system can be read alone as on a scan."""
    src = photos / f"{HYMN.stem}-{kind}.jpg"
    pages = omr.load_pages(src, tmp_path)
    out = photo.prepare_pages(src, pages, tmp_path)
    page = layout.analyze(cv2.imread(str(out[0]), cv2.IMREAD_GRAYSCALE))
    groups = [len(g) for g in layout.joined_groups(page)]
    assert groups == [2, 2, 2, 2] if kind != "curl" else groups[:3] == [2, 2, 2]   # curl: the page's bottom is still wavy
    crop = layout.first_system_crop(page)
    assert crop is not None and crop[1] == 2


def test_edge_strip_does_not_join_systems():
    import numpy as np

    page = layout.analyze(cv2.imread(str(HYMN), cv2.IMREAD_GRAYSCALE))
    assert [len(g) for g in layout.joined_groups(page)] == [2, 2, 2, 2]
    page.binary[:, 6:12] = 255   # a full-height dark strip at the page edge, as a photographed edge leaves
    page.binary[:, -10:] = 255
    assert [len(g) for g in layout.joined_groups(page)] == [2, 2, 2, 2]
    assert isinstance(page.binary, np.ndarray)


def test_gap_sizes_group_systems_when_no_line_is_seen():
    mk = lambda top: layout.Staff([top + 16 * k for k in range(5)], 100, 1400)
    # staves 64 px tall; gaps inside a system 100, between systems 180
    tops, y = [], 0
    for sys_ in range(3):
        for k in range(2):
            tops.append(y)
            y += 64 + (100 if k == 0 else 180)
    st = [mk(t) for t in tops]
    assert [len(g) for g in layout._groups_by_gaps(st)] == [2, 2, 2]
    even = [mk(i * 200) for i in range(6)]   # equal gaps: no grouping is guessed
    assert layout._groups_by_gaps(even) is None


# ---- GPU refusal ---------------------------------------------------------------------------------------------------------

class _Reader:
    device = "cpu"
    load_seconds = 0.0

    def __init__(self, tag):
        self.tag, self.calls = tag, 0

    def read_page(self, image, sp):
        self.calls += 1
        from ui.stub_engine import closed_score
        from scorescan.musicxml import tostring  # noqa: F401
        stem = "bcb1922-018-hail-jesu-christ"
        return closed_score(gzip.decompress((ROOT / "tests/data/engrave" / f"{stem}.musicxml.gz").read_bytes())).decode(), {"read": 0.01}


@pytest.fixture
def inproc(monkeypatch):
    monkeypatch.setenv("SCORESCAN_ENGINE_INPROCESS", "1")
    monkeypatch.delenv("SCORESCAN_FORCE_GPU_REFUSAL", raising=False)
    gpu, cpu = _Reader("gpu"), _Reader("cpu")
    be = omr.CopistaServerBackend
    monkeypatch.setattr(be, "_inproc", gpu)
    monkeypatch.setattr(be, "_cpu_inproc", cpu)
    monkeypatch.setattr(be, "_decorated_fn", None)
    monkeypatch.setattr(be, "available", lambda self: (True, "ok"))
    yield be, gpu, cpu
    monkeypatch.setattr(be, "inprocess_decorator", None)


def _quota_error():
    import gradio as gr
    return gr.Error("You have exceeded your GPU quota (60s requested vs. 0s left).", title="ZeroGPU quota exceeded")


def test_gpu_refusal_reads_on_cpu_and_says_so(inproc, tmp_path):
    be, gpu, cpu = inproc

    def refusing(fn):
        def run(*a, **k):
            raise _quota_error()
        return run
    be.inprocess_decorator = staticmethod(refusing)
    with timing.record() as rec:
        xml, tm = be().recognize_timed(SATB / "bcb1922-018-hail-jesu-christ.jpg")
    assert cpu.calls == 1 and gpu.calls == 0
    assert "quota" in tm["gpu_fallback"].lower()
    assert rec.seconds["cpu_fallback_work"] >= 0 and timing.public(rec)["gpu"]["refused"] is True
    assert b"<score-partwise" in xml


def test_forced_refusal_and_scan_stream_status(inproc, tmp_path, monkeypatch):
    be, gpu, cpu = inproc
    be.inprocess_decorator = staticmethod(lambda fn: fn)
    monkeypatch.setenv("SCORESCAN_FORCE_GPU_REFUSAL", "1")
    events = list(scan_stream(HYMN, tmp_path, read_lyrics=False, partial=True))
    notes = [e.message for e in events if e.kind == "status" and e.message == GPU_FALLBACK_NOTE]
    assert notes == [GPU_FALLBACK_NOTE]   # said once, even though the first system and the page both went to the CPU
    assert events[-1].kind == "final" and cpu.calls >= 1 and gpu.calls == 0


def test_gpu_path_splits_wait_and_work_and_real_errors_are_not_hidden(inproc):
    be, gpu, cpu = inproc
    import time as _t

    def slow_queue(fn):
        def run(*a, **k):
            _t.sleep(0.2)   # the wait for the GPU
            return fn(*a, **k)
        return run
    be.inprocess_decorator = staticmethod(slow_queue)
    with timing.record() as rec:
        _, tm = be().recognize_timed(HYMN)
    assert gpu.calls == 1 and cpu.calls == 0 and "gpu_fallback" not in tm
    assert 0.15 <= tm["gpu_wait"] < 1.0 and tm["gpu_work"] < tm["gpu_wait"]
    assert abs(rec.seconds["gpu_wait"] - tm["gpu_wait"]) < 0.01
    # an error inside the engine is a failed page, not a GPU refusal
    be._decorated_fn = None
    gpu.read_page = lambda image, sp: (_ for _ in ()).throw(ValueError("bad page"))
    with pytest.raises(omr.OMRError, match="bad page"):
        be().recognize_timed(HYMN)
    assert cpu.calls == 0


def test_timing_iterate_uses_one_recorder_across_threads():
    rec = timing.Recorder()

    def gen():
        for i in range(3):
            with timing.stage("step"):
                pass
            yield i
    out = []
    it = timing.iterate(gen(), rec)
    for _ in range(3):   # each step resumed on a different thread, as Gradio does
        t = threading.Thread(target=lambda: out.append(next(it)))
        t.start()
        t.join()
    assert out == [0, 1, 2] and rec.calls["step"] == 3
    pub = timing.public(rec)
    assert set(pub["gpu"]) == {"wait", "work", "refused"} and "stages" in pub and "total" in pub


# ---- start-up self-check and Space parity -----------------------------------------------------------------------------------

def test_selfcheck_reports_each_gap(tmp_path, monkeypatch):
    monkeypatch.delenv("SCORESCAN_LYRIC_MODEL", raising=False)
    monkeypatch.setattr(selfcheck, "tesseract_langs", lambda: ({"eng", "deu", "osd"}, ""))
    p = selfcheck.run(tmp_path)
    assert any("fra" in x and "lat" in x and "fin" in x and "eng" not in x.split("missing:")[1] for x in p)
    assert any("lyric reader model not found" in x for x in p)
    assert sum("player file missing" in x for x in p) == len(selfcheck.PLAYER_FILES)
    m = tmp_path / "lyricreader" / "model"; m.mkdir(parents=True)
    (m / "lyricreader.onnx").write_text("version https://git-lfs.github.com/spec/v1\n")
    assert any("LFS pointer" in x for x in selfcheck.run(tmp_path))
    monkeypatch.setattr(selfcheck, "tesseract_langs", lambda: (None, "the tesseract program is not installed"))
    assert selfcheck.run(tmp_path)[0] == "the tesseract program is not installed"


def test_selfcheck_clean_on_the_real_tree():
    langs, _ = selfcheck.tesseract_langs()
    if langs is None or not set(selfcheck.REQUIRED_LANGS) <= langs:
        pytest.skip("tesseract packs not installed here")
    probs = [p for p in selfcheck.run(ROOT) if "lyric reader model" not in p]   # the model is deployed separately
    assert probs == []


def test_gpu_space_matches_docker_build():
    if not (ROOT / "space" / "Dockerfile").exists():
        pytest.skip("the Docker build is not in this checkout")
    docker = (ROOT / "space" / "Dockerfile").read_text()
    apt = set(re.findall(r"tesseract-ocr(?:-[a-z]+)?", docker))
    pk = set((ROOT / "space_gpu" / "packages.txt").read_text().split())
    assert apt <= pk, f"Docker installs {apt - pk} that the GPU Space lacks"
    for lang in selfcheck.REQUIRED_LANGS:
        assert f"tesseract-ocr-{lang}" in pk
    lfs = lambda f: set(re.findall(r"printf '%s filter=lfs.*?' ((?:\"[^\"]+\" ?)+)", (ROOT / "space" / f).read_text())[0].replace('"', "").replace("app/", "").split())
    assert lfs("build_space_repo.sh") <= lfs("build_gpu_space_repo.sh")
    gpu_build = (ROOT / "space" / "build_gpu_space_repo.sh").read_text()
    for needle in ("lyricreader/model", "static/score_player", "tests/data/satb", "scorescan"):
        assert needle in gpu_build
    assert "selfcheck" in (ROOT / "space_gpu" / "app.py").read_text()


def test_final_message_carries_timings_when_asked(tmp_path, monkeypatch):
    """run_scan's last message has ``timings`` (stages in seconds, GPU split) only with SCORESCAN_TIMINGS=1."""
    import json
    from ui import stub_engine
    import app as appmod

    stub_engine.install()
    monkeypatch.setattr(appmod, "TIMINGS", True)
    last = None
    for out in appmod.run_scan(str(HYMN), "copista", "none", False, "German + English + French", "Detect automatically", ""):
        last = json.loads(out[0])
    assert last["kind"] == "final"
    t = last["timings"]
    assert {"load_pages", "photo", "layout", "engine"} <= set(t["stages"]) and t["total"] > 0
    assert t["gpu"] == {"wait": 0.0, "work": 0.0, "refused": False}
    monkeypatch.setattr(appmod, "TIMINGS", False)
    for out in appmod.run_scan(str(HYMN), "copista", "none", False, "German + English + French", "Detect automatically", ""):
        last = json.loads(out[0])
    assert "timings" not in last
