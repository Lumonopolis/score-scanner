"""One GPU acquisition per scan on the ZeroGPU Space, tested on the CPU with a fake ``spaces`` module that counts acquisitions
(``spaces.GPU`` call = one queue wait) and records the order in which the generator yields."""
import gzip
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from scorescan import gpu_session, omr, sms, sms_worker, timing  # noqa: E402
from scorescan.pipeline import GPU_FALLBACK_NOTE, scan_stream  # noqa: E402

SATB = ROOT / "tests" / "data" / "satb"
HYMN = SATB / "bcb1922-018-hail-jesu-christ.jpg"
BAR = "clef-G2 key-0 time-4/4 note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline note-L3_2 note-S3_4 note-L4_4 barline".split()


class FakeSpaces(types.ModuleType):
    """``spaces.GPU(duration=n)``: each *call* of the decorated generator function is one acquisition, preceded by a queue wait.
    Plain (non-generator) functions are counted too, so a scan that opens a second session through another decorated call is seen."""

    def __init__(self, wait=0.0, refuse=None, refuse_after=None):
        super().__init__("spaces")
        self.wait, self.refuse, self.refuse_after = wait, refuse, refuse_after
        self.acquisitions, self.durations, self.log = 0, [], []

    def GPU(self, duration=60):  # noqa: N802 - the real name
        def deco(fn):
            import inspect

            assert inspect.isgeneratorfunction(fn), "ZeroGPU gets a generator function"

            def run(*a, **k):
                self.acquisitions += 1
                self.durations.append(duration(*a, **k) if callable(duration) else duration)   # a dynamic duration is computed from the call's arguments
                if self.refuse is not None and self.refuse_after is None:
                    raise self.refuse
                time.sleep(self.wait)   # "Waiting for a GPU"
                for n, item in enumerate(fn(*a, **k)):
                    if self.refuse is not None and n == self.refuse_after:
                        raise self.refuse
                    self.log.append((time.perf_counter(), item[0], item[1]))
                    yield item
            return run
        return deco


class Reader:
    device = "cpu"
    load_seconds = 0.0

    def __init__(self, tag, delay=0.0, log=None):
        self.tag, self.calls, self.delay, self.log = tag, 0, delay, log if log is not None else []

    def read_page(self, image, sp):
        self.calls += 1
        time.sleep(self.delay)
        from ui.stub_engine import closed_score
        stem = "bcb1922-018-hail-jesu-christ"
        self.log.append((self.tag, Path(image).name, sp))
        return closed_score(gzip.decompress((ROOT / "tests/data/engrave" / f"{stem}.musicxml.gz").read_bytes())).decode(), {"read": 0.01}


def fake_read(scanner, image):
    return {"lines": [{"checked": BAR, "written": BAR, "sure": [1.0], "box": {"x0": 0, "x1": 10, "ys": [0, 1, 2, 3, 4], "space": 1}}], "image": [1, 1],
            "device": scanner, "failed": 0, "mended": 0, "timings": {"read": 0.1, "staves": 1, "per_staff": 0.1}}


@pytest.fixture
def space(monkeypatch):
    monkeypatch.setenv("SCORESCAN_ENGINE_INPROCESS", "1")
    monkeypatch.delenv("SCORESCAN_FORCE_GPU_REFUSAL", raising=False)
    monkeypatch.delenv("SMS_PYTHON", raising=False)
    be = omr.CopistaServerBackend
    gpu, cpu = Reader("gpu", delay=0.3), Reader("cpu")
    monkeypatch.setattr(be, "_inproc", gpu)
    monkeypatch.setattr(be, "_cpu_inproc", cpu)
    monkeypatch.setattr(be, "inprocess_decorator", None)
    monkeypatch.setattr(be, "available", lambda self: (True, "ok"))
    monkeypatch.setattr(sms_worker, "read_image", fake_read)
    monkeypatch.setattr(sms.SmsBackend, "scanner", classmethod(lambda cls, device=None: "gpu-model"))
    monkeypatch.setattr(sms.SmsBackend, "_cpu", classmethod(lambda cls: "cpu-model"))
    monkeypatch.setattr(sms.SmsBackend, "inprocess_decorator", None)
    monkeypatch.setattr(sms.SmsBackend, "available", lambda self: (True, "ok"))
    monkeypatch.setattr(gpu_session, "_decorated", {})
    monkeypatch.setattr(gpu_session, "decorator", None)

    def install(**kw):
        fake = FakeSpaces(**kw)
        gpu_session.install(fake)
        return fake, gpu, cpu
    return install


def test_a_scan_opens_one_gpu_session_and_yields_the_first_system_before_the_page(space, tmp_path):
    fake, gpu, cpu = space(wait=0.2)
    marks = {}
    with timing.record() as rec:
        events = []
        for e in scan_stream(HYMN, tmp_path, read_lyrics=False, partial=True, reader="auto"):
            marks.setdefault(e.kind, time.perf_counter())
            events.append(e)
    kinds = [e.kind for e in events]
    assert kinds.index("partial") < kinds.index("page") < kinds.index("final")
    assert fake.acquisitions == 1 and fake.durations == [11]          # copista (first system, page) and the reader: ONE acquisition
    order = [(k, key) for _t, k, key in fake.log]
    assert order == [("copista", "first"), ("copista", ("page", 1)), ("sms", "reader")]   # in the order the user needs them
    # the first system reached the UI while the GPU was still reading the page (the page read takes 0.3 s)
    t_first_yield, t_page_yield = fake.log[0][0], fake.log[1][0]
    assert marks["partial"] < t_page_yield and t_first_yield < t_page_yield
    assert gpu.calls == 2 and cpu.calls == 0
    t = timing.public(rec)
    assert t["gpu"]["refused"] is False and t["gpu"]["wait"] >= 0.15 and t["gpu"]["work"] >= 0.5    # wait counted once per scan, work per task
    assert rec.calls["gpu_wait"] == 1


def test_without_partial_and_with_the_reader_off_one_session_with_the_page_alone(space, tmp_path):
    fake, gpu, cpu = space()
    events = list(scan_stream(HYMN, tmp_path, read_lyrics=False, partial=False, reader="off"))
    assert events[-1].kind == "final" and fake.acquisitions == 1
    assert [(k, key) for _t, k, key in fake.log] == [("copista", ("page", 1))]


def test_a_refused_acquisition_reads_everything_on_the_cpu_and_says_so_once(space, tmp_path):
    import gradio as gr
    fake, gpu, cpu = space(refuse=gr.Error("You have exceeded your GPU quota (60s requested vs. 0s left).", title="ZeroGPU quota exceeded"))
    with timing.record() as rec:
        events = list(scan_stream(HYMN, tmp_path, read_lyrics=False, partial=True, reader="auto"))
    assert fake.acquisitions == 1 and gpu.calls == 0 and cpu.calls == 2   # first system and page on the CPU
    assert [e.message for e in events if e.message == GPU_FALLBACK_NOTE] == [GPU_FALLBACK_NOTE]
    assert events[-1].kind == "final" and timing.public(rec)["gpu"]["refused"] is True


def test_a_refusal_after_some_results_reads_only_the_rest_on_the_cpu(space, tmp_path):
    import gradio as gr
    fake, gpu, cpu = space(refuse=gr.Error("GPU task aborted", title="ZeroGPU"), refuse_after=1)   # the first system came, then the GPU went away
    events = list(scan_stream(HYMN, tmp_path, read_lyrics=False, partial=True, reader="auto"))
    assert gpu.calls == 2 and cpu.calls == 1 and fake.acquisitions == 1     # first system on the GPU (and the page already read, in the fake), rest on CPU
    assert events[-1].kind == "final"


def test_a_real_error_inside_the_gpu_function_is_not_taken_for_a_refusal(space, tmp_path):
    fake, gpu, cpu = space(refuse=ValueError("a real bug"), refuse_after=0)
    with pytest.raises(Exception, match="a real bug"):
        list(scan_stream(HYMN, tmp_path, read_lyrics=False, partial=True, reader="off"))
    assert cpu.calls == 0


def test_an_engine_error_on_one_page_is_that_pages_error_only(space, tmp_path):
    fake, gpu, cpu = space()

    def read_page(image, sp):
        raise RuntimeError("detector exploded")
    gpu.read_page = read_page
    s = gpu_session.GpuSession([("copista", "first", HYMN, None)]).start()
    with pytest.raises(omr.OMRError, match="detector exploded"):
        s.copista("first")
    assert fake.acquisitions == 1


def test_forced_refusal_reads_on_the_cpu_without_opening_a_session(space, tmp_path, monkeypatch):
    fake, gpu, cpu = space()
    monkeypatch.setenv("SCORESCAN_FORCE_GPU_REFUSAL", "1")
    events = list(scan_stream(HYMN, tmp_path, read_lyrics=False, partial=True, reader="auto"))
    assert fake.acquisitions == 0 and gpu.calls == 0 and cpu.calls == 2 and events[-1].kind == "final"


def test_later_pages_get_their_staff_space_and_all_pages_are_in_the_one_session(space, tmp_path):
    fake, gpu, cpu = space()
    log = gpu.log
    s = gpu_session.GpuSession([("copista", ("page", 1), HYMN, 11.0), ("copista", ("page", 2), HYMN, 12.5), ("sms", "reader", [HYMN, HYMN], None)]).start()
    xml, tm = s.copista(("page", 2))
    assert b"<score-partwise" in xml and fake.acquisitions == 1
    assert log == [("gpu", HYMN.name, 11.0), ("gpu", HYMN.name, 12.5)]   # staff-space hints reach the engine per page
    assert len(s.reader_view().read_images([HYMN, HYMN])) == 2 and fake.acquisitions == 1
    assert fake.durations == [11 + 4]   # first page 11 s, one more page 4 s


def test_duration_follows_the_pages_and_the_environment(monkeypatch):
    t = lambda n: [("copista", "first", "a", 1.0)] + [("copista", ("page", i), "a", 1.0) for i in range(1, n + 1)] + [("sms", "reader", ["a"] * n, None)]
    assert [gpu_session.duration_for(t(n)) for n in (1, 2, 5)] == [11, 15, 27]
    monkeypatch.setenv("SCORESCAN_GPU_SECONDS", "7.2")
    monkeypatch.setenv("SCORESCAN_GPU_PAGE_SECONDS", "2")
    assert [gpu_session.duration_for(t(n)) for n in (1, 3)] == [8, 12]
    assert gpu_session.duration_for([("sms", "reader", ["a", "b"], None)]) == 8   # a refused photo: the reader on the raw picture alone


def test_a_scan_without_the_session_decorator_works_as_before(space, tmp_path):
    fake, gpu, cpu = space()
    gpu_session.decorator = None
    events = list(scan_stream(HYMN, tmp_path, read_lyrics=False, partial=True, reader="off"))
    assert events[-1].kind == "final" and fake.acquisitions == 0 and gpu.calls == 2


def test_the_space_app_installs_the_session_decorator_and_no_per_call_ones():
    src = (ROOT / "space_gpu" / "app.py").read_text()
    assert "gpu_session.install(spaces" in src
    assert "inprocess_decorator = staticmethod(spaces.GPU" not in src


def test_gpu_duration_tool_from_measured_rows(tmp_path, capsys):
    import json
    sys.path.insert(0, str(ROOT / "tools"))
    import gpu_duration

    rows = [{"timings": {"stages": {"gpu_wait": 2.0, "gpu_work": w, "sms_gpu_work": 0.5}, "calls": {"gpu_work": 2}, "gpu": {"refused": False}}} for w in (1.0, 1.2, 1.4, 1.6, 2.0)]
    rows.append({"timings": {"stages": {"cpu_fallback_work": 9.0}, "calls": {}, "gpu": {"refused": True}}})
    f = tmp_path / "r.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    gpu_duration.main([str(f)])
    out = capsys.readouterr().out
    assert "6 scans with timings, 1 refused" in out and "p95 2.42 s" in out   # work 1.5..2.5 s per scan: p95 of [1.5,1.7,1.9,2.1,2.5] = 2.42
    assert "SCORESCAN_GPU_SECONDS=5" in out and "SCORESCAN_GPU_PAGE_SECONDS=3" in out     # ceil(2.42*1.3+1.5)=5 ; mean 0.64/task*3 -> 2 -> max(2, ..)
