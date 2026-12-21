"""Per-stage wall-clock timing for the scan pipeline.

``with timing.stage("layout"): ...`` adds the elapsed seconds to the recorder that is active in the current thread
(``with timing.record() as rec: scan(...)``); without a recorder it costs one dict lookup. Stages may repeat (per page);
their seconds are summed and the call count kept. ``mark`` records a point in time since the recorder started
(``first_result`` = the first partial score handed to the UI).
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager

_local = threading.local()


class Recorder:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.marks: dict[str, float] = {}

    def add(self, name: str, secs: float) -> None:
        self.seconds[name] = self.seconds.get(name, 0.0) + secs
        self.calls[name] = self.calls.get(name, 0) + 1

    def as_dict(self) -> dict:
        return {"stages": {k: round(v, 3) for k, v in self.seconds.items()}, "calls": dict(self.calls),
                "marks": {k: round(v, 3) for k, v in self.marks.items()},
                "total": round(time.perf_counter() - self.t0, 3)}


def current() -> Recorder | None:
    return getattr(_local, "rec", None)


@contextmanager
def record():
    prev = current()
    rec = Recorder()
    _local.rec = rec
    try:
        yield rec
    finally:
        _local.rec = prev


@contextmanager
def stage(name: str):
    rec = current()
    t = time.perf_counter()
    try:
        yield
    finally:
        if rec is not None:
            rec.add(name, time.perf_counter() - t)


def mark(name: str) -> None:
    rec = current()
    if rec is not None and name not in rec.marks:
        rec.marks[name] = time.perf_counter() - rec.t0


def add(name: str, secs: float) -> None:
    rec = current()
    if rec is not None:
        rec.add(name, secs)


@contextmanager
def use(rec: "Recorder | None"):
    """Make ``rec`` the recorder of the current thread (a worker thread that should add to the caller's profile)."""
    prev = current()
    _local.rec = rec
    try:
        yield
    finally:
        _local.rec = prev


def iterate(gen, rec: "Recorder"):
    """Yield from ``gen`` with ``rec`` active for every step.  A Gradio generator may be resumed on a different worker
    thread each time, and the recorder is per thread, so it is made current around each ``next`` instead of once."""
    it = iter(gen)
    while True:
        with use(rec):
            try:
                item = next(it)
            except StopIteration:
                return
        yield item


def public(rec: "Recorder") -> dict:
    """The ``timings`` object of the final player message: seconds per stage, plus the GPU wait / GPU work split."""
    d = rec.as_dict()
    st = d["stages"]
    d["gpu"] = {"wait": st.get("gpu_wait", 0.0), "work": st.get("gpu_work", 0.0), "refused": bool(st.get("cpu_fallback_work"))}
    return d
