"""One GPU acquisition per scan (ZeroGPU).

Each ``@spaces.GPU`` call is queued on its own (``Waiting for a GPU``, 1.5-4.7 s a call on the busy shared queue).  A scan used to make
two or more: copista for the first system and for the page, the reader on the page images.  ``GpuSession`` runs *all* of a scan's
engine work inside **one** decorated generator that yields each result the moment it exists, in the order the user needs it: the
first system, then the pages, then the reader.  The caller (``pipeline.scan_stream``) takes each result with ``copista(key)`` /
``reader_view().read_images(...)``, which block until that result is in, while the GPU goes on with the next task.

The CPU stages (layout, the first-system crop, the staff space of later pages) run before the session starts, the voice split and
lyrics run in the caller while the generator works.  Nothing CPU-bound runs inside the GPU function.

* ``decorator`` is set by the Space (``spaces.GPU(duration=...)``); ``None`` = no session, the engines are called one by one as before.
* ZeroGPU refuses the acquisition (quota, no GPU, queue left, duration exceeded): every task without a result is read on the CPU by the
  second readers, said once (``fallback``); the scan never fails for it.  Any other error is raised from the call that needs the
  result, with context.  An error inside one task (a page copista cannot read) is that task's error only.
* Timings (``SCORESCAN_TIMINGS=1``): ``gpu_wait`` = the first result's arrival minus the work inside the GPU function (queue, allocation,
  moving the models), once per scan; ``gpu_work`` / ``sms_gpu_work`` = seconds inside the GPU function per task.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

from . import omr, timing

#: wraps the generator that does a scan's GPU work (the Space sets ``spaces.GPU(duration=...)``); None = no session
decorator = None
GPU_SECONDS_DEFAULT = 11        # first page: first system + page + reader + moving the models; an estimate until measured on the Space
GPU_PAGE_SECONDS_DEFAULT = 4    # each further page

_decorated: dict = {}


def duration_for(tasks) -> int:
    """Seconds of GPU to request for a scan (ZeroGPU schedules shorter requests sooner): ``SCORESCAN_GPU_SECONDS`` for the first page (first system,
    page and reader together, plus the move of the models to the GPU) and ``SCORESCAN_GPU_PAGE_SECONDS`` for every further page.  The defaults are
    estimates from the CPU profile and the authors' figures; ``tools/gpu_duration.py`` computes both from a measured run."""
    first = float(os.environ.get("SCORESCAN_GPU_SECONDS", GPU_SECONDS_DEFAULT))
    per_page = float(os.environ.get("SCORESCAN_GPU_PAGE_SECONDS", GPU_PAGE_SECONDS_DEFAULT))
    pages = sum(1 for t in tasks if t[0] == "copista" and t[1] != "first")
    if pages == 0:   # the reader alone (a refused photo read from the raw picture)
        pages = max(1, sum(len(t[2]) for t in tasks if t[0] == "sms") // 2)
    return int(-(-(first + per_page * max(0, pages - 1)) // 1))


def install(spaces_module, seconds: float | None = None) -> None:
    """Called by the Space's ``app.py``: one ``spaces.GPU`` acquisition per scan, asking for ``duration_for(tasks)`` seconds
    (a fixed ``seconds`` when given)."""
    global decorator
    decorator = spaces_module.GPU(duration=duration_for if seconds is None else int(seconds))


def enabled(copista_in_process: bool, reader_in_process: bool) -> bool:
    return decorator is not None and (copista_in_process or reader_in_process)


def _gpu_generator(kinds: frozenset):
    """The decorated generator for this set of task kinds, made once (the decorator registers the function with its scheduler)."""
    if kinds not in _decorated:
        from . import sms, sms_worker

        reader = omr.CopistaServerBackend._reader() if "copista" in kinds else None
        scanner = sms.SmsBackend.scanner() if "sms" in kinds else None

        def on_gpu(tasks):
            for kind, key, arg, sp in tasks:
                t = time.perf_counter()
                try:
                    if kind == "copista":
                        out = reader.read_page(arg, sp)
                    else:
                        out = [sms_worker.read_image(scanner, str(im)) for im in arg]
                except Exception as e:  # noqa: BLE001 - a task's own failure is that task's error, not the session's
                    yield (kind, key, False, f"{type(e).__name__}: {e}", time.perf_counter() - t)
                    continue
                yield (kind, key, True, out, time.perf_counter() - t)

        _decorated[kinds] = decorator(on_gpu)
    return _decorated[kinds]


class GpuSession:
    """``tasks``: ``("copista", key, image_path, staff_space)`` and ``("sms", key, [image_paths], None)``, in the order they should be read."""

    def __init__(self, tasks: list):
        if not tasks:
            raise ValueError("a GPU session needs at least one task")
        self.tasks = [(k, key, [str(p) for p in a] if k == "sms" else str(a), sp) for k, key, a, sp in tasks]
        self._cond = threading.Condition()
        self._results: dict = {}   # (kind, key) -> (ok, payload)
        self.fallback: str | None = None   # why the rest was read on the CPU
        self.sessions_opened = 0
        self.cancelled = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="gpu-session")
        self._rec = timing.current()

    # ---- driving
    def start(self) -> "GpuSession":
        self._thread.start()
        return self

    def cancel(self) -> None:
        """The scan was abandoned: stop asking for results (the generator is closed, which frees the GPU)."""
        self.cancelled = True

    def _put(self, kind, key, ok, payload) -> None:
        with self._cond:
            self._results[(kind, key)] = (ok, payload)
            self._cond.notify_all()

    def _pending(self) -> list:
        return [t for t in self.tasks if (t[0], t[1]) not in self._results]

    def _run(self) -> None:
        with timing.use(self._rec):
            try:
                self._run_gpu()
            except BaseException as e:  # noqa: BLE001 - every waiting call gets the error with context
                with self._cond:
                    for kind, key, _a, _s in self._pending():
                        self._results[(kind, key)] = (False, f"the GPU session failed: {type(e).__name__}: {e}")
                    self._cond.notify_all()

    def _run_gpu(self) -> None:
        exc: BaseException | None = None
        t0 = time.perf_counter()
        if os.environ.get("SCORESCAN_FORCE_GPU_REFUSAL") == "1":
            exc = RuntimeError("forced refusal (SCORESCAN_FORCE_GPU_REFUSAL=1)")
        else:
            kinds = frozenset(t[0] for t in self.tasks)
            gen = None
            try:
                self.sessions_opened += 1
                gen = _gpu_generator(kinds)(self.tasks)
                first = True
                for kind, key, ok, payload, inner in gen:
                    if first:   # the wait: everything before the first task's own work (queue, allocation, moving the models)
                        timing.add("gpu_wait", max(0.0, time.perf_counter() - t0 - inner))
                        first = False
                    timing.add("sms_gpu_work" if kind == "sms" else "gpu_work", inner)
                    self._put(kind, key, ok, payload)
                    if self.cancelled:
                        return
            except Exception as e:  # noqa: BLE001 - classified below
                if not omr.CopistaServerBackend.is_gpu_refusal(e):
                    raise
                exc = e
            finally:
                if gen is not None and hasattr(gen, "close"):
                    gen.close()
        if exc is not None and self._pending():
            self._read_on_cpu(exc, t0)

    def _read_on_cpu(self, exc: BaseException, t0: float) -> None:
        """ZeroGPU said no: every task still without a result is read by the CPU readers, in the same order."""
        from . import sms, sms_worker

        self.fallback = f"{type(exc).__name__}: {str(exc)[:120]}"
        print(f"ZeroGPU refused the call ({type(exc).__name__}: {str(exc)[:200]}); reading on the CPU", file=sys.stderr, flush=True)
        timing.add("gpu_refused_wait", time.perf_counter() - t0)
        for kind, key, arg, sp in self._pending():
            if self.cancelled:
                return
            t = time.perf_counter()
            try:
                if kind == "copista":
                    out = omr.CopistaServerBackend._cpu_reader().read_page(arg, sp)
                else:
                    cpu = sms.SmsBackend._cpu()
                    out = [sms_worker.read_image(cpu, im) for im in arg]
            except Exception as e:  # noqa: BLE001
                self._put(kind, key, False, f"{type(e).__name__}: {e}")
                continue
            timing.add("cpu_fallback_work", time.perf_counter() - t)
            self._put(kind, key, True, out)

    # ---- taking results
    def _wait(self, kind, key):
        if not any(t[0] == kind and t[1] == key for t in self.tasks):
            raise KeyError(f"no {kind} task {key!r} in this GPU session")
        with self._cond:
            while (kind, key) not in self._results:
                self._cond.wait(timeout=1.0)
            return self._results[(kind, key)]

    def copista(self, key) -> tuple[bytes, dict]:
        """(MusicXML bytes, timings) of a copista task, blocking until it is in; ``OMRError`` when the engine failed on it."""
        ok, payload = self._wait("copista", key)
        name = next(Path(a).name for k, kk, a, _s in self.tasks if k == "copista" and kk == key)
        if not ok:
            raise omr.OMRError(f"copista failed on {name}: {payload}")
        xml, tm = payload
        tm = dict(tm)
        if self.fallback:
            tm["gpu_fallback"] = self.fallback
        try:
            from . import musicxml as mx

            data = xml.encode("utf-8")
            mx.stats(mx.parse(data))
        except Exception as e:  # noqa: BLE001
            raise omr.OMRError(f"copista produced an unusable score for {name}: {e}") from e
        return data, tm

    def reader_view(self) -> "_ReaderView":
        return _ReaderView(self)


class _ReaderView:
    """Stands in for ``sms.SmsBackend`` in the reader job: ``read_images`` returns what the session read."""

    def __init__(self, session: GpuSession):
        self.session = session

    def read_images(self, images: list, timeout=None) -> list[dict]:
        ok, payload = self.session._wait("sms", "reader")
        if not ok:
            raise omr.OMRError(f"the reader failed in the GPU session: {payload}")
        want = [str(i) for i in next(a for k, key, a, _s in self.session.tasks if k == "sms")]
        if [str(i) for i in images] != want:
            raise omr.OMRError(f"the reader job asked for {images}, the GPU session read {want}")
        fb = self.session.fallback
        return [{**r, "timings": {**r["timings"], **({"gpu_fallback": fb} if fb else {})}} for r in payload]
