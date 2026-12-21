"""Pluggable OMR backends behind one interface, plus page loading (image / PDF) and multi-page joining.

A backend turns one page image into MusicXML bytes or raises OMRError with context. Backends run the
wrappers from ``omr/baselines/wrappers`` as separate processes in their own interpreter, so engine
licences stay at arm's length: copista is Apache-2.0 (default, may be bundled); homr is AGPL-3.0 and is
only ever started as a subprocess the user installs themselves.

Environment (all optional if the defaults fit):
  SCORESCAN_WRAPPERS   directory with copista.py / homr.py / _common.py   (default: <repo>/omr/baselines/wrappers)
  COPISTA_PYTHON       interpreter of the copista environment             (default: current interpreter)
  COPISTERIA_DIR       copisteria checkout with models/ filled in         (required by the copista wrapper)
  HOMR_PYTHON          interpreter of the homr environment                (required for homr)
  SCORESCAN_OMR_TIMEOUT  seconds per page                                 (default 900)
"""
from __future__ import annotations

import atexit
import collections
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import musicxml as mx
from . import timing

_HERE = Path(__file__).resolve()
REPO = _HERE.parents[3] if len(_HERE.parents) > 3 else _HERE.parents[-1]  # flat Space bundles sit near the filesystem root
MAX_SIDE = 3600  # longest image side in pixels after loading; phone photos are 4000-4600 px and gain nothing above this


class OMRError(RuntimeError):
    pass


def wrappers_dir() -> Path:
    d = Path(os.environ.get("SCORESCAN_WRAPPERS", REPO / "omr" / "baselines" / "wrappers"))
    if not d.is_dir():
        raise OMRError(f"wrapper directory not found: {d} (set SCORESCAN_WRAPPERS)")
    return d


class Backend:
    name = "base"
    license = ""

    def available(self) -> tuple[bool, str]:
        raise NotImplementedError

    def recognize(self, image: Path) -> bytes:
        raise NotImplementedError

    def recognize_timed(self, image: Path, sp: float | None = None) -> tuple[bytes, dict]:
        """MusicXML and engine-internal timings.  ``sp`` = staff space in pixels when the caller knows it (lets an
        engine skip its own size probe); engines that do not use it ignore it."""
        return self.recognize(image), {}


class WrapperBackend(Backend):
    wrapper = ""
    python_env = ""

    def _python(self) -> str:
        return os.environ.get(self.python_env) or sys.executable

    def available(self) -> tuple[bool, str]:
        try:
            w = wrappers_dir() / self.wrapper
        except OMRError as e:
            return False, str(e)
        if not w.exists():
            return False, f"wrapper missing: {w}"
        py = self._python()
        if not Path(py).exists():
            return False, f"interpreter {py} not found"
        return self._extra_check()

    def _extra_check(self) -> tuple[bool, str]:
        return True, "ok"

    def recognize(self, image: Path) -> bytes:
        ok, why = self.available()
        if not ok:
            raise OMRError(f"backend {self.name} unavailable: {why}")
        timeout = float(os.environ.get("SCORESCAN_OMR_TIMEOUT", "900"))
        with tempfile.TemporaryDirectory(prefix="scorescan_omr_") as td:
            out = Path(td) / "out.musicxml"
            cmd = [self._python(), str(wrappers_dir() / self.wrapper), "--image", str(image), "--out", str(out)]
            try:
                # the wrappers make (and never remove) their own work directories: point them into ours, which is deleted
                (Path(td) / "wrapper_tmp").mkdir()
                env = {**os.environ, "TMPDIR": str(Path(td) / "wrapper_tmp")}
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
            except subprocess.TimeoutExpired as e:
                raise OMRError(f"{self.name} timed out after {timeout:.0f}s on {image.name}") from e
            if p.returncode != 0:
                tail = (p.stderr or p.stdout)[-1500:]
                raise OMRError(f"{self.name} exited with code {p.returncode} on {image.name}: {tail}")
            if not out.exists():
                raise OMRError(f"{self.name} exited 0 but wrote no MusicXML for {image.name}")
            data = mx.read_bytes(out)
        try:
            mx.stats(mx.parse(data))
        except mx.MusicXMLError as e:
            raise OMRError(f"{self.name} produced an unusable score for {image.name}: {e}") from e
        return data


def _copista_weights_check() -> tuple[bool, str]:
    d = os.environ.get("COPISTERIA_DIR")
    if not d or not (Path(d) / "models" / "evidence-2m.pt").exists():
        return False, "COPISTERIA_DIR must point to a copisteria checkout with models/ filled in (see RUN.md)"
    return True, "ok"


class CopistaCliBackend(WrapperBackend):
    """One ``python wrappers/copista.py`` process per page (the old path: slow, kept for comparison and as the
    reference the profile is measured against)."""
    name = "copista-cli"
    license = "Apache-2.0 (code and weights)"
    wrapper = "copista.py"
    python_env = "COPISTA_PYTHON"

    def _extra_check(self):
        return _copista_weights_check()


class EngineProcess:
    """A long-lived ``copista_worker.py`` (see there for the protocol).  One request at a time; a dead worker is
    started again by the next request, and the request that found it dead fails with the worker's stderr tail."""

    START_TIMEOUT = float(os.environ.get("SCORESCAN_ENGINE_START_TIMEOUT", "600"))

    def __init__(self, python: str, script: Path, device: str):
        self.python, self.script, self.device = python, script, device
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue = queue.Queue()
        self.err: collections.deque = collections.deque(maxlen=60)
        self.info: dict = {}

    @staticmethod
    def _pump_out(proc, q):  # each process has its own queue: a killed worker's last item must not reach the next one
        for line in proc.stdout:
            q.put((proc, line))
        q.put((proc, None))

    def _pump_err(self, proc):
        for line in proc.stderr:
            self.err.append(line.rstrip())

    def _start(self):
        self.q = queue.Queue()
        self.err.clear()
        # the worker's temp files (torch caches) go to this process's private temp directory, which the app removes at exit
        env = {**os.environ, "TMPDIR": tempfile.gettempdir()}
        proc = subprocess.Popen([self.python, str(self.script), "--device", self.device], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
        threading.Thread(target=self._pump_out, args=(proc, self.q), daemon=True).start()
        threading.Thread(target=self._pump_err, args=(proc,), daemon=True).start()
        self.proc = proc
        ev = self._next(self.START_TIMEOUT)
        if ev.get("event") != "ready":
            self.close()
            raise OMRError(f"copista worker did not start: {ev.get('error') or ev}")
        self.info = ev

    def _next(self, timeout: float) -> dict:
        try:
            proc, line = self.q.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise OMRError(f"copista worker gave no answer within {timeout:.0f}s; stderr: {self._tail()}") from None
        if line is None:
            raise OMRError(f"copista worker exited (code {proc.poll()}); stderr: {self._tail()}")
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            raise OMRError(f"copista worker wrote a non-protocol line: {line[:200]!r}") from None

    def _tail(self) -> str:
        return " | ".join(list(self.err)[-8:])[-1500:]

    def ensure(self):
        if self.proc is None or self.proc.poll() is not None:
            self._start()

    def close(self):
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            try:
                p.stdin.write('{"op": "quit"}\n')
                p.stdin.flush()
                p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                p.kill()

    def request(self, req: dict, timeout: float):
        """Generator of the worker's events for one request, ending after ``page`` (or raising on ``error``)."""
        with self.lock:
            self.ensure()
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            while True:
                ev = self._next(timeout)
                if ev.get("event") == "error":
                    raise OMRError(f"copista failed on {Path(req['image']).name}: {ev['error']}")
                yield ev
                if ev.get("event") == "page":
                    return


class CopistaServerBackend(Backend):
    """copista through a persistent worker process (or in this process when SCORESCAN_ENGINE_INPROCESS=1, the
    ZeroGPU Space).  Same engine, same weights, same MusicXML writer as the CLI; models load once, the detector runs
    once per page."""
    name = "copista"
    license = "Apache-2.0 (code and weights)"
    _procs: dict = {}
    _inproc = None
    #: wraps the in-process read (the ZeroGPU Space sets ``spaces.GPU(...)`` here); None = call it directly
    inprocess_decorator = None

    @staticmethod
    def inprocess() -> bool:
        return os.environ.get("SCORESCAN_ENGINE_INPROCESS") == "1"

    def _python(self) -> str:
        return os.environ.get("COPISTA_PYTHON") or sys.executable

    def available(self) -> tuple[bool, str]:
        ok, why = _copista_weights_check()
        if not ok:
            return ok, why
        if self.inprocess():
            import importlib.util

            return (True, "ok") if importlib.util.find_spec("copisteria") else (False, "copisteria is not installed in this environment")
        if not Path(self._python()).exists():
            return False, f"interpreter {self._python()} not found"
        return True, "ok"

    def _worker(self) -> EngineProcess:
        key = (self._python(), os.environ.get("SCORESCAN_DEVICE", "auto"))
        if key not in CopistaServerBackend._procs:
            script = Path(__file__).with_name("copista_worker.py")
            CopistaServerBackend._procs[key] = EngineProcess(key[0], script, key[1])
            atexit.register(CopistaServerBackend._procs[key].close)
        return CopistaServerBackend._procs[key]

    _decorated_fn = None

    @classmethod
    def _decorated(cls, read):
        """The decorated read, made once (the decorator registers the function with its scheduler).  ZeroGPU runs it in a
        worker process, so what happens inside comes back only through the return value: the seconds spent inside the
        GPU function are in ``timings['gpu_inner']`` (the caller subtracts them from the call to get the wait)."""
        if cls._decorated_fn is None:
            reader = cls._reader()

            def on_gpu(image, sp):
                t = time.perf_counter()
                xml, tm = reader.read_page(image, sp)
                return xml, {**tm, "gpu_inner": time.perf_counter() - t}

            cls._decorated_fn = cls.inprocess_decorator(on_gpu)
        return cls._decorated_fn

    def warm(self) -> dict:
        """Start the engine now (models loaded) so the first upload does not pay for it."""
        ok, why = self.available()
        if not ok:
            raise OMRError(f"backend copista unavailable: {why}")
        if self.inprocess():
            return {"device": self._reader().device, "load_seconds": round(self._reader().load_seconds, 2)}
        w = self._worker()
        with w.lock:
            w.ensure()
        return dict(w.info)

    @classmethod
    def _reader(cls):
        if cls._inproc is None:
            from . import copista_worker

            cls._inproc = copista_worker.CopistaReader(os.environ.get("SCORESCAN_DEVICE", "auto"))
        return cls._inproc

    _cpu_inproc = None

    @classmethod
    def _cpu_reader(cls):
        """A second reader on the CPU, made on first need: the way out when ZeroGPU refuses the call."""
        if cls._cpu_inproc is None:
            from . import copista_worker

            cls._cpu_inproc = copista_worker.CopistaReader("cpu")
        return cls._cpu_inproc

    @staticmethod
    def is_gpu_refusal(exc: BaseException) -> bool:
        """ZeroGPU said no (quota used up, no GPU free, queue left): a ``gradio.Error`` from the ``spaces`` package whose text
        names the GPU or its quota.  Anything else (an error inside the engine) is a real failure and is not hidden."""
        if os.environ.get("SCORESCAN_FORCE_GPU_REFUSAL") == "1":
            return True
        if type(exc).__name__ not in ("Error", "GradioError") or not type(exc).__module__.startswith("gradio"):
            return False
        text = f"{getattr(exc, 'title', '')} {exc}".lower()
        return any(w in text for w in ("quota", "zerogpu", "gpu", "unlogged"))

    def _read_inprocess(self, image: Path, sp: float | None) -> tuple[str, dict]:
        """One page through the in-process reader.  With a GPU decorator (ZeroGPU) the call is timed in two parts, the wait for
        the GPU (queue, allocation, moving the models) and the work on it; a refusal falls back to the CPU reader."""
        read = self._reader().read_page
        if self.inprocess_decorator is None:
            return read(image, sp)
        t0 = time.perf_counter()
        if os.environ.get("SCORESCAN_FORCE_GPU_REFUSAL") == "1":
            exc: BaseException | None = RuntimeError("forced refusal (SCORESCAN_FORCE_GPU_REFUSAL=1)")
        else:
            exc = None
            try:
                xml, tm = type(self)._decorated(read)(image, sp)
            except Exception as e:  # noqa: BLE001 - classified below
                if not self.is_gpu_refusal(e):
                    raise
                exc = e
        if exc is None:
            total = time.perf_counter() - t0
            work = min(total, tm.pop("gpu_inner", total))
            timing.add("gpu_wait", max(0.0, total - work))
            timing.add("gpu_work", work)
            return xml, {**tm, "gpu_wait": round(max(0.0, total - work), 3), "gpu_work": round(work, 3)}
        # refused: the same page on the CPU, said once to the user, never a failed scan
        print(f"ZeroGPU refused the call ({type(exc).__name__}: {str(exc)[:200]}); reading on the CPU", file=sys.stderr, flush=True)
        t1 = time.perf_counter()
        xml, tm = self._cpu_reader().read_page(image, sp)
        timing.add("gpu_refused_wait", t1 - t0)
        timing.add("cpu_fallback_work", time.perf_counter() - t1)
        return xml, {**tm, "gpu_fallback": f"{type(exc).__name__}: {str(exc)[:120]}"}

    def recognize_timed(self, image: Path, sp: float | None = None) -> tuple[bytes, dict]:
        ok, why = self.available()
        if not ok:
            raise OMRError(f"backend copista unavailable: {why}")
        if self.inprocess():
            try:
                xml, tm = self._read_inprocess(image, sp)
            except Exception as e:  # noqa: BLE001 - re-raised with context
                raise OMRError(f"copista failed on {Path(image).name}: {type(e).__name__}: {e}") from e
            data = xml.encode("utf-8")
        else:
            timeout = float(os.environ.get("SCORESCAN_OMR_TIMEOUT", "900"))
            with tempfile.TemporaryDirectory(prefix="scorescan_omr_") as td:
                req = {"id": "r", "image": str(image), "out_dir": td, "sp": sp}
                ev = list(self._worker().request(req, timeout))[-1]
                data, tm = Path(ev["xml"]).read_bytes(), ev.get("timings", {})
        try:
            mx.stats(mx.parse(data))
        except mx.MusicXMLError as e:
            raise OMRError(f"copista produced an unusable score for {Path(image).name}: {e}") from e
        return data, tm

    def recognize(self, image: Path) -> bytes:
        return self.recognize_timed(image)[0]


class HomrBackend(WrapperBackend):
    name = "homr"
    license = "AGPL-3.0 (run as a separate process; not bundled)"
    wrapper = "homr.py"
    python_env = "HOMR_PYTHON"

    def _extra_check(self):
        py = os.environ.get("HOMR_PYTHON")
        if not py:
            return False, "HOMR_PYTHON must point to the interpreter of a venv with homr installed"
        if not (Path(py).parent / "homr").exists():
            return False, f"homr executable not found next to {py}"
        return True, "ok"


BACKENDS: dict[str, type[Backend]] = {"copista": CopistaServerBackend, "homr": HomrBackend, "copista-cli": CopistaCliBackend}  # "sms" registers itself on first use (sms.py)
DEFAULT_BACKEND = "copista"


def get_backend(name: str) -> Backend:
    if name == "sms" and name not in BACKENDS:
        from . import sms  # noqa: F401  (registers itself: the sheet-music-scanner reader, see sms.py)
    if name not in BACKENDS:
        raise OMRError(f"unknown backend {name!r}; known: {sorted(BACKENDS)}")
    return BACKENDS[name]()


def register_backend(name: str, cls: type[Backend]) -> None:
    """Hook for our own model (or any other engine) once it exists."""
    BACKENDS[name] = cls


# ----------------------------------------------------------------------------- pages


def load_pages(path: Path | list[Path] | tuple[Path, ...], workdir: Path, dpi: int = 200, max_pages: int = 40,
               max_side: int = MAX_SIDE) -> list[Path]:
    """Return one PNG per page: PDFs are rasterised, images are normalised (EXIF rotation, greyscale) to PNG."""
    paths = [Path(p) for p in path] if isinstance(path, (list, tuple)) else [Path(path)]
    if not paths:
        raise OMRError("no input files provided")
    workdir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for p in paths:
        if p.suffix.lower() == ".pdf":
            import pymupdf

            try:
                with pymupdf.open(p) as doc:
                    if doc.page_count == 0:
                        raise OMRError(f"{p.name}: PDF has no pages")
                    if len(out) + doc.page_count > max_pages:
                        raise OMRError(f"{p.name}: {len(out) + doc.page_count} pages exceeds the limit of {max_pages}")
                    for page in doc:
                        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
                        f = workdir / f"page{len(out) + 1:03d}.png"
                        pix.save(f)
                        out.append(f)
            except OMRError:
                raise
            except Exception as e:
                raise OMRError(f"{p.name}: cannot open PDF: {e}") from e
            continue
        if len(out) + 1 > max_pages:
            raise OMRError(f"{p.name}: exceeds the limit of {max_pages} pages")
        from PIL import Image, ImageOps

        try:
            im = ImageOps.exif_transpose(Image.open(p))
        except Exception as e:
            raise OMRError(f"{p.name}: cannot open as image: {e}") from e
        f = workdir / f"page{len(out) + 1:03d}.png"
        im = im.convert("L")
        if max(im.size) > max_side:
            k = max_side / max(im.size)
            im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        im.save(f)
        out.append(f)
    return out


@dataclass
class PageResult:
    index: int
    image: Path
    engine: str
    xml: bytes | None = None
    error: str | None = None
    seconds: float = 0.0
    stats: dict | None = None
    engine_timings: dict | None = None
    reader_alone: bool = False  # the page is the sheet-music-scanner reader's own (``reader.merge_page`` rebuilt it): its clefs, octave sign included, are what it read


@dataclass
class RecognitionResult:
    pages: list[PageResult] = field(default_factory=list)

    @property
    def ok_pages(self) -> list[PageResult]:
        return [p for p in self.pages if p.xml is not None]


def recognize_pages(images: list[Path], backend: Backend) -> list[PageResult]:
    """Run the backend per page. A failing page is recorded with its error, never replaced."""
    import time

    res = []
    for i, img in enumerate(images, start=1):
        t = time.time()
        pr = PageResult(index=i, image=img, engine=backend.name)
        try:
            pr.xml = backend.recognize(img)
            pr.stats = mx.stats(mx.parse(pr.xml))
        except OMRError as e:
            pr.error = str(e)
        pr.seconds = time.time() - t
        res.append(pr)
    return res
