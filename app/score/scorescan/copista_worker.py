"""copista (Apache-2.0) as a long-lived reader: models stay loaded between pages, the detector runs once per page.

Two ways to use the same code (one code path for CPU and CUDA):

* in a worker process (``python copista_worker.py``) inside the copista environment: JSON lines on stdin / stdout,
  see ``serve``; ``scorescan.engine.WorkerBackend`` starts it once and keeps it for the life of the app;
* in the app's own process (``CopistaReader``), where the app environment has ``copisteria`` installed. This is the
  ZeroGPU Space: the reader is created lazily and used inside the ``@spaces.GPU`` function.

Why not ``python -m copisteria.pipeline`` per page (what ``omr/baselines/wrappers/copista.py`` does): that pays
the interpreter and torch import and the model load on every page, reads the page at 2048 px first to learn the
staff space, then again at the right size, then a third time to cache the sub-threshold candidates the evidence model
needs.  Here the staff space comes from the caller (the app already finds the staves for the lyric reader) or from
copista's own ink-based finder, the detector runs once at the final size with the candidates, and the page is read
again only when the detector's own measure boxes show the first size estimate was wrong (the check upstream's
``staff_space`` makes, kept; it is reported in ``timings["size_retry"]``).

``device``: ``"auto"`` (CUDA when torch sees one, else CPU), ``"cpu"`` or ``"cuda"``; ``SCORESCAN_DEVICE`` overrides ``auto``.
On CUDA copista's detector already runs in bfloat16 autocast.  On CPU the detector runs in bfloat16 too when the CPU has native
bf16 (AMX / AVX512-BF16: 3x faster, same detections to within a pixel or two), fp32 otherwise;
``SCORESCAN_CPU_BF16=0|1`` overrides the automatic choice.
The detector and the reader always use the same device.  Failure is loud: nothing here returns a placeholder score.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path


def cpu_has_bf16() -> bool:
    """Native bfloat16 matrix units (AMX or AVX512-BF16) on this CPU: bf16 autocast is then faster than fp32; without them
    it is slower, so it is not used."""
    flags = os.environ.get("SCORESCAN_CPU_BF16", "auto").lower()
    if flags in ("0", "1"):
        return flags == "1"
    try:
        txt = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return "amx_bf16" in txt or "avx512_bf16" in txt


def resolve_device(device: str = "auto") -> str:
    import torch

    device = os.environ.get("SCORESCAN_DEVICE", "") if device == "auto" and os.environ.get("SCORESCAN_DEVICE") else device
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device {device!r} requested but torch.cuda.is_available() is False")
    return device


class CopistaReader:
    """Detector + evidence model on one device; ``read_page`` is the whole of the engine."""

    def __init__(self, device: str = "auto", detector: str | None = None):
        t = time.perf_counter()
        if detector:
            os.environ["COPISTERIA_DETECTOR"] = detector
        import torch

        from copisteria import read
        from copisteria.detect import Detector
        from copisteria.paths import EVIDENCE

        self.torch = torch
        self.device = resolve_device(device)
        self.model = read.load_model(EVIDENCE, self.device)
        self.detector = Detector(device=self.device)
        self.bf16 = self.device == "cpu" and cpu_has_bf16()
        if self.device == "cpu":
            self.detector.model.to(memory_format=torch.channels_last)
            if self.bf16:
                self._bf16_forward()
        self.load_seconds = time.perf_counter() - t

    def _bf16_forward(self) -> None:
        """bfloat16 for the detector network only (what copista does on CUDA): box decoding, the candidate pass and the
        feature sampling run on float32 copies of its outputs.  (Autocasting the whole of ``run_array`` also rounds box
        coordinates to 8 mantissa bits and changed what the page reader saw.)"""
        torch = self.torch
        model, fwd = self.detector.model, self.detector.model.forward

        def to_f32(x):
            if torch.is_tensor(x):
                return x.float() if x.is_floating_point() else x
            if isinstance(x, dict):
                return {k: to_f32(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return type(x)(to_f32(v) for v in x)
            return x

        def forward(*a, **k):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = fwd(*a, **k)
            return to_f32(out)

        model.forward = forward

    # -- detection at the right size
    def _detect(self, im, sp_hint: float | None, timings: dict):
        from copisteria.detect import imgsz_for, measure_space, staff_space

        long_side = max(im.size)
        need_feats = bool(getattr(self.model, "feat_dim", 0))
        # copista's own ink-based finder decides the size when it finds staves (exactly upstream's choice, so the page is read
        # as ``copisteria.pipeline`` reads it); the caller's staff space (``sp_hint``, from the app's layout step) is only a
        # first guess for the pages where that finder finds nothing: the detector's own measure boxes then correct it, as
        # upstream does after its 2048 px probe, but with one pass at about the right size instead of two.
        from copisteria.vision.page.staves import find_staves

        try:
            ink = float(find_staves(im).spacing)
        except Exception:  # noqa: BLE001 - the finder failing is the normal "no estimate"
            ink = 0.0
        probe = ink <= 0
        guess = float(sp_hint or 0.0)
        size = imgsz_for(staff_space(ink, 0.0), long_side) if not probe else (imgsz_for(guess, long_side) if guess > 0 else 2048)
        retries = 0
        while True:
            t = time.perf_counter()
            arr, s = self.detector.prepare(im, size)
            if need_feats:
                dets, cands, feats = self.detector.run_array(arr, s, cand_conf=0.01)
            else:
                dets, cands, feats = self.detector.run_array(arr, s), None, None
            timings["detect"] = timings.get("detect", 0.0) + time.perf_counter() - t
            boxes = measure_space(dets)
            want = imgsz_for(staff_space(ink, boxes), long_side)
            if want == size or retries >= 1 or (probe and size == 2048 and want == 2048):
                break
            retries += 1
            size = want
        timings["size_retry"] = retries
        timings["bf16"] = self.bf16
        timings["imgsz"] = size
        return dets, cands, feats

    def read_image(self, im, sp_hint: float | None = None) -> tuple[str, dict]:
        """MusicXML text and timings for one PIL image ("L")."""
        from copisteria import write
        from copisteria.revise import read_revised

        timings: dict = {}
        dets, cands, feats = self._detect(im, sp_hint, timings)
        t = time.perf_counter()
        rd = read_revised(dets, im.width, im.height, self.model, device=self.device, attention=False, image=im,
                          cands=cands, feats=feats)
        timings["read"] = time.perf_counter() - t
        t = time.perf_counter()
        xml = write.write(rd, texts=None, image=im)
        timings["write"] = time.perf_counter() - t
        timings["systems"] = len(rd.layout.systems)
        timings["symbols"] = len(rd.tok)
        return xml, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in timings.items()}

    def read_page(self, path: str | Path, sp_hint: float | None = None):
        from PIL import Image

        return self.read_image(Image.open(path).convert("L"), sp_hint)


# ----------------------------------------------------------------------------- worker process

def _send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def serve(device: str, detector: str | None) -> int:
    """Protocol (one JSON object per line).  Out: {"event": "ready", device, load_seconds}.  In:
    {"id", "image", "out_dir", "sp": float|null}.  Out for a request: {"event": "page", "id", "xml": path, "timings"}
    or {"event": "error", "id", "error"}.  XML goes to files because it can be large."""
    # stdout is the protocol channel: anything the libraries print goes to stderr
    real_out = sys.stdout
    sys.stdout = sys.stderr
    global _send

    def _send(obj: dict) -> None:  # noqa: F811
        real_out.write(json.dumps(obj) + "\n")
        real_out.flush()

    try:
        rdr = CopistaReader(device, detector)
    except Exception:  # noqa: BLE001
        _send({"event": "fatal", "error": traceback.format_exc()[-2000:]})
        return 2
    _send({"event": "ready", "device": rdr.device, "bf16": rdr.bf16, "load_seconds": round(rdr.load_seconds, 3)})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("op") == "quit":
            break
        rid = req.get("id")
        try:
            out = Path(req["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            xml, tm = rdr.read_page(req["image"], req.get("sp"))
            (out / f"{rid}.musicxml").write_text(xml, encoding="utf-8")
            _send({"event": "page", "id": rid, "xml": str(out / f"{rid}.musicxml"), "timings": tm})
        except Exception:  # noqa: BLE001 - reported with context, the worker stays up for the next page
            _send({"event": "error", "id": rid, "error": traceback.format_exc()[-2000:]})
    return 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--detector", default=os.environ.get("COPISTA_DETECTOR"))
    a = ap.parse_args()
    sys.exit(serve(a.device, a.detector))
