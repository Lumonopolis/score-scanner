"""ZeroGPU Space entry point (Gradio SDK).  The score scanner's own app, with copista running in this process and
its network (detector + evidence model) inside ``@spaces.GPU``.  One code path for CPU and CUDA: the same
``copista_worker.CopistaReader`` is used; on a machine without ``spaces`` / CUDA it runs on the CPU unchanged.

The sheet-music-scanner reader (MIT, ``gregology/sheet-music-scanner`` v1.0, 7.8 M weights) is bundled: its weights come from the Hub at start (once per container) and
it runs in this process inside the same ``@spaces.GPU`` session as copista (one GPU acquisition per scan), on the same page images; it is the main reader of every single-voice staff
(``scorescan/reader.py``), copista keeps the rest.  A refused GPU session is read on the CPU, copista and reader alike; if the reader cannot start, the start-up
log says so and the app runs on copista alone with a line in the confidence note (``SCORESCAN_READER=off`` turns it off on purpose).

homr (AGPL-3.0) is not part of this Space: it needs its own venv and, as a separate process, cannot be given the
GPU by ZeroGPU; the cross-check engine is therefore absent here and the confidence note says so.

When ZeroGPU refuses a call (quota used up, no GPU free) ``omr.CopistaServerBackend`` reads the page on the CPU with a second
reader and the scan says so in one line (``SCORESCAN_FORCE_GPU_REFUSAL=1`` forces that path for tests).  ``SCORESCAN_TIMINGS=1``
adds ``timings`` (seconds per stage, GPU wait vs GPU work) to the final player message.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["SCORESCAN_ENGINE_INPROCESS"] = "1"
os.environ.setdefault("SCORESCAN_CONCURRENCY", "2")
os.environ.setdefault("SCORESCAN_QUEUE_SIZE", "32")
sys.path.insert(0, str(HERE))

# --- copista (Apache-2.0): code from GitHub, weights from the Hugging Face Hub, at the versions in scorescan/pins.py, once per container
from scorescan import pins  # noqa: E402

COPISTERIA = Path(os.environ.get("COPISTERIA_DIR", "/tmp/copisteria"))
print(pins.ensure_copista(COPISTERIA), f"| reader weights @{pins.READER_REVISION[:7]}", flush=True)
print("packages:", pins.installed(HERE / "requirements.txt"), flush=True)
os.environ["COPISTERIA_DIR"] = str(COPISTERIA)
sys.path.insert(0, str(COPISTERIA / "src"))

import app  # noqa: E402  (the unchanged scorescan app)
from scorescan import omr, selfcheck  # noqa: E402

selfcheck.log(HERE)   # missing Tesseract packs / lyric model / player files go to the log now, not into worse scans later

try:
    import spaces  # noqa: E402

    # ONE ``@spaces.GPU`` acquisition per scan: copista (first system, pages) and the reader run inside one decorated generator that yields each
    # result as it exists (``scorescan/gpu_session.py``).  The duration requested is the measured GPU time of a page plus margin
    # (``SCORESCAN_GPU_SECONDS`` first page, ``SCORESCAN_GPU_PAGE_SECONDS`` each further one; shorter requests are scheduled sooner).
    from scorescan import gpu_session  # noqa: E402

    gpu_session.install(spaces)
    ON_SPACES = True
except ImportError:  # local run on CPU: same code, no decorator
    ON_SPACES = False

# models are created at import time, as ZeroGPU wants (they are moved to the GPU for the duration of each session)
omr.CopistaServerBackend._reader()
if os.environ.get("SCORESCAN_READER", "auto") != "off":
    from scorescan import sms

    try:
        sms.SmsBackend.scanner()   # weights from the Hub (public repo), model created at import time as ZeroGPU wants
    except Exception as e:  # noqa: BLE001 - logged loudly; the pipeline then reports "the reader is not available" in every confidence note
        print(f"SELFCHECK PROBLEM: the sheet-music-scanner reader could not start: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        os.environ["SCORESCAN_READER"] = "off"
        os.environ["SCORESCAN_READER_FAILED"] = f"{type(e).__name__}: {e}"
os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # tesseract: one OpenMP thread per strip, strips run in parallel

demo = app.build()

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"), server_port=int(os.environ.get("PORT", "7860")),
                **app.launch_kwargs())
