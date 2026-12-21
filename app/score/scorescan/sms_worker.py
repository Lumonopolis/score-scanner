"""Runs inside the sheet-music-scanner environment (torch, ``sheet_model``): one photo or page image in, the reader's tokens out.

    python sms_worker.py --image page.png --out lines.json [--model DIR] [--threads 2] [--device cpu]

Writes {"lines": [{"written": [...], "checked": [...], "pitches": [...], "sure": [...], "staff_y": float}], "timings": {...}} with the
lines top to bottom.  ``written`` = tokens as the reader wrote them (places on the staff), ``checked`` = after the measure check
(triplet marks mended where a bar does not add up), ``pitches`` = the model's own ``to_pitches`` of ``checked`` (kept so tests can
compare it with ``scorescan.sms.positions_to_pitches``).  No credentials, no network except the weights download (public repo) when
``--model`` is not given.  Timings: finder, reader and total seconds, the number of staves.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def read_image(scanner, image) -> dict:
    """One image through the loaded scanner (also called in-process by ``sms.SmsReader``): the lines top to bottom with their tokens and the
    place of each staff in the image (``box``: x0, x1, the five lines' y at the middle of the staff, the staff space, all in the pixels of
    ``image`` as read, i.e. its own size)."""
    import numpy as np

    t0 = time.monotonic()
    page = scanner.read(image, check=True, longest=None)
    t1 = time.monotonic()
    lines = []
    for ln in page.lines:
        staff = np.asarray(ln.staff)  # 5 lines by 17 points by (x, y)
        mid = staff.shape[1] // 2
        ys = [float(staff[k, mid, 1]) for k in range(5)]
        lines.append({"written": ln.written, "checked": ln.tokens, "pitches": ln.pitches, "sure": [round(s, 4) for s in ln.sure],
                      "staff_y": float(staff[2, :, 1].mean()),
                      "box": {"x0": float(staff[:, 0, 0].min()), "x1": float(staff[:, -1, 0].max()), "ys": ys,
                              "space": (ys[4] - ys[0]) / 4.0}})
    return {"lines": lines, "image": [page.width, page.height], "device": str(scanner.device), "failed": int(page.failed), "mended": int(page.mended),
            "timings": {"read": round(t1 - t0, 3), "staves": len(lines), "per_staff": round((t1 - t0) / max(len(lines), 1), 3)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, action="append", help="repeat to read several images with one model load; then the output is {'reads': [...]}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None, help="folder laid out as the Hugging Face repo; default: gregology/sheet-music-scanner at pins.READER_REVISION (tag v1.0)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    t0 = time.monotonic()
    import numpy as np
    import torch

    torch.set_num_threads(a.threads)
    from sheet_model.hub import REPO, load

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pins import READER_REVISION   # run as a script in the reader's environment: pins.py beside this file
    scanner = load(a.model or REPO, READER_REVISION, a.device)
    t1 = time.monotonic()
    reads = [read_image(scanner, im) for im in a.image]
    for r in reads:
        r["timings"].update(load=round(t1 - t0, 3), threads=a.threads)
    Path(a.out).write_text(json.dumps(reads[0] if len(reads) == 1 else {"reads": reads}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
