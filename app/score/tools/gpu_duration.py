"""GPU seconds to request per scan, from measured runs on the Space.

Reads JSON lines, one per scan, each holding the ``timings`` of the final player message (the Space adds them with ``SCORESCAN_TIMINGS=1``), and prints the p50/p95 of the seconds a scan
spends inside the one GPU session (``gpu_work`` = copista tasks, ``sms_gpu_work`` = reader) and of the wait for the GPU, then the values of
``SCORESCAN_GPU_SECONDS`` (first page: p95 of the work x 1.3 + 1.5 s margin, rounded up) and ``SCORESCAN_GPU_PAGE_SECONDS`` (each further page: the mean copista
seconds per task x 2 tasks x 1.5, at least 2).  Shorter requests are scheduled sooner; a request that is too short aborts the session (the
rest is then read on the CPU, said in the note), so the p95 margin is deliberate.  Only single-page images should be in the input for the first value.

    python tools/gpu_duration.py results/browser_times.jsonl [--margin 1.5] [--factor 1.3]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys


def pct(v: list[float], q: float) -> float:
    v = sorted(v)
    if not v:
        raise SystemExit("no row with timings.stages gpu_work in the input (is SCORESCAN_TIMINGS=1 set on the Space, and did the scans reach the GPU?)")
    k = (len(v) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", help="JSON lines with the timings of measured scans")
    ap.add_argument("--margin", type=float, default=1.5, help="seconds added to the scaled p95")
    ap.add_argument("--factor", type=float, default=1.3, help="p95 multiplier")
    a = ap.parse_args(argv)
    work, wait, per_task, refused, n = [], [], [], 0, 0
    for line in open(a.rows):
        r = json.loads(line)
        t = r.get("timings")
        if not t:
            continue
        n += 1
        st, calls = t["stages"], t.get("calls", {})
        if t.get("gpu", {}).get("refused"):
            refused += 1
            continue
        w = st.get("gpu_work", 0.0) + st.get("sms_gpu_work", 0.0)
        if w <= 0:
            continue
        work.append(w)
        wait.append(st.get("gpu_wait", 0.0))
        if st.get("gpu_work") and calls.get("gpu_work"):
            per_task.append(st["gpu_work"] / calls["gpu_work"])
    print(f"{n} scans with timings, {refused} refused (read on the CPU), {len(work)} on the GPU")
    print(f"GPU work per scan: p50 {pct(work, .5):.2f} s, p95 {pct(work, .95):.2f} s, max {max(work):.2f} s")
    print(f"GPU wait per scan: p50 {pct(wait, .5):.2f} s, p95 {pct(wait, .95):.2f} s")
    first = math.ceil(pct(work, .95) * a.factor + a.margin)
    page = max(2, math.ceil(statistics.mean(per_task) * 2 * 1.5)) if per_task else 4
    print(f"SCORESCAN_GPU_SECONDS={first}\nSCORESCAN_GPU_PAGE_SECONDS={page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
