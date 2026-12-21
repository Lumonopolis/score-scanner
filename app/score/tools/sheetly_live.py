"""The Sheetly benchmark's pages through a running Score Scanner (its scan API), scored with the benchmark's own ``score.py``.

    python tools/sheetly_live.py APP PAGES_DIR BUNDLE_DIR OUT_DIR [--kind photo|clean]

``APP``: a URL (``http://127.0.0.1:7860``) or a Space id (``owner/name``; ``HF_TOKEN`` for a private Space).  ``PAGES_DIR``:
``sheetly-benchmark-pages.zip`` unpacked (``NN-<slug>--photo.jpg``, ``NN-<slug>--clean.png``); ``BUNDLE_DIR``: the ``bundle/`` of
``sheetly-omr-benchmark.zip``.  Writes ``<slug>.musicxml`` per page and ``summary.json`` (strict note F1 of page one per piece, the
mean and the median); a page the app fails on scores 0."""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_photo_merge as rp  # noqa: E402


def scan(client, path: Path) -> dict | None:
    from gradio_client import handle_file

    job = client.submit([handle_file(str(path))], "copista", "none", True, "German + English + French", "Detect automatically", "", api_name="/scan")
    final = None
    for out in list(job) + list(job.outputs()):
        m = json.loads(out[0]) if out and out[0] else {}
        if m.get("kind") == "final":
            final = m
    return final


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("app"); ap.add_argument("pages"); ap.add_argument("bundle"); ap.add_argument("out")
    ap.add_argument("--kind", choices=["photo", "clean"], default="photo")
    a = ap.parse_args(argv)
    from gradio_client import Client

    rp.SUITE = f"{a.kind}31"
    out, bundle = Path(a.out), Path(a.bundle)
    out.mkdir(parents=True, exist_ok=True)
    client = Client(a.app, token=os.environ.get("HF_TOKEN"), verbose=False)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for p in sorted(Path(a.pages).glob(f"*--{a.kind}.*")):
            slug = re.sub(r"^\d+-", "", p.name.split("--")[0])
            t, final, err = time.time(), None, None
            for _ in range(3):
                try:
                    final = scan(client, p)
                    break
                except Exception as e:   # a dropped connection or a busy queue: try again
                    err = f"{type(e).__name__}: {str(e)[:120]}"
                    time.sleep(5)
            row = {"id": slug, "seconds": round(time.time() - t, 1)}
            if final and final.get("xml"):
                xml = final["xml"].encode("utf-8")
                (out / f"{slug}.musicxml").write_bytes(xml)
                row["f1"] = rp.run_scorer(bundle, slug, xml, Path(td))
            else:
                row.update(f1=0.0, error=err or str((final or {}).get("note", "no result"))[:160])
            rows.append(row)
            print(json.dumps(row), flush=True)
    f1 = [r["f1"] for r in rows]
    summary = {"kind": a.kind, "pages": len(f1), "mean": round(100 * sum(f1) / len(f1), 2), "median": round(100 * statistics.median(f1), 1),
               "failed": [r["id"] for r in rows if "error" in r]}
    (out / "summary.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
