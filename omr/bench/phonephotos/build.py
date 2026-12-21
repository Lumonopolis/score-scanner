"""Real phone-photo slice of the OMR benchmark: the ``photos`` set of ``gregology/sheet-music-scanner-eval``.

    python -m phonephotos.build --out DIR [--snapshot SNAPSHOT_DIR]

Credit: "Greg Clarke, Sheet Music Scanner test set" (https://huggingface.co/datasets/gregology/sheet-music-scanner-eval), CC BY 4.0.
114 iPhone 16 photos of 18 printed pages: ten real string parts (``i2``..``r2``; page one of OpenScore's string quartets, CC0, drawn by
MuseScore 4.7.6) and eight made-up sheets (``a1``..``h1``, engraved by Verovio), flat / shadow / angle / curve / curve-shadow / stand.
The true score of every sheet is MusicXML.  The photos' EXIF is stripped by the author except the orientation.

Writes the layout the other page benchmarks use (``cpdl.evaluate`` runs on it unchanged):
``images/<id>.jpg``, ``gt/<sheet>.musicxml``, ``manifest.jsonl`` (one line per photo, with ``condition``, ``sheet``, ``music``).
Images are fetched from Hugging Face (public); nothing is put into git.  ``--snapshot`` uses an existing download instead.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

DATASET = "gregology/sheet-music-scanner-eval"
CREDIT = "Greg Clarke, Sheet Music Scanner test set (CC BY 4.0); real music: OpenScore string quartets (CC0)"
CONDITIONS = ["flat", "shadow", "angle", "curve", "curve-shadow", "stand"]
NAME = re.compile(r"([a-r])(\d)-(flat|shadow|angle|curve-shadow|curve|stand)-(\d\d)$")


def fetch(dest: Path) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(DATASET, repo_type="dataset", local_dir=str(dest), allow_patterns=["photos/*", "photos/sheets/*", "README.md"]))


def gt_stats(xml: bytes) -> dict:
    from lxml import etree

    root = etree.fromstring(xml)
    parts = root.findall("part")
    measures = max((len(p.findall("measure")) for p in parts), default=0)
    staves = sum(int(p.findtext("measure/attributes/staves") or 1) for p in parts)
    return {"measures": [1, measures], "staves": staves}


def build(out: Path, snapshot: Path) -> list[dict]:
    meta = {}
    for line in (snapshot / "photos" / "metadata.jsonl").read_text().splitlines():
        r = json.loads(line)
        meta[r["file_name"]] = r
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(exist_ok=True)
    rows, stats = [], {}
    for jpg in sorted((snapshot / "photos").glob("*.jpg")):
        m = NAME.match(jpg.stem)
        if not m:
            raise ValueError(f"unexpected photo name {jpg.name}")
        sheet = m.group(1)
        r = meta.get(jpg.name)
        if r is None:
            raise ValueError(f"{jpg.name} is not in photos/metadata.jsonl")
        if r["condition"] != m.group(3):
            raise ValueError(f"{jpg.name}: file name says {m.group(3)}, metadata {r['condition']}")
        gt_src = snapshot / "photos" / r["truth"]
        gt = out / "gt" / f"{sheet}.musicxml"
        if not gt.exists():
            shutil.copyfile(gt_src, gt)
        if sheet not in stats:
            stats[sheet] = gt_stats(gt.read_bytes())
        shutil.copyfile(jpg, out / "images" / jpg.name)
        real = r["music"] == "real"
        rows.append({"id": jpg.stem, "image": f"images/{jpg.name}", "source_url": f"https://huggingface.co/datasets/{DATASET}/blob/main/photos/{jpg.name}",
                     "gt_musicxml": f"gt/{sheet}.musicxml", **stats[sheet], "kind": "photo", "level": "page",
                     "license": CREDIT, "sheet": r["sheet"], "music": "real" if real else "made-up", "what": r["what"], "condition": r["condition"],
                     "work": f"sheet {r['sheet']}: {r['what']}", "language": "", "engraver": "MuseScore 4.7.6" if real else "Verovio",
                     "score_layout": "single part", "editor": "OpenScore" if real else "Greg Clarke"})
    (out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--snapshot", type=Path, help="an existing download of the dataset (default: fetch the photos set)")
    a = ap.parse_args(argv)
    snap = a.snapshot or fetch(a.out / "_snapshot")
    rows = build(a.out, snap)
    n_real = sum(r["music"] == "real" for r in rows)
    print(f"{len(rows)} photos ({n_real} real music, {len(rows) - n_real} made-up) -> {a.out}/manifest.jsonl")


if __name__ == "__main__":
    main()
