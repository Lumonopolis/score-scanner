"""Replay of the photo merge on stored readings: fixtures + the raw photo -> ``reader.merge_page(..., photo=True, source="image")`` with the pipeline's raw/prepared
choice (``pipeline._pick_candidates``, ``pipeline.choose_merge``) -> MusicXML -> strict note F1 by the Sheetly benchmark's own ``score.py`` (run as a subprocess).

    # fidelity first: the shipped merge (``tests/reader_dev.py``, the first hosted version's reader.py verbatim) on the fixtures must give the notes of ``.app.musicxml.gz`` (every photo that does not is reported)
    python tools/replay_photo_merge.py fidelity --fixtures tests/data/sheetly_photo --photos PAGES_DIR --bundle BUNDLE_DIR
    # the replayed merge scored against the ground truth
    python tools/replay_photo_merge.py score    --fixtures tests/data/sheetly_photo --photos PAGES_DIR --bundle BUNDLE_DIR [--out DIR] [--ids a,b]
    # a set without the Sheetly scorer (gregology/sheet-music-scanner-eval): write ``<id>.musicxml`` + ``<id>.run.json`` for ``cpdl.evaluate`` / ``phonephotos.report``
    python tools/replay_photo_merge.py write    --fixtures tests/data/gregology_photo --photos IMAGES_DIR --out PRED_DIR

``PAGES_DIR``: ``sheetly-benchmark-pages.zip`` unpacked (``NN-<slug>--photo.jpg``); ``BUNDLE_DIR``: ``sheetly-omr-benchmark.zip`` unpacked, its ``bundle/`` (``score.py``,
``photo31/ground-truth/<slug>.musicxml``).  Links: ``tests/data/sheetly_photo/README.md``.

What is replayed and what is not: the reader's readings, copista's reading and the raw photo are the app's own inputs.  The straightened page (the picture a ``prepared`` reading was
made on) is made again by the app's own photo step (``photo.prepare_pages``, deterministic; its size is checked against the stored reading; ``--cache`` keeps it).  The glyph classifier's clef readings (``glyphs``) and the
accompaniment slots are not in the fixtures: empty (they matter only to the per-staff merge of a photo the reader's page does not take).  A photo for which the photo step
produced no copista reading is skipped and said.  The assembly after the merge (lyrics, part names) does not change notes and is not replayed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import cv2  # noqa: E402

from scorescan import pipeline, sms  # noqa: E402
from scorescan import reader as reader_mod  # noqa: E402

SUITE = "photo31"


def ids_of(fix: Path) -> list[str]:
    return sorted(p.name[: -len(".reads.json.gz")] for p in fix.glob("*.reads.json.gz"))


def load_reads(fix: Path, id_: str) -> dict:
    d = json.loads(gzip.decompress((fix / f"{id_}.reads.json.gz").read_bytes()))
    return {(1, k): d[k] for k in ("raw", "prepared") if d.get(k) and d[k].get("lines") is not None}


def load_copista(fix: Path, id_: str) -> bytes | None:
    p = fix / f"{id_}.copista.musicxml.gz"
    return gzip.decompress(p.read_bytes()) if p.exists() else None


def app_choice(fix: Path, id_: str) -> str | None:
    p = fix / f"{id_}.app_run.json"
    if not p.exists():
        return None
    pages = (json.loads(p.read_text()).get("reader_report") or {}).get("pages") or []
    return pages[0].get("source") if pages else None


def find_photo(photos: Path, slug: str) -> Path:
    hits = sorted(photos.glob(f"*{slug}--photo.*")) or sorted(photos.glob(f"{slug}.*")) or sorted(photos.glob(f"**/{slug}.*"))
    hits = [h for h in hits if h.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not hits:
        raise FileNotFoundError(f"no photo for {slug!r} under {photos}")
    return hits[0]


class NotReproducible(Exception):
    """The straightened page of the stored ``prepared`` reading cannot be made again here (another size): that reading is left out of the replay and the photo is reported."""


class _Pictures(dict):
    """The pictures the readings are laid on: ``raw`` is the photo; ``prepared`` is made by the app's own photo step (``photo.prepare_pages``, deterministic) when a merge asks for it,
    and its size must be the size the stored reading says it read (``reads[...]["image"]``)."""

    def __init__(self, photo_path: Path, raw, reads: dict, cache: Path | None):
        super().__init__(raw=raw)
        self.photo_path, self.reads, self.cache = photo_path, reads, cache

    def __missing__(self, key):
        if key != "prepared":
            raise KeyError(key)
        from PIL import Image

        from scorescan import photo

        cached = self.cache / f"{self.photo_path.stem}.prepared.png" if self.cache else None
        if cached is None or not cached.exists():
            with tempfile.TemporaryDirectory() as td:
                page = Path(td) / "page.png"
                Image.open(self.photo_path).convert("RGB").save(page)
                try:
                    photo.prepare_pages(self.photo_path, [page], Path(td))
                except photo.PhotoRejected as e:
                    raise NotReproducible(f"the photo step refuses the picture here: {e.reason}") from e
                img = cv2.imread(str(page), cv2.IMREAD_GRAYSCALE)
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(cached), img)
        else:
            img = cv2.imread(str(cached), cv2.IMREAD_GRAYSCALE)
        want = self.reads[(1, "prepared")]["image"]
        if [img.shape[1], img.shape[0]] != list(want):
            raise NotReproducible(f"the photo step gives {img.shape[1]}x{img.shape[0]} here, the stored reading read {want[0]}x{want[1]}")
        self[key] = img
        return img


def replay(fix: Path, photos: Path, id_: str, slug: str, cache: Path | None = None) -> dict:
    """-> {"xml": bytes | None, "source": raw|prepared, "merge": Merge, "note": ...}; xml is copista's when the reader's page was not taken."""
    reads = load_reads(fix, id_)
    xml_c = load_copista(fix, id_)
    photo_path = find_photo(photos, slug)
    gray = cv2.imread(str(photo_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"cannot read the photo of {id_}")
    if xml_c is None:   # the photo step refused the picture: the app reads the raw picture with the reader alone (``pipeline._reader_alone``)
        read = reads.get((1, "raw"))
        if read is None or sms.read_quality(read)["bars_ok"] < 1:
            return {"xml": None, "note": "the photo step refused the picture and the reader found no bar that adds up: a retake request"}
        xml, info = pipeline.reader_mod.photo_page(read, gray)
        guard = info.get("guard")
        if xml is None:
            xml = pipeline.reader_mod.alone_xml(read, gray)[0]
        return {"xml": xml, "source": "raw", "guard": guard, "note": "refused photo: the reader alone" + (f", declined by the guard ({guard}), every bar tinted" if guard else "")}
    cands = pipeline._pick_candidates(reads, 1)
    dropped = None
    if any(k == "prepared" for k, _ in cands):
        try:
            _Pictures(photo_path, gray, reads, cache)["prepared"]
        except NotReproducible as e:
            dropped = f"prepared reading left out: {e}"
            cands = [(k, r) for k, r in cands if k != "prepared"]
    if not cands:
        return {"xml": xml_c, "note": "no reading of the reader"}
    pics = _Pictures(photo_path, gray, reads, cache)
    quality = {kd: sms.read_quality(r) for kd, r in cands}
    chosen = pipeline.choose_merge(xml_c, cands, pics, {}, frozenset(), True, "image", quality)
    kd, m = chosen
    note = "reader's page" if m.xml is not None else (f"copista's reading, tinted ({m.guard})" if m.guard else "copista's reading")
    return {"xml": m.xml if m.xml is not None else xml_c, "source": kd, "merge": m, "guard": m.guard, "note": note + (f" [{dropped}]" if dropped else ""), "dropped": dropped}


def parts_bars(xml: bytes) -> tuple[int, int]:
    from lxml import etree
    root = etree.fromstring(xml)
    parts = root.findall("part")
    return len(parts), (max(len(p.findall("measure")) for p in parts) if parts else 0)


def run_scorer(bundle: Path, slug: str, pred: bytes, tmp: Path) -> float:
    """The benchmark's ``score.py`` (a subprocess, its own code, unchanged) on page one of one piece: a one-piece bundle in ``tmp`` (the manifest's piece, the ground truth,
    the prediction as the engine's ``p1.musicxml``), so the ground truth is cut to the measures of page one exactly as ``score.py <bundle>`` does.  -> strict note F1."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    piece = next(p for p in manifest["suites"][SUITE]["pieces"] if p["slug"] == slug)
    root = tmp / f"bundle_{slug}"
    (root / SUITE / "ground-truth").mkdir(parents=True, exist_ok=True)
    (root / SUITE / "sheetly" / slug).mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({**manifest, "suites": {SUITE: {**manifest["suites"][SUITE], "pieces": [piece]}}}))
    (root / SUITE / "ground-truth" / f"{slug}.musicxml").write_bytes((bundle / SUITE / "ground-truth" / f"{slug}.musicxml").read_bytes())
    (root / SUITE / "sheetly" / slug / "p1.musicxml").write_bytes(pred)
    r = subprocess.run([sys.executable, str(bundle / "score.py"), str(root)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"score.py failed on {slug}: {r.stderr[-400:]}")
    m = re.search(rf"== {SUITE}.*?sheetly\s+strict F1\s+([0-9.]+)%", r.stdout, re.S)
    if not m:
        raise RuntimeError(f"no strict F1 in score.py's output for {slug}: {r.stdout[-300:]}")
    return float(m.group(1)) / 100


def notes_agree(bundle: Path, a: bytes, b: bytes, tmp: Path) -> float:
    """``score.py gt pred`` between two MusicXMLs (all measures): 1.0 when they hold the same pitched notes."""
    fa, fb = tmp / "a.musicxml", tmp / "b.musicxml"
    fa.write_bytes(a)
    fb.write_bytes(b)
    r = subprocess.run([sys.executable, str(bundle / "score.py"), str(fa), str(fb)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"score.py failed comparing two readings: {r.stderr[-400:]}")
    return json.loads(r.stdout)["strict_f1"]


def slug_of(id_: str) -> str:
    return id_.split("__", 1)[1] if "__" in id_ else id_


def use_shipped_reader() -> None:
    """The merge of the first hosted version's ``reader.py`` (``tests/reader_dev.py``, its verbatim copy) in place of ``scorescan.reader`` for this process: the baseline of a replay."""
    sys.path.insert(0, str(HERE.parent / "tests"))
    import types

    import reader_dev

    pipeline.reader_mod = types.SimpleNamespace(
        merge_page=lambda xml, read, gray, glyphs, skip, photo=False, source="image": reader_dev.merge_page(xml, read, gray, glyphs, skip, photo),   # dev predates ``source``
        photo_page=reader_dev.photo_page, alone_xml=reader_dev.alone_xml)


def cmd_score(a, fidelity: bool) -> int:
    if fidelity or a.shipped:
        use_shipped_reader()
    fix, photos, bundle = Path(a.fixtures), Path(a.photos), Path(a.bundle)
    cache = Path(a.cache) if a.cache else None
    ids = [i for i in ids_of(fix) if not a.ids or slug_of(i) in a.ids.split(",") or i in a.ids.split(",")]
    shipped = json.loads((fix / "strict_f1_page1.json").read_text()).get(SUITE, {}).get("hosted-2026-11-25", {})
    rows, bad = [], []
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for id_ in ids:
            slug = slug_of(id_)
            r = replay(fix, photos, id_, slug, cache)
            if r["xml"] is None:
                rows.append({"id": slug, "note": r["note"]})
                continue
            if out:
                (out / f"{slug}.musicxml").write_bytes(r["xml"])
            row = {"id": slug, "source": r.get("source"), "app_source": app_choice(fix, id_), "note": r["note"], "parts_bars": parts_bars(r["xml"])}
            row["f1"] = run_scorer(bundle, slug, r["xml"], tmp)
            row["shipped_f1"] = shipped.get(slug)
            if fidelity:
                app = gzip.decompress((fix / f"{id_}.app.musicxml.gz").read_bytes())
                row["vs_app"] = notes_agree(bundle, app, r["xml"], tmp)   # the replay scored against the shipped app's own notes (all measures)
                row["app_f1"] = run_scorer(bundle, slug, app, tmp)   # the shipped app's file through the same scorer
                row["same_notes"] = row["vs_app"] >= 0.9999 and abs(row["f1"] - row["app_f1"]) < 5e-4
                if not row["same_notes"]:
                    bad.append(slug)
            rows.append(row)
            print(json.dumps(row), flush=True)
    scored = [r for r in rows if "f1" in r]
    mean = sum(r["f1"] for r in scored) / max(len(scored), 1)
    sh = [r["shipped_f1"] for r in scored if r.get("shipped_f1") is not None]
    print(f"\n{'piece':<28}{'replay':>8}{'shipped':>9}{'delta':>7}  parts x bars  source  note")
    for r in rows:
        if "f1" not in r:
            print(f"{r['id']:<28}  skipped: {r['note']}")
            continue
        s = r.get("shipped_f1")
        print(f"{r['id']:<28}{100 * r['f1']:8.1f}{(100 * s if s is not None else float('nan')):9.1f}{(100 * (r['f1'] - s) if s is not None else float('nan')):7.1f}  "
              f"{r['parts_bars'][0]} x {r['parts_bars'][1]:<6} {r['source']}  {r['note']}")
    print(f"\nmean strict F1 over {len(scored)} photos: replay {100 * mean:.2f} %" + (f", shipped {100 * sum(sh) / len(sh):.2f} %" if sh else ""))
    if fidelity:
        print(f"fidelity: {len(scored) - len(bad)} of {len(scored)} photos give the shipped app's notes" + (f"; NOT: {', '.join(bad)}" if bad else ""))
        print("(the shipped app's F1 in strict_f1_page1.json is the reference for those that differ)")
    if a.json:
        Path(a.json).write_text(json.dumps({"rows": rows, "mean": mean}, indent=1))
    return 1 if fidelity and bad and a.strict else 0


def cmd_write(a) -> int:
    fix, photos, out = Path(a.fixtures), Path(a.photos), Path(a.out)
    cache = Path(a.cache) if a.cache else None
    out.mkdir(parents=True, exist_ok=True)
    n_guard = n_page = 0
    for id_ in ids_of(fix):
        if a.ids and id_ not in a.ids.split(","):
            continue
        r = replay(fix, photos, id_, id_, cache)
        if r["xml"] is None:
            (out / f"{id_}.run.json").write_text(json.dumps({"id": id_, "error": r["note"]}))
            continue
        (out / f"{id_}.musicxml").write_bytes(r["xml"])
        m = r.get("merge")
        (out / f"{id_}.run.json").write_text(json.dumps({"id": id_, "source": r.get("source"), "note": r["note"], "guard": r.get("guard"),
                                                         "reader_page": bool(m and m.xml is not None), "reader_report": m.as_dict() if m else None}))
        n_page += bool(m and m.xml is not None)
        n_guard += bool(r.get("guard"))
        print(id_, r["note"], flush=True)
    print(f"{n_page} reader pages, {n_guard} declined by the guard; written to {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fidelity", "score", "write"])
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--photos", required=True)
    ap.add_argument("--bundle", help="the unpacked sheetly-omr-benchmark.zip's bundle/ (score, fidelity)")
    ap.add_argument("--out")
    ap.add_argument("--ids", default="")
    ap.add_argument("--json")
    ap.add_argument("--cache", help="directory for the straightened pages (the photo step, a few seconds a photo): reused between runs")
    ap.add_argument("--shipped", action="store_true", help="score: replay the shipped merge (tests/reader_dev.py) instead of the current one; fidelity always does")
    ap.add_argument("--strict", action="store_true", help="fidelity: exit 1 when a photo differs")
    a = ap.parse_args(argv)
    saved = pipeline.reader_mod
    try:
        return _run(a, ap)
    finally:
        pipeline.reader_mod = saved   # the shipped merge is for this call only


def _run(a, ap) -> int:
    if a.cmd == "write":
        if a.shipped:
            use_shipped_reader()
        return cmd_write(a)
    if not a.bundle:
        ap.error("--bundle is required")
    return cmd_score(a, a.cmd == "fidelity")


if __name__ == "__main__":
    sys.exit(main())
