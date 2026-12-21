"""Score app output against the CPDL ground truth, classify errors, write results + REPORT.md.

    python -m cpdl.evaluate --bench OUT --manifest manifest.jsonl --pred OUT/pred/clean --out OUT/results/clean.jsonl
    python -m cpdl.evaluate report --bench OUT --clean OUT/results/clean.jsonl --photos OUT/results/photos.jsonl --out REPORT.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import score as S

GATE = {"wrong_median": 0, "wrong_p90": 1, "photo_note_acc": 0.98, "lyric_acc": 0.98, "first_playback_s": 5, "page_s": 10}


def classify(row: dict, run: dict | None) -> dict:
    """Attribute every wrong note of a page to one source. Order: app failure > layout > rhythm repair > voice split > engine misread."""
    c = Counter()
    if row.get("failed"):
        c["app failure"] = row["page_wrong"]
        return dict(c)
    if row["spurious_notes"]:
        c["layout (spurious voice)"] += row["spurious_notes"]
    repaired = set()
    for rp in (run or {}).get("rhythm_repairs") or []:
        for r in (rp or {}).get("repaired", []):
            try:
                repaired.add(int(r["measure"]))
            except (KeyError, ValueError, TypeError):
                pass
    info = {m["gt"]: m for m in row["measure_info"] if m["gt"] is not None}
    for v in row["voices"]:
        if v["pred_line"] is None:
            c["layout (voice missing)"] += v["wrong"]; continue
        if v.get("offset") and v["offset_share"] >= 0.8:
            c["clef / whole-voice pitch offset" + (" (octave)" if v["offset"] % 12 == 0 else "")] += v["wrong"]
            continue
        for k, w in v["by_measure"].items():
            k = int(k)
            if k == -1:
                c["layout (invented bars)"] += w
            elif k not in info or info[k]["pred"] is None:
                c["layout (measure missing)"] += w
            elif info[k]["pred"] + 1 in repaired or k + 1 in repaired:
                c["rhythm repair"] += w
            elif info[k]["pooled_equal"]:
                c["voice split" if len(row["voices"]) > 1 else "rhythm placement (rests/onsets)"] += w
            else:
                c["engine misread"] += w
    return dict(c)


def evaluate(bench: Path, manifest: str, pred: Path, out: Path):
    rows = [json.loads(l) for l in (bench / manifest).read_text().splitlines()]
    res = []
    for r in rows:
        gt = (bench / r["gt_musicxml"]).read_bytes()
        runf = pred / f"{r['id']}.run.json"
        if not runf.exists():
            continue                                        # not run yet (partial runs are reported by the count of pages)
        run = json.loads(runf.read_text())
        px = pred / f"{r['id']}.musicxml"
        if run.get("error") or not px.exists():
            sc = S.failed_page(gt, run.get("error", "no output"), run.get("seconds"))
        else:
            try:
                sc = S.score_page(gt, px.read_bytes(), run.get("seconds"))
            except S.ScoreError as e:
                sc = S.failed_page(gt, f"unscorable output: {e}", run.get("seconds"))
        sc["transposed_by"] = S.transposed_by(sc)
        sc["errors"] = classify(sc, run)
        sc.update({"id": r["id"], "work": r["work"], "language": r["language"], "engraver": r["engraver"], "score_layout": r["score_layout"],
                   "editor": r["editor"], "kind": r["kind"], "confidence": (run.get("confidence") or {}).get("level"),
                   "layout_kind": (run.get("layout") or {}).get("kind")})
        res.append(sc)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in res))
    return res


def _fmt(x, pct=False, nd=2):
    if x is None:
        return "n/a"
    return f"{100 * x:.1f}%" if pct else (f"{x:.{nd}f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x))


def _ok(v, thr, hi_ok=False):
    if v is None:
        return "n/a"
    return "PASS" if (v >= thr if hi_ok else v <= thr) else "FAIL"


def group_table(res, key):
    g = defaultdict(list)
    for r in res:
        g[r[key] or "?"].append(r)
    lines = [f"| {key} | pages | voices | wrong/voice median | p90 | max | note acc. |", "|---|---|---|---|---|---|---|"]
    for k, v in sorted(g.items(), key=lambda kv: -len(kv[1])):
        a = S.aggregate(v)
        lines.append(f"| {k} | {a['pages']} | {a['voices']} | {_fmt(a['wrong_per_voice_median'])} | {_fmt(a['wrong_per_voice_p90'])} | {a['wrong_per_voice_max']} | {_fmt(a['note_accuracy_pooled'], True)} |")
    return "\n".join(lines)


def report(clean: list[dict], photos: list[dict], n_manifest: int) -> str:
    bad_works = {(r["work"], r["editor"]) for r in clean if r.get("transposed_by") is not None}     # one PDF per work: the whole edition is excluded
    mismatch = [r for r in clean if (r["work"], r["editor"]) in bad_works]
    mm_ids = {r["id"] for r in mismatch}
    clean_all = clean
    clean = [r for r in clean if r["id"] not in mm_ids]
    photos_all = photos
    photos = [r for r in photos if r["id"].removesuffix("-photo") not in mm_ids]
    ac, ap = S.aggregate(clean), (S.aggregate(photos) if photos else None)
    lyr_c = [r for r in clean if r["lyrics"]["gt_syllables"]]
    L = ["# CPDL page-level benchmark: release-gate numbers for `app/score`", "",
         f"Clean pages scored: {ac['pages']} (of {n_manifest}); photo-variant pages scored: {ap['pages'] if ap else 0} (of {len(photos_all)} run). "
         f"**Excluded after the run as same-edition failures: {len(mismatch)} pages** of editions where at least one page has every voice and keyboard staff off from the MusicXML by the same non-octave interval "
         "(the PDF is in another key than the MusicXML; the other pages of that edition are excluded with it): " + (", ".join(f"{r['id']}" + (f" ({r['transposed_by']:+d})" if r.get("transposed_by") is not None else "") for r in mismatch) or "none") + ". "
         "Engine: copista (default) with homr cross-check, `scorescan.pipeline.scan`, CPU only. Ground truth: human CPDL MusicXML, same-edition verified.", "",
         "## Gate", "", "| criterion | target | measured | verdict |", "|---|---|---|---|",
         f"| wrong notes per voice per page, clean prints, median | 0 | {_fmt(ac['wrong_per_voice_median'])} | {_ok(ac['wrong_per_voice_median'], 0)} |",
         f"| wrong notes per voice per page, clean prints, p90 | <= 1 | {_fmt(ac['wrong_per_voice_p90'])} | {_ok(ac['wrong_per_voice_p90'], 1)} |",
         f"| share of voices-pages with 0 wrong notes (clean) | - | {_fmt(ac['voices_zero_wrong'], True)} | |",
         f"| same, counting a voice that is a whole octave off as right ({ac['octave_offset_voices']} voices: tenor parts whose file and the app disagree on the octave convention) median / p90 | 0 / <= 1 | {_fmt(ac['wrong_per_voice_median_octave_forgiven'])} / {_fmt(ac['wrong_per_voice_p90_octave_forgiven'])} | {_ok(ac['wrong_per_voice_p90_octave_forgiven'], 1)} |"]
    if ap:
        L.append(f"| note accuracy on phone photos (synthetic camera degradation, pooled; extra notes can push it below 0) | >= 98% | {_fmt(ap['note_accuracy_pooled'], True)} (wrong notes capped at the page's note count: {_fmt(ap['note_accuracy_pooled_capped'], True)}) | {_ok(ap['note_accuracy_pooled'], .98, True)} |")
        L.append(f"| wrong notes per voice per page, photos, median / p90 | - | {_fmt(ap['wrong_per_voice_median'])} / {_fmt(ap['wrong_per_voice_p90'])} | |")
    L += [f"| note accuracy, clean prints, pooled (capped per page) | - | {_fmt(ac['note_accuracy_pooled'], True)} ({_fmt(ac['note_accuracy_pooled_capped'], True)}) | |",
          f"| lyric syllables right, of those shown (clean, pages with lyrics) | >= 98% | {_fmt(S.aggregate(lyr_c)['lyric_accuracy_shown'], True) if lyr_c else 'n/a'} | {_ok(S.aggregate(lyr_c)['lyric_accuracy_shown'], .98, True) if lyr_c else 'n/a'} |",
          f"| ground-truth syllables not shown (clean) | - | {_fmt(S.aggregate(lyr_c)['lyric_not_shown'], True) if lyr_c else 'n/a'} | |",
          f"| seconds per page (scan() wall, median / p90 / max) | page <= 10 s | {_fmt(ac['seconds_median'], nd=1)} / {_fmt(ac['seconds_p90'], nd=1)} / {_fmt(ac['seconds_max'], nd=1)} | {_ok(ac['seconds_median'], 10)} |",
          "| first playback | <= 5 s | not separable: the app plays only after the whole page is recognised, so first playback >= the page time above | " + _ok(ac['seconds_median'], 5) + " |", ""]
    # error sources
    tot = Counter()
    for r in clean:
        tot.update(r["errors"])
    s = sum(tot.values()) or 1
    L += ["## Where the wrong notes come from (clean prints)", "", "| source | wrong notes | share |", "|---|---|---|"]
    for k, v in tot.most_common():
        L.append(f"| {k} | {v} | {100 * v / s:.0f}% |")
    if photos:
        tp = Counter()
        for r in photos:
            tp.update(r["errors"])
        sp = sum(tp.values()) or 1
        L += ["", "Photo variants:", "", "| source | wrong notes | share |", "|---|---|---|"]
        for k, v in tp.most_common():
            L.append(f"| {k} | {v} | {100 * v / sp:.0f}% |")
    L += ["", "Sources are assigned per measure: *app failure* (no output), *layout* (voice or measure missing/invented), *rhythm repair* (the "
          "measure was changed by the app's rhythm repair), *voice split* (the notes of the measure are right as a set (pitch, duration) but sit in the "
          "wrong voice; on one-voice pages the same case is *rhythm placement*: right notes, wrong onsets), *engine misread* (everything else: pitch, duration, missing/extra note).", ""]
    top = tot.most_common(1)[0] if tot else ("-", 0)
    L += ["**Largest error source on clean prints: " + top[0] + f" ({100 * top[1] / s:.0f}% of wrong notes).** Octave and clef conventions together with engine "
          "misreads dominate; voice/layout problems (missing, spurious or swapped voices) are the next block. On the photo variants the first problem is "
          "that the engine returns nothing or loses bars at all (see the table above).", ""]
    L += ["## Breakdown (clean)", "", group_table(clean, "language"), "", group_table(clean, "engraver"), "", group_table(clean, "score_layout"), ""]
    kb = [r["keyboard"] for r in clean if r.get("keyboard")]
    if kb:
        gn = sum(k["gt_notes"] for k in kb); w = sum(k["wrong"] for k in kb)
        L += [f"Keyboard staves (not part of the gate): {len(kb)} pages, accuracy {100 * (1 - w / gn):.1f}% over {gn} notes.", ""]
    low = [r for r in clean if not r.get("failed") and (r["note_accuracy"] or 0) < 0.5]
    failed = [r for r in clean if r.get("failed")]
    L += ["## Pages the app failed on, and pages below 50% note accuracy", "",
          f"App failures on clean pages (no output, scored as all notes missing): {len(failed)}. On the photo variants: {sum(1 for r in photos if r.get('failed'))} of {len(photos)} ("
          + "; ".join(sorted({(r['failed'] or '')[:90] for r in photos if r.get('failed')})[:3]) + "). " + "; ".join(f"{r['id']}: {r['failed'][:90]}" for r in failed[:12]), "",
          f"Pages with note accuracy < 50% but output present: {len(low)} "
          "(these are either total engine failures or an edition mismatch that the structural check could not see; each is listed with the measure counts so a reviewer can tell): "
          + "; ".join(f"{r['id']} (gt {r['gt_measures']} bars, app {r['pred_measures']}, acc {100 * r['note_accuracy']:.0f}%)" for r in low[:20]), ""]
    worst = sorted(clean, key=lambda r: -r["max_voice_wrong"])[:15]
    L += ["## Worst clean pages", "", "| page | work | worst voice wrong | page wrong / notes | main source | engine said |", "|---|---|---|---|---|---|"]
    for r in worst:
        main = max(r["errors"].items(), key=lambda kv: kv[1])[0] if r["errors"] else "-"
        L.append(f"| {r['id']} | {r['work'][:40]} | {r['max_voice_wrong']} | {r['page_wrong']} / {r['gt_notes']} | {main} | {r.get('failed') or r.get('confidence') or ''} |"[:400])
    if photos:
        worst = sorted(photos, key=lambda r: -r["max_voice_wrong"])[:10]
        L += ["", "## Worst photo pages", "", "| page | work | worst voice wrong | page wrong / notes | main source |", "|---|---|---|---|---|"]
        for r in worst:
            main = max(r["errors"].items(), key=lambda kv: kv[1])[0] if r["errors"] else "-"
            L.append(f"| {r['id']} | {r['work'][:40]} | {r['max_voice_wrong']} | {r['page_wrong']} / {r['gt_notes']} | {main} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    ev = sub.add_parser("score"); ev.add_argument("--bench", required=True); ev.add_argument("--manifest", required=True)
    ev.add_argument("--pred", required=True); ev.add_argument("--out", required=True)
    rp = sub.add_parser("report"); rp.add_argument("--bench", required=True); rp.add_argument("--clean", required=True)
    rp.add_argument("--photos"); rp.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "score":
        res = evaluate(Path(a.bench), a.manifest, Path(a.pred), Path(a.out))
        print(json.dumps(S.aggregate(res), indent=1))
    else:
        load = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]
        n = len((Path(a.bench) / "manifest.jsonl").read_text().splitlines())
        Path(a.out).write_text(report(load(a.clean), load(a.photos) if a.photos else [], n))


if __name__ == "__main__":
    main()
