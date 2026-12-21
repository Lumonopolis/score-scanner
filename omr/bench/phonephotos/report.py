"""Tables for the phone-photo slice: per photo condition, the app's photo path (copista) next to the sheet-music-scanner reader.

    python -m phonephotos.report --bench B --systems "copista (app)=pred/copista" "copista, staves joined=pred/copista_joined" "sms=pred/sms_checked" --md RESULTS.md

Each system directory holds ``<id>.musicxml`` + ``<id>.run.json`` (an app or engine run on the benchmark's manifest).  Two metrics:

* ``share wrong`` (``seqscore``): the sheet-music-scanner author's metric: edits between the true list of notes and rests and the read list, in reading order, over
  all true notes.  Position-free: it counts misread notes, not misplaced bars.  Directly comparable with the model card (1.10 % written / 0.21 % after its measure check, 81 real photos).
* ``wrong notes per staff`` (``cpdl.score``, the app's scorer): per ground-truth voice (here: the single line of the sheet) substitutions + missing + extra after bar and note
  alignment; median and 90th percentile over photos, and the pooled note accuracy.  This one also charges a page whose bars were joined or split wrongly.
A photo the app refused ("please retake") or failed on counts as all notes missing, in both.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from cpdl import evaluate as E
from cpdl import score as S

from . import seqscore

CONDS = ["flat", "shadow", "angle", "curve", "curve-shadow", "stand"]


def pct(x):
    return "n/a" if x is None else f"{100 * x:.2f}%"


def load(bench: Path, pred: Path, manifest: str):
    seq = {r["id"]: r for r in seqscore.score(bench, manifest, pred)}
    res = {r["id"]: r for r in E.evaluate(bench, manifest, pred, pred / "results.jsonl")}
    return seq, res


def group(rows: list[dict], keyf):
    g = defaultdict(list)
    for r in rows:
        g[keyf(r)].append(r)
    return g


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, type=Path)
    ap.add_argument("--manifest", default="manifest.jsonl")
    ap.add_argument("--systems", nargs="+", required=True, help='"label=dir" pairs')
    ap.add_argument("--md", type=Path)
    a = ap.parse_args(argv)
    man = {json.loads(l)["id"]: json.loads(l) for l in (a.bench / a.manifest).read_text().splitlines()}
    systems = []
    for s in a.systems:
        label, _, d = s.partition("=")
        p = Path(d) if Path(d).is_absolute() else a.bench / d
        systems.append((label, *load(a.bench, p, a.manifest)))
    out = ["# Phone-photo slice: `gregology/sheet-music-scanner-eval`, `photos` set", "",
           "Photos and true scores: Greg Clarke, Sheet Music Scanner test set, CC BY 4.0 (real music: OpenScore string quartets, CC0). 114 iPhone 16 photos of 18 printed pages.", ""]
    for music, ids in (("real music (10 string parts, 81 photos; the card's headline set)", [i for i, m in man.items() if m["music"] == "real"]),
                       ("made-up sheets (8 Verovio sheets, 33 photos)", [i for i, m in man.items() if m["music"] != "real"]),
                       ("all 114 photos", list(man))):
        out += [f"## {music}", "", "### Share of notes wrong (reading order, position-free; the card's metric)", "",
                "| condition | photos | notes | " + " | ".join(l for l, *_ in systems) + " |", "|---|---|---|" + "---|" * len(systems)]
        for cond in CONDS + ["all"]:
            sel = [i for i in ids if cond == "all" or man[i]["condition"] == cond]
            if not sel:
                continue
            notes = sum(systems[0][1][i]["notes"] for i in sel if i in systems[0][1])
            cells = []
            for _, seq, _res in systems:
                w = sum(seq[i]["wrong"] for i in sel if i in seq)
                n = sum(seq[i]["notes"] for i in sel if i in seq)
                f = sum(1 for i in sel if i in seq and seq[i]["failed"])
                cells.append(f"{pct(w / n) if n else 'n/a'}" + (f" ({f} failed)" if f else ""))
            out.append(f"| {cond} | {len(sel)} | {notes} | " + " | ".join(cells) + " |")
        out += ["", "### Wrong notes per staff (the app's scorer `cpdl.score`: bars and notes aligned; one staff = the sheet's line; failed photo = all missing)", "",
                "| condition | photos | " + " | ".join(f"{l}: median / p90 / pooled acc." for l, *_ in systems) + " |", "|---|---|" + "---|" * len(systems)]
        for cond in CONDS + ["all"]:
            sel = [i for i in ids if cond == "all" or man[i]["condition"] == cond]
            if not sel:
                continue
            cells = []
            for _, _seq, res in systems:
                rows = [res[i] for i in sel if i in res]
                ag = S.aggregate(rows) if rows else None
                cells.append("n/a" if not ag else f"{E._fmt(ag['wrong_per_voice_median'])} / {E._fmt(ag['wrong_per_voice_p90'])} / {E._fmt(ag['note_accuracy_pooled'], True)}")
            out.append(f"| {cond} | {len(sel)} | " + " | ".join(cells) + " |")
        out.append("")
    # time
    out += ["## Seconds per photo (2 CPU threads unless the system says otherwise; this machine, shared)", "", "| system | median | p90 | max |", "|---|---|---|---|"]
    for label, seq, _res in systems:
        t = sorted(r["seconds"] for r in seq.values() if r.get("seconds"))
        if t:
            out.append(f"| {label} | {t[len(t) // 2]:.1f} | {t[int(0.9 * (len(t) - 1))]:.1f} | {t[-1]:.1f} |")
    text = "\n".join(out) + "\n"
    print(text)
    if a.md:
        a.md.write_text(text)


if __name__ == "__main__":
    main()
