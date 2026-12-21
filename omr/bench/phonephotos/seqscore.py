"""The sheet-music-scanner author's own metric, re-implemented on MusicXML so any engine's output is scored the way its model card scores it.

A page is the list of its notes and rests in reading order (part by part, bar by bar, left to right; a chord's notes from the top down; tied
notes stay separate; a rest alone in its bar is a whole-bar rest; grace notes are one kind of event).  A mistake is an edit (substitute, delete,
insert) between the true list and the read list (Levenshtein over ``(pitch, length)``).  The share is all mistakes over all true notes of the set.
This is *position-free*: it says how many notes were misread, not whether the page's layout is right (that is what ``cpdl.score`` measures:
bars, voices, onsets); both are reported.  Reference implementation: ``mistakes`` in
https://github.com/gregology/sheet-music-scanner-model (MIT), ``tags_of_musicxml`` for the ground-truth side (there via music21).

    python -m phonephotos.seqscore --bench B --manifest manifest.jsonl --pred P --out P/seq.jsonl
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from lxml import etree



def _name(p) -> str:
    alter = int(float(p.findtext("alter") or 0))
    acc = "#" * alter if alter > 0 else "-" * -alter
    return f"{p.findtext('step')}{acc}{p.findtext('octave')}"


def events(xml: bytes) -> list[tuple]:
    """(pitch name or "rest", length in quarters | "measure" | "grace") for every note and rest of every part in reading order."""
    root = etree.fromstring(xml)
    out: list[tuple] = []
    for part in root.findall("part"):
        div = 1
        for m in part.findall("measure"):
            if m.findtext("attributes/divisions"):
                div = int(m.findtext("attributes/divisions"))
            notes = []
            clock = 0
            last_on = 0
            for el in m:
                if el.tag == "note":
                    if el.find("chord") is not None:
                        on = last_on
                    else:
                        on = clock
                        last_on = on
                        if el.find("grace") is None:
                            clock += int(el.findtext("duration") or 0)
                    notes.append((on, 0, el))
                elif el.tag == "backup":
                    clock -= int(el.findtext("duration") or 0)
                elif el.tag == "forward":
                    clock += int(el.findtext("duration") or 0)
            # reading order: by onset, a chord's notes together (stable order keeps the first voice first)
            order = sorted(range(len(notes)), key=lambda i: (notes[i][0], i))
            sounding = [n for _, _, n in notes if n.find("grace") is None]
            only_rest = len(sounding) == 1 and sounding[0].find("rest") is not None
            groups: list[list] = []
            for i in order:
                n = notes[i][2]
                if n.find("chord") is not None and groups:
                    groups[-1].append(n)
                else:
                    groups.append([n])
            for g in groups:
                n0 = g[0]
                if n0.find("grace") is not None:
                    for n in g:
                        p = n.find("pitch")
                        if p is not None:
                            out.append((_name(p), "grace"))
                    continue
                if n0.find("rest") is not None:
                    out.append(("rest", "measure" if only_rest else Fraction(int(n0.findtext("duration") or 0), div).limit_denominator(96)))
                    continue
                length = Fraction(int(n0.findtext("duration") or 0), div).limit_denominator(96)
                names = sorted((_name(n.find("pitch")) for n in g if n.find("pitch") is not None),
                               key=lambda s: -(_midi(s)))
                for s in names:
                    out.append((s, length))
    return out


def _midi(name: str) -> int:
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[name[0]]
    i = 1
    alter = 0
    while i < len(name) and name[i] in "#-":
        alter += 1 if name[i] == "#" else -1
        i += 1
    return (int(name[i:]) + 1) * 12 + base + alter


def mistakes(truth: list[tuple], found: list[tuple]) -> int:
    from rapidfuzz.distance import Levenshtein

    return Levenshtein.distance(truth, found)


def score(bench: Path, manifest: str, pred: Path) -> list[dict]:
    rows = []
    for line in (bench / manifest).read_text().splitlines():
        r = json.loads(line)
        if not (pred / f"{r['id']}.run.json").exists():
            continue
        truth = events((bench / r["gt_musicxml"]).read_bytes())
        run = json.loads((pred / f"{r['id']}.run.json").read_text())
        px = pred / f"{r['id']}.musicxml"
        if run.get("error") or not px.exists():
            found, err = [], run.get("error", "no output")
        else:
            found, err = events(px.read_bytes()), None
        rows.append({"id": r["id"], "sheet": r["sheet"], "music": r["music"], "condition": r["condition"], "notes": len(truth),
                     "wrong": mistakes(truth, found), "failed": err, "seconds": run.get("seconds")})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, type=Path)
    ap.add_argument("--manifest", default="manifest.jsonl")
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    rows = score(a.bench, a.manifest, a.pred)
    if a.out:
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    n, w = sum(r["notes"] for r in rows), sum(r["wrong"] for r in rows)
    print(f"{len(rows)} photos, {n} notes, {w} wrong ({100 * w / max(n, 1):.2f}%)")


if __name__ == "__main__":
    main()
