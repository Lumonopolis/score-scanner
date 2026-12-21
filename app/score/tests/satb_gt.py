"""Ground truth and metrics for the SATB closed-score test pages (tests/data/satb).

Pitch ground truth: the Bach chorale in the music21 corpus (an independent transcription, parts S A T B), shifted by
the page's printed transposition. Lyric ground truth: verse 1 typed in by hand from the image (the syllables between
the staves). Run ``python tests/satb_gt.py`` for the table of every voice (needs COPISTERIA_DIR, see RUN.md).
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import unicodedata
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "satb"
sys.path.insert(0, str(ROOT))

from scorescan import choir  # noqa: E402


def items() -> list[dict]:
    return [json.loads(l) for l in (DATA / "manifest.jsonl").read_text().splitlines() if l.strip()]


def item(id_: str) -> dict:
    return next(i for i in items() if i["id"] == id_)


def gt_voices(it: dict) -> list[Counter]:
    """Pitch bags (MIDI) of S, A, T, B from the music21 corpus, shifted to the printed key."""
    from music21 import corpus

    warnings.filterwarnings("ignore")
    g = it["gt_pitches"]
    s = corpus.parse(g["corpus_path"])
    out = []
    for p in list(s.parts)[:4]:
        out.append(Counter(n.pitch.midi + g["transpose_semitones"] for n in p.recurse().notes if n.isNote))
    return out


def part_pitches(part) -> Counter:
    c = Counter()
    for n in part.findall(".//note"):
        m = choir._midi(n)
        if m is not None:
            c[m] += 1
    return c


def bag_f1(a: Counter, b: Counter) -> float:
    tp = sum((a & b).values())
    if not tp:
        return 0.0
    p, r = tp / sum(a.values()), tp / sum(b.values())
    return 2 * p * r / (p + r)


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return re.sub(r"[^a-z]", "", "".join(c for c in t if not unicodedata.combining(c)))


def lyric_syllables(part) -> list[str]:
    out = []
    for n in part.findall(".//note"):
        ly = n.find("lyric")
        if ly is not None and ly.get("number", "1") == "1":
            out.append(norm(ly.findtext("text") or ""))
    return [x for x in out if x]


def lyric_scores(part, gt: list[str]) -> dict:
    got = lyric_syllables(part)
    g = [norm(x) for x in gt]
    sim = difflib.SequenceMatcher(None, "".join(g), "".join(got)).ratio()
    # syllable-level: share of ground-truth syllables found in order (longest common subsequence of syllables)
    sm = difflib.SequenceMatcher(None, g, got, autojunk=False)
    hit = sum(b.size for b in sm.get_matching_blocks())
    return {"gt": len(g), "got": len(got), "text_sim": round(sim, 3), "syllables_in_order": round(hit / len(g), 3)}


def gt_parts_xml(it: dict):
    """The corpus chorale as MusicXML parts (stdlib ElementTree), for note-level metrics."""
    import tempfile
    from lxml import etree
    from music21 import corpus

    warnings.filterwarnings("ignore")
    s = corpus.parse(it["gt_pitches"]["corpus_path"])
    tmp = tempfile.mktemp(suffix=".musicxml")
    s.write("musicxml", tmp)
    return etree.parse(tmp).getroot().findall("part")[:4]


def evaluate(root, it: dict) -> dict:
    """Per voice: pitch-bag F1 and note counts against ground truth; lyric scores when the page has lyric ground truth.

    Also onset-and-duration note F1 (pitch + onset + duration per measure, ``rhythm_eval``, which reuses the benchmark's
    note-F1 code), rhythm-only F1 (onset + duration) and measure errors by type.
    """
    from scorescan import rhythm_eval as RE

    parts = root.findall("part")
    voices = [p for p in parts]
    gts = gt_voices(it)
    gxml = gt_parts_xml(it)
    rows = []
    for name, p, gt, gx in zip(["Soprano", "Alto", "Tenor", "Bass"], voices, gts, gxml):
        got = part_pitches(p)
        row = {"voice": name, "f1": round(bag_f1(got, gt), 3), "notes": sum(got.values()), "gt_notes": sum(gt.values())}
        r = RE.evaluate_voice(RE.to_et(gx), RE.to_et(p), transpose=it["gt_pitches"]["transpose_semitones"])
        row.update({"note_f1": r["note_f1"], "rhythm_f1": r["rhythm_f1"], "measures_exact": r["measures_exact"],
                    "gt_measures": r["gt_measures"], "errors_notes": r["errors_notes"],
                    "errors_measures": r["errors_measures"]})
        if it.get("gt_lyrics_verse1"):
            row.update(lyric_scores(p, it["gt_lyrics_verse1"]))
        rows.append(row)
    return {"id": it["id"], "voices": rows}


if __name__ == "__main__":
    import time

    from scorescan import musicxml as mx
    from scorescan.pipeline import scan

    only = sys.argv[1:]
    for it in items():
        if only and it["id"] not in only:
            continue
        t = time.time()
        r = scan(DATA / it["image"], ROOT / "results" / "satb" / it["id"], make_audio=False)
        res = evaluate(mx.parse(r.musicxml), it)
        res["seconds"] = round(time.time() - t, 1)
        res["lyrics_status"] = r.report["lyrics"][0]["report"]["status"]
        print(json.dumps(res))
