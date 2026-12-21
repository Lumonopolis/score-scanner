"""Make the MusicXML fixtures of tests/ui/test_engraving.py: the 4 sample pages and the first 10 clean pages, scanned with a
deliberately permissive lyric gate so that the fixtures carry plenty of lyric text, wrong text included (the worst case for
overlapping lyrics).  Output: tests/data/engrave/<id>.musicxml.gz.

    python tools/make_engrave_fixtures.py --clean-dir <work>/images [--clean-n 10]
"""
import argparse
import gzip
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from scorescan import lyrics  # noqa: E402
from scorescan.pipeline import scan  # noqa: E402


WORDS = [["Glo", "ri", "a"], ["in"], ["ex", "cel", "sis"], ["De", "o"], ["Hal", "le", "lu", "jah"], ["triumph", "ant", "ly"],
         ["Je", "ru", "sa", "lem"], ["wor", "ship"], ["sing", "ing"], ["O"], ["come", "all", "ye"], ["faith", "ful"], ["swee", "test"],
         ["Ma", "ry's"], ["a", "mong", "the", "mount", "ains"], ["through", "out"]]


def inject_lyrics(xml: bytes, verses: int = 2) -> bytes:
    """Where a page has (almost) no lyrics, put verses of syllables of very different widths under every voice's notes:
    the worst case for lyric overlap, on the page's real note spacing."""
    import itertools
    from lxml import etree
    root = etree.fromstring(xml)
    for part in root.findall("part"):
        notes = [n for n in part.iter("note") if n.find("rest") is None and n.find("chord") is None and n.find("grace") is None
                 and not any(t.get("type") == "stop" for t in n.findall("tie"))]
        have = sum(1 for n in notes if n.find("lyric") is not None)
        if not notes or have >= 0.25 * len(notes):
            continue
        for v in range(1, verses + 1):
            syl = itertools.cycle([(w, k, len(ws)) for ws in (WORDS[v:] + WORDS[:v]) for k, w in enumerate(ws)])
            for n in notes:
                w, k, m = next(syl)
                ly = etree.SubElement(n, "lyric", number=str(v))
                etree.SubElement(ly, "syllabic").text = "single" if m == 1 else "begin" if k == 0 else "end" if k == m - 1 else "middle"
                etree.SubElement(ly, "text").text = w
                # lyric must precede <notations>? MusicXML order: ... stem, staff, beam, notations, lyric: append is valid
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", type=Path)
    ap.add_argument("--clean-n", type=int, default=10)
    a = ap.parse_args()
    lyrics.GATE = lyrics.Gate(min_known=0.0, min_vowel_ok=0.0, min_hyphen=0.0, min_agree=1, budget_slack=0.3, min_syllables=1)
    imgs = sorted((HERE / "tests" / "data" / "satb").glob("*.jpg"))
    if a.clean_dir:
        imgs += sorted(a.clean_dir.glob("*.png"))[:a.clean_n]
    out = HERE / "tests" / "data" / "engrave"
    out.mkdir(parents=True, exist_ok=True)
    for im in imgs:
        with tempfile.TemporaryDirectory() as td:
            try:
                res = scan(im, Path(td), render_tracks=False)
            except Exception as e:  # noqa: BLE001
                print("FAILED", im.name, e)
                continue
        real = res.musicxml.count(b"<lyric")
        xml = inject_lyrics(res.musicxml)
        (out / f"{im.stem}.musicxml.gz").write_bytes(gzip.compress(xml, 9))
        print(im.stem, "real lyrics", real, "total", xml.count(b"<lyric"), "bytes", len(xml), flush=True)


if __name__ == "__main__":
    main()
