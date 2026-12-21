import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
SMOKE = ROOT.parents[1] / "omr" / "baselines" / "smoke"


def omr_ready():
    from scorescan import omr
    return omr.get_backend("copista").available()


needs_copista = pytest.mark.skipif(not omr_ready()[0], reason=f"copista not available: {omr_ready()[1]} (see RUN.md)")


def pytest_configure(config):
    config.addinivalue_line("markers", "e2e: runs a real OMR engine on smoke pages (slow)")


def smoke_item(id_):
    import json
    for line in (SMOKE / "manifest.jsonl").read_text().splitlines():
        it = json.loads(line)
        if it["id"] == id_:
            return it
    raise KeyError(id_)


def tesseract_reads_drawn_text() -> tuple[bool, str]:
    """Canary for the tests that run Tesseract on text drawn with OpenCV's Hershey font: the Debian/Ubuntu 5.3 build with
    the *fast* language pack reads the 'g' of the drawn word "Sing" as 'a' on every variant; the 5.5 build the lyric numbers
    were measured with does not.  Those tests are skipped, with this reason, where the canary fails."""
    import pytesseract
    try:
        ver = str(pytesseract.get_tesseract_version())
    except pytesseract.TesseractNotFoundError:
        return False, "tesseract binary not installed"
    from scorescan import lyrics
    from synth import make_page
    img = make_page([("Sing", 140), ("-", 222), ("en", 240), ("wir", 440), ("heu", 530), ("-", 590), ("te", 610)],
                    [100, 400, 700, 1000], [[150, 230, 320], [450, 540, 620], [750, 840, 920]])
    pr = lyrics.PageReader(img, 1, "eng")
    cands = pr.candidates(0, 0)
    dec = cands[0].decide(None, None, lyrics.Gate(budget_slack=0.2, min_hyphen=0.0, min_agree=2)) if cands else None
    got = dec.hyp.syl[0][0] if dec and dec.hyp and dec.hyp.syl else ""
    return got == "Sing", f"Tesseract {ver} reads the drawn word 'Sing' as {got!r}; these tests need an OCR that reads it (see conftest)"


_ok, _why = tesseract_reads_drawn_text()
needs_drawn_text_ocr = pytest.mark.skipif(not _ok, reason=_why)
