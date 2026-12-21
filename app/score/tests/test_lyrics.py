import cv2
import pytest
from conftest import needs_drawn_text_ocr
from lxml import etree

from scorescan import layout, lyrics as L, musicxml as mx
from synth import make_page, make_xml

@pytest.fixture(autouse=True)
def _tesseract_reader(monkeypatch):
    """These tests are about the Tesseract path (layout, positions, checks); the trained reader has its own tests (test_lyricreader.py)."""
    monkeypatch.setenv(L.READER_ENV, "tesseract")
    L.reset_trained_reader()
    yield
    L.reset_trained_reader()


BARS = [100, 400, 700, 1000]
# quarter notes at x positions inside each of three 4-note... 3-note measures
NOTE_X = [[150, 230, 320], [450, 540, 620], [750, 840, 920]]


def lyric_texts(root, verse="1"):
    out = []
    for m in root.find("part").findall("measure"):
        row = []
        for s in L.measure_slots(m):
            ly = [l for l in s.el.findall("lyric") if l.get("number", "1") == verse]
            row.append(ly[0].findtext("text") if ly else None)
        out.append(row)
    return out


def test_assign_monotonic_known_answer():
    # three syllables, five notes: syllables sit under notes 0, 2 and 4
    assert L.assign_monotonic([10, 52, 98], [10, 30, 50, 70, 100]) == [0, 2, 4]
    # fewer syllables than notes: a melisma (one note without a syllable) between
    assert L.assign_monotonic([12, 91], [10, 40, 90]) == [0, 2]


def test_assign_monotonic_is_order_preserving_and_injective():
    idx = L.assign_monotonic([5, 6, 7], [5, 5.5, 6, 6.5, 7])
    assert idx == sorted(set(idx)) and len(idx) == 3


def test_assemble_syllabic_flags():
    sy = L.assemble([{"text": "Wan", "x": 10, "w": 20, "conf": 90, "hyphen_after": True},
                     {"text": "ders", "x": 40, "w": 20, "conf": 90, "hyphen_after": False},
                     {"text": "Nacht", "x": 80, "w": 30, "conf": 90, "hyphen_after": True},
                     {"text": "lied", "x": 110, "w": 20, "conf": 90, "hyphen_after": True},
                     {"text": "x", "x": 130, "w": 10, "conf": 90, "hyphen_after": False}], verse=1)
    assert [s.syllabic for s in sy] == ["begin", "end", "begin", "middle", "end"]


def test_pyphen_split_german():
    s = L.Syllable("Bächlein", 100, "single", 1, 90, 60, 140)
    parts = L.pyphen_split(s, 60, 140, "deu")
    assert [p.text for p in parts] == ["Bäch", "lein"]
    assert parts[0].x < parts[1].x and [p.syllabic for p in parts] == ["begin", "end"]


def test_attach_by_position_in_constructed_xml():
    """Syllables with known x positions land on the right notes; the melisma note stays empty."""
    xml = make_xml([["C", "D", "E"], ["F", "G", "A"], ["B", "C", "D"]])
    root = mx.parse(xml)
    part = root.findall("part")[0]
    sy = [L.Syllable("a", 150, "single"), L.Syllable("b", 230, "begin"), L.Syllable("c", 320, "end"),
          L.Syllable("d", 450, "single"), L.Syllable("e", 620, "single"),  # middle note of m2 is a melisma
          L.Syllable("f", 750, "single"), L.Syllable("g", 840, "single"), L.Syllable("h", 920, "single")]
    rep = L.LyricReport()
    L._attach_system(part, 0, [100, 400, 700, 1000], sy, 12.0, "deu", rep, True, True)
    assert lyric_texts(root) == [["a", "b", "c"], ["d", None, "e"], ["f", "g", "h"]]
    assert rep.syllables_attached == 8 and rep.overflow == 0
    first = part.findall("measure")[0].findall("note")[1].find("lyric")
    assert first.findtext("syllabic") == "begin" and first.get("number") == "1"


def test_overflow_is_reported_not_silent():
    xml = make_xml([["C", "D"]])
    root = mx.parse(xml)
    part = root.findall("part")[0]
    sy = [L.Syllable("a", 150), L.Syllable("b", 200), L.Syllable("c", 250)]
    rep = L.LyricReport()
    L._attach_system(part, 0, [100, 400], sy, 12.0, "deu", rep, True, True)
    assert rep.overflow == 1 and rep.measures_overflow == [1] and rep.syllables_attached == 2


def test_layout_finds_systems_and_barlines_on_constructed_page():
    img = make_page([], BARS, NOTE_X)
    page = layout.analyze(img)
    assert len(page.staves) == 3 and abs(page.staves[0].space - 12) < 1
    systems = layout.group_systems(page.staves, 3)
    bars = layout.barlines(page.binary, systems[0])
    assert len(bars) - 1 == 3
    for found, true in zip(bars, BARS):
        assert abs(found - true) < 6


def test_layout_rejects_wrong_staff_count():
    img = make_page([], BARS, NOTE_X)
    page = layout.analyze(img)
    with pytest.raises(layout.LayoutError, match="3 staves detected"):
        layout.group_systems(page.staves, 2)


@needs_drawn_text_ocr
def test_end_to_end_ocr_on_constructed_page():
    """Real Tesseract on a drawn page: text and positions come out right, hyphenated word is split."""
    rows = [("Sing", 140), ("-", 222), ("en", 240), ("wir", 440), ("heu", 530), ("-", 590), ("te", 610),
            ("al", 740), ("le", 830), ("sehr", 905)]
    img = make_page(rows, BARS, NOTE_X)
    xml = make_xml([["C", "D", "E"], ["F", "G", "A"], ["B", "C", "D"]])
    root = mx.parse(xml)
    # 8 syllables under 9 notes (the melisma has no slur in this constructed score): the calibrated gate hides the line,
    # a gate with slack and fewer required readings shows it
    hidden = L.attach_lyrics(mx.parse(make_xml([["C", "D", "E"], ["F", "G", "A"], ["B", "C", "D"]])), img, "eng")
    assert hidden.status == "ok" and hidden.lines_hidden == 1 and hidden.syllables_attached == 0
    assert hidden.hidden_reasons[0]["reason"]  # the reason is always reported
    rep = L.attach_lyrics(root, img, "eng", gate=L.Gate(budget_slack=0.2, min_hyphen=0.0, min_agree=2))
    assert rep.status == "ok", rep.reason
    got = lyric_texts(root)
    flat = [t for m in got for t in m if t]
    assert len(flat) >= 8, got
    assert got[0][0] == "Sing" and got[0][1] == "en"
    assert [l.findtext("syllabic") for l in root.find("part").findall(".//lyric")][:2] == ["begin", "end"]


def test_measure_count_mismatch_skips_loudly():
    img = make_page([("Sing", 140)], BARS, NOTE_X)
    root = mx.parse(make_xml([["C", "D", "E"], ["F", "G", "A"]]))  # score claims 2 measures, image shows 3
    rep = L.attach_lyrics(root, img, "eng")
    assert rep.status == "skipped" and "mismatch" in rep.reason
    assert not root.findall(".//lyric")
