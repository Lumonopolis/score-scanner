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


def _hymnal_missed_staff_page(omit_sys0_barlines: bool = False):
    """Build a 3-system 2-staff/system page where system 0 is missing its top staff (5 staves total: [1, 2, 2])."""
    import numpy as np
    h, w, sp = 1100, 1100, 12
    img = np.full((h, w), 255, np.uint8)
    sys_bars = [[100, 500, 950], [100, 400, 700, 950], [100, 400, 700, 950]]
    # System 0: 1 surviving staff (y=80); System 1: 2 joined staves (y=260, 420); System 2: 2 joined staves (y=640, 800)
    groups_y = [[80], [260, 420], [640, 800]]
    for si, (ys, bs) in enumerate(zip(groups_y, sys_bars)):
        for y0 in ys:
            for k in range(5):
                cv2.line(img, (bs[0], y0 + k * sp), (bs[-1], y0 + k * sp), 0, 1)
        top_y, bot_y = ys[0], ys[-1] + 4 * sp
        # Left system line connecting staves of a multi-staff system
        cv2.line(img, (bs[0], top_y), (bs[0], bot_y), 0, 2)
        cv2.line(img, (bs[-1], top_y), (bs[-1], bot_y), 0, 2)
        if not (omit_sys0_barlines and si == 0):
            for bx in bs[1:-1]:
                for y0 in ys:
                    cv2.line(img, (bx, y0), (bx, y0 + 4 * sp), 0, 2)
    return img, sys_bars


def _satb_8bar_xml():
    """4 voice parts (S, A, T, B) sharing a 2-staff closed score over 8 bars (2 + 3 + 3), 2 notes per bar."""
    root = etree.Element("score-partwise", version="3.1")
    pl = etree.SubElement(root, "part-list")
    for idx, name in enumerate(("Soprano", "Alto", "Tenor", "Bass"), start=1):
        sp = etree.SubElement(pl, "score-part", id=f"P{idx}")
        etree.SubElement(sp, "part-name").text = name
        part = etree.SubElement(root, "part", id=f"P{idx}")
        for mi in range(1, 9):
            m = etree.SubElement(part, "measure", number=str(mi))
            if mi == 1:
                a = etree.SubElement(m, "attributes")
                etree.SubElement(a, "divisions").text = "1"
            for step in ("C", "D"):
                n = etree.SubElement(m, "note")
                p = etree.SubElement(n, "pitch")
                etree.SubElement(p, "step").text = step
                etree.SubElement(p, "octave").text = "4"
                etree.SubElement(n, "duration").text = "1"
                etree.SubElement(n, "voice").text = "1"
    return root


def _stub_candidates(monkeypatch, bars_by_sys):
    """Stub read_candidates so synthetic missed-staff tests verify alignment deterministically without OCR font variance."""
    words_by_sys = {
        1: [("Come", 180), ("and", 310), ("sing", 480), ("now", 600), ("to", 760), ("day", 880)],
        2: [("Lift", 180), ("your", 310), ("voice", 480), ("in", 600), ("a", 760), ("song", 880)],
    }

    def fake_read(gray, staff, y_limit, langs=L.DEFAULT_LANGS):
        si = 1 if staff.top < 500 else 2
        if staff.top < 150 or staff.top in (420, 800):
            return []
        ws = words_by_sys[si]
        syl = [(t, False) for t, _ in ws]
        pos = [(float(x), 30.0) for _, x in ws]
        h1 = L.Hyp(syl, "strip", "eng", 95.0, pos)
        h2 = L.Hyp(syl, "eng", "eng", 95.0, pos)
        crop = gray[staff.bottom + 12:min(y_limit, staff.bottom + 60), staff.x0:staff.x1]
        return [L.LineRead(float(staff.bottom + 30), [h1, h2], staff.space, crop, float(staff.x0), float(staff.bottom + 12))]

    monkeypatch.setattr(L, "read_candidates", fake_read)


def test_group_page_systems_tolerates_missed_staff_and_rejects_bad_groups():
    img, _ = _hymnal_missed_staff_page()
    page = layout.analyze(img)
    assert len(page.staves) == 5
    with pytest.raises(layout.LayoutError, match="5 staves detected"):
        layout.group_systems(page.staves, 2)
    systems, incomplete = layout.group_page_systems(page, 2)
    assert [len(s) for s in systems] == [1, 2, 2]
    assert incomplete == {0}

    # 3 staves joined in one system asked for per_system=2 still raises LayoutError
    img3 = make_page([], BARS, NOTE_X)
    page3 = layout.analyze(img3)
    with pytest.raises(layout.LayoutError, match="3 staves detected"):
        layout.group_page_systems(page3, 2)


def test_attach_lyrics_and_barmap_keep_complete_systems_when_one_staff_is_missed(monkeypatch):
    from scorescan import barmap, clef, doubts
    img, sys_bars = _hymnal_missed_staff_page()
    _stub_candidates(monkeypatch, sys_bars)
    root = _satb_8bar_xml()
    plan = L.PartPlan([[0], [0], [1], [1]], [True, True, True, True], share=True, joined_bars=False,
                      skip_below_when_above_has_lyrics=True)
    rd = L.PageReader(img, 2, "eng")
    assert rd.incomplete_systems == {0}
    assert len(rd.first_complete_system()) == 2
    assert rd.has_lyrics(0) is True
    assert rd.has_lyrics(1) is False
    # Clef helpers safely ignore incomplete system 0
    clef.printed_glyph(rd, 0)
    clef.printed_octave_signs(rd, 0)

    rep = L.attach_lyrics(root, img, "eng", plan, rd, 2, gate=L.Gate(budget_slack=0.2, min_hyphen=0.0, min_agree=2))
    assert rep.status == "ok", rep.reason
    assert rep.systems == 3 and rep.systems_with_lyrics == 2
    assert rep.incomplete_systems == [{"system": 0, "staves_found": 1, "staves_expected": 2, "first_measure": 0, "n_measures": 2}]
    assert bool(rep.hidden_reasons) == bool(rep.lines_hidden)
    assert rep.per_part == {"P1": 12, "P2": 12, "P3": 12, "P4": 12}

    # Measures 1-2 (incomplete system 0) stay empty; measures 3-8 receive exact aligned lyrics across all 4 voices
    for p in root.findall("part"):
        ms = p.findall("measure")
        got = [[ly.findtext("text") for ly in m.findall(".//lyric")] for m in ms]
        assert got == [[], [], ["Come", "and"], ["sing", "now"], ["to", "day"], ["Lift", "your"], ["voice", "in"], ["a", "song"]]

    # barmap and doubts handle the partial system cleanly
    pm = barmap.map_page(1, img, rd, plan, 8)
    assert pm.status == "ok" and pm.counts == [2, 3, 3]
    db = doubts.collect([root], [{"page": 1, "report": rep.as_dict()}], [None], root, [1])
    assert db.omitted == {1: 2}


def test_attach_lyrics_infers_bar_count_for_single_incomplete_system_with_missing_barlines(monkeypatch):
    """When the lone incomplete system has unreadable barlines, its measure count is inferred from the complete systems."""
    img, sys_bars = _hymnal_missed_staff_page(omit_sys0_barlines=True)
    _stub_candidates(monkeypatch, sys_bars)
    root = _satb_8bar_xml()
    plan = L.PartPlan([[0], [0], [1], [1]], [True, True, True, True], share=True, joined_bars=False,
                      skip_below_when_above_has_lyrics=True)
    rd = L.PageReader(img, 2, "eng")
    rep = L.attach_lyrics(root, img, "eng", plan, rd, 2, gate=L.Gate(budget_slack=0.2, min_hyphen=0.0, min_agree=2))
    assert rep.status == "ok", rep.reason
    assert rep.incomplete_systems == [{"system": 0, "staves_found": 1, "staves_expected": 2, "first_measure": 0, "n_measures": 2}]
    assert rep.per_part == {"P1": 12, "P2": 12, "P3": 12, "P4": 12}
