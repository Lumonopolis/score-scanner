"""The safe merge for PDF uploads (``source="pdf"``): the reader never makes the page of several staves per system; a reader bar replaces copista's only where
copista's does not add up (same time signature); every other differing bar stays copista's, tinted.  The safe-merge tests, run with
``source="pdf"``; plus the contrast with ``source="image"`` (the first hosted version's merge)."""
import cv2  # noqa: F401
import pytest

from scorescan import musicxml as mx, pipeline, reader, sms, vote
from test_reader_engine import BAR, SP, page, read_of, two_system_page

PDF = {"source": "pdf"}


def test_source_of_upload_path():
    assert pipeline.source_of("a/b/Score.PDF") == "pdf" and pipeline.source_of("x.pdf") == "pdf"
    assert pipeline.source_of("x.png") == "image" and pipeline.source_of("x.jpg") == "image" and pipeline.source_of("pdf") == "image"


def test_an_unknown_source_is_an_error():
    g, boxes = two_system_page()
    c = sms.lines_to_musicxml([BAR, BAR], 2)
    with pytest.raises(ValueError, match="source"):
        reader.merge_page(c, read_of(boxes[:2], [BAR, BAR]), g, source="PDF")


def lines3():
    s_line = BAR + "note-L5_4 note-S4_4 note-L4_4 note-S3_4 barline".split()
    return s_line


def test_reader_bar_replaces_copistas_where_copistas_does_not_add_up_and_is_tinted():
    g, boxes = two_system_page()
    s_line = lines3()
    wrong = list(s_line)
    del wrong[wrong.index("note-S4_4") + 2]  # copista lost the last note of bar 3: its bar does not add up, the reader's does
    c = sms.lines_to_musicxml([wrong, s_line], 2)
    m = reader.merge_page(c, read_of(boxes[:2], [s_line, s_line]), g, **PDF)
    assert m.replaced == 1 and m.doubtful == [(0, "3")] and m.xml is not None
    got = vote.read_tracks(mx.parse(m.xml))[0]
    want = vote.read_tracks(mx.parse(sms.lines_to_musicxml([s_line, s_line], 2)))[0]
    assert [b.key() for b in got.bars] == [b.key() for b in want.bars]


def test_a_bar_that_differs_but_adds_up_in_copistas_reading_stays_copistas_and_is_tinted():
    g, boxes = two_system_page()
    s_line = lines3()
    wrong = [t if t != "note-S4_4" else "note-L4_4" for t in s_line]  # copista misreads one note; its bar still adds up
    c = sms.lines_to_musicxml([wrong, s_line], 2)
    m = reader.merge_page(c, read_of(boxes[:2], [s_line, s_line]), g, **PDF)
    assert m.replaced == 0 and m.kept == 1 and m.doubtful == [(0, "3")] and m.xml is None
    # the same page as an image upload takes the first hosted version's merge: the reader's bar replaces copista's
    d = reader.merge_page(c, read_of(boxes[:2], [s_line, s_line]), g, source="image")
    assert d.replaced == 1 and d.xml is not None


def test_a_replaced_bar_always_had_a_copista_bar_that_does_not_add_up():
    g, boxes = two_system_page()
    good = lines3()
    c_line = BAR[:BAR.index("barline")] + ["barline"] + "note-L3_2 note-L3_2 barline".split() + "note-L5_4 note-S4_4 barline".split()
    r_line = BAR[:BAR.index("barline")] + ["barline"] + "note-L3_2 note-S3_4 note-L4_4 barline".split() + good[len(BAR):]
    c = sms.lines_to_musicxml([c_line, good], 2)
    m = reader.merge_page(c, read_of(boxes[:2], [r_line, good]), g, **PDF)
    cb = {b.number: b for b in vote.read_tracks(mx.parse(c))[0].bars}
    taken = [n for s_, n in m.doubtful if any(v["slot"] == s_ and v["bar"] == n and v["choice"] == "sms" for v in m.votes)]
    assert taken == ["3"] and not reader.adds_up(cb["3"]) and reader.adds_up(cb["2"]) and m.kept == 1 and ("0", "2") not in taken
    assert "2" in [n for s_, n in m.doubtful]


def test_c1_staff_with_the_wrong_label_stays_copistas_and_differing_bars_are_tinted():
    g, boxes = two_system_page()
    toks_read = "clef-G2 key-0 time-4/4 note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline".split()  # as the reader writes a C1 staff
    toks_true = ["clef-C1"] + toks_read[1:]
    copista_wrong = sms.lines_to_musicxml([["clef-G2"] + toks_read[1:], toks_true], 2)  # copista: right notes under a wrong label for slot 0
    glyphs = {0: ("C1", 0.85, 0.3), 1: ("C1", 0.85, 0.3)}
    m = reader.merge_page(copista_wrong, read_of(boxes[:2], [toks_read, toks_read]), g, glyphs, **PDF)
    assert m.c_clefs == {0: "C1", 1: "C1"} and set(m.eligible) == {0, 1}
    assert m.xml is None and m.replaced == 0 and m.doubtful and all(s_ == 0 for s_, _n in m.doubtful)
    no_glyph = reader.merge_page(copista_wrong, read_of(boxes[:2], [toks_read, toks_read]), g, {0: ("C1", 0.5, 0.3)}, **PDF)
    assert no_glyph.c_clefs == {}


def test_a_page_with_several_staves_per_system_never_becomes_the_readers_page():
    g, boxes = page([[(100 + 130 * k, SP)] for k in range(8)])
    good = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(3))
    noise = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_8 barline" for _ in range(3))
    c = sms.lines_to_musicxml([noise.split()] * 4, 4)
    m = reader.merge_page(c, read_of(boxes, [good.split()] * 8), g, **PDF)
    assert m.rebuilt is None and len(vote.read_tracks(mx.parse(m.xml))) == 4
    assert any("several staves per system" in sk["reason"] for sk in m.skipped)
    # an image upload keeps that behaviour (the page may become the reader's)
    d = reader.merge_page(c, read_of(boxes, [good.split()] * 8), g, source="image")
    assert d.rebuilt is not None


def test_pdf_a_part_photo_of_single_staves_may_still_be_the_readers_page():
    g, boxes = page([[(100 + 130 * k, SP)] for k in range(6)])
    good = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(3))
    short = "clef-G2 key-0 time-4/4 note-L1_4 note-S1_4 barline note-L1_4 barline"
    m = reader.merge_page(sms.lines_to_musicxml([short.split(), good.split()], 2), read_of(boxes, [good.split()] * 6), g, photo=True, source="pdf")
    assert m.rebuilt and m.rebuilt["slots_per_system"] == 1


def test_guard_keyboard_systems_copistas_two_staves_stay_for_pdf():
    g, boxes = page([[(100, SP), (240, SP)], [(500, SP), (640, SP)]])
    GOOD_LINE = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(3))
    c = sms.lines_to_musicxml([GOOD_LINE.split()] * 2, 2)
    m = reader.merge_page(c, read_of(boxes, [GOOD_LINE.split()] * 4), g, photo=True, source="pdf")
    assert m.rebuilt is None and (m.xml is None or len(vote.read_tracks(mx.parse(m.xml))) == 2)


def test_pipeline_passes_source_through_to_the_merge():
    import inspect

    assert inspect.signature(pipeline.scan).parameters["source"].default == "image"
    assert inspect.signature(pipeline._scan_stream).parameters["source"].default == "image"
    assert inspect.signature(pipeline._reader_result).parameters["source"].default == "image"
    assert "source" in inspect.signature(pipeline.choose_merge).parameters
    assert "source=source" in inspect.getsource(pipeline.choose_merge)
    assert "source, rep" in inspect.getsource(pipeline._reader_result)   # the page's source reaches ``choose_merge``
