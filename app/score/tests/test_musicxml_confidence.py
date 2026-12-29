import gzip
from pathlib import Path

import pytest
from lxml import etree

from scorescan import choir, confidence, lyrics, musicxml as mx
from scorescan.omr import PageResult
from test_tracks import build_xml


def root_of(xml):
    return mx.parse(xml)


def test_join_pages_renumbers_and_keeps_parts():
    a = root_of(build_xml([("S", "C", 5)], measures=3, piano=False))
    b = root_of(build_xml([("S", "D", 5)], measures=2, piano=False))
    j = mx.join_pages([a, b])
    ms = j.find("part").findall("measure")
    assert [m.get("number") for m in ms] == ["1", "2", "3", "4", "5"]
    assert ms[3].find("note/pitch/step").text == "D"
    assert mx.stats(j)["measures"] == 5


def test_join_pages_part_count_mismatch_is_an_error():
    a = root_of(build_xml([("S", "C", 5)], piano=True))
    b = root_of(build_xml([("S", "C", 5)], piano=False))
    with pytest.raises(mx.MusicXMLError, match="page 2 has 1 parts, page 1 has 2"):
        mx.join_pages([a, b])


def test_measure_length_problems_known_answer():
    ok = root_of(build_xml([("S", "C", 5)], measures=4, piano=False))
    assert mx.measure_length_problems(ok)["measures_wrong"] == 0
    bad = root_of(build_xml([("S", "C", 5)], measures=4, piano=False))
    # make measure 2 one beat too long and measure 3 one beat short (inner measures are checked strictly)
    ms = bad.find("part").findall("measure")
    ms[1].append(etree.fromstring("<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration></note>"))
    ms[2].remove(ms[2].findall("note")[-1])
    r = mx.measure_length_problems(bad)
    assert r["measures_wrong"] == 2 and {d[1] for d in r["details"]} == {"2", "3"}


def test_validation_errors():
    with pytest.raises(mx.MusicXMLError, match="not well-formed"):
        mx.parse(b"<score-partwise><part>")
    with pytest.raises(mx.MusicXMLError, match="expected score-partwise"):
        mx.parse(b"<score-timewise/>")
    empty = b'<score-partwise><part-list/><part id="P1"><measure number="1"/></part></score-partwise>'
    with pytest.raises(mx.MusicXMLError, match="no pitched notes"):
        mx.stats(mx.parse(empty))


def page(i, measures, parts=2, notes=100, engine="copista"):
    return PageResult(i, None, engine, xml=b"x", stats={"measures": measures, "parts": parts, "notes": notes,
                                                                  "staves_per_part": [1] * parts})


def test_confidence_engine_disagreement_is_flagged():
    root = root_of(build_xml([("S", "C", 5)], measures=6, piano=False))
    c = confidence.assess([page(1, 14)], {1: {"measures": 17, "parts": 2, "notes": 100, "staves_per_part": [1, 1], "engine": "homr"}}, [], root)
    assert c.level in ("caution", "low")
    assert any("different numbers of bars" in m and "14" in m and "17" in m for m in c.messages)


def test_confidence_engines_agree_and_lengths_ok_is_good():
    root = root_of(build_xml([("S", "C", 5)], measures=6, piano=False))
    c = confidence.assess([page(1, 6)], {1: {"measures": 6, "parts": 2, "notes": 102, "staves_per_part": [1, 1], "engine": "homr"}}, [], root,
                          lyrics_requested=False)
    assert c.level == "good"
    assert "is not noticed" in c.as_markdown()


def test_confidence_bad_bar_lengths_and_failed_page():
    bad = root_of(build_xml([("S", "C", 5)], measures=6, piano=False))
    for m in bad.find("part").findall("measure")[1:5]:
        m.remove(m.findall("note")[-1])
    failed = PageResult(2, None, "copista", error="copista exited with code 2")
    c = confidence.assess([page(1, 6)], None, [], bad, [failed], False)
    assert c.level == "low"
    assert any("do not add up" in m for m in c.messages)
    assert any("Page 2 could not be read" in m and "code 2" in m for m in c.messages)


def test_confidence_reports_lyric_skip_reason():
    root = root_of(build_xml([("S", "C", 5)], measures=6, piano=False))
    rep = {"page": 1, "report": {"status": "skipped", "reason": "measure count mismatch: 21 vs 17", "image_measures": 21,
                                 "xml_measures": 17, "overflow": 0, "measures_overflow": [], "syllables_attached": 0}}
    c = confidence.assess([page(1, 6)], None, [rep], root)
    assert any("words could not be matched" in m for m in c.messages)
    assert any("21 vs 17" in x for x in c.checks)  # the technical reason stays in the details


@pytest.mark.parametrize("status", ["skipped", "ok"])
def test_single_staff_instrumental_photo_has_no_missing_words_notice(status):
    fixture = Path(__file__).parent / "data/gregology_photo/o2-stand-01.app.musicxml.gz"
    root = root_of(gzip.decompress(fixture.read_bytes()))
    report = lyrics.LyricReport(status=status, reason="layout analysis failed" if status == "skipped" else "")
    c = confidence.assess([page(1, 23, parts=1)], lyric_reports=[{"page": 1, "report": report.as_dict()}],
                          joined_root=root, lay=choir.decide(root))
    assert c.level == "good"
    assert not any("words" in m.lower() for m in c.as_dict()["messages"])


@pytest.mark.parametrize("name, printed, vocal", [("Soprano", False, True), ("Part 1", True, True), ("Viola", False, False)])
def test_single_staff_bar_mismatch_reports_words_only_for_vocals(name, printed, vocal):
    root = root_of(build_xml([(name, "C", 5)], piano=False))
    lay = choir.decide(root, choir.Evidence(lyrics_under={0: printed}))
    report = lyrics.LyricReport(status="skipped", reason="measure count mismatch", image_measures=5, xml_measures=4)
    c = confidence.assess([page(1, 4, parts=1)], lyric_reports=[{"page": 1, "report": report.as_dict()}],
                          joined_root=root, lay=lay)
    assert c.level == "caution"
    assert any("words could not be matched" in m for m in c.messages) == vocal
    if not vocal:
        assert any("different numbers of bars" in m for m in c.messages)


def test_single_staff_skip_is_reported_when_another_page_has_hidden_lyrics():
    root = root_of(build_xml([("Part 1", "C", 5)], piano=False))
    reports = [{"page": 1, "report": lyrics.LyricReport(status="skipped", reason="layout analysis failed").as_dict()},
               {"page": 2, "report": lyrics.LyricReport(lines_read=1, lines_hidden=1).as_dict()}]
    c = confidence.assess([page(1, 2, parts=1), page(2, 2, parts=1)], lyric_reports=reports,
                          joined_root=root, lay=choir.decide(root))
    assert any("Page 1: the words could not be matched" in m for m in c.messages)
    assert any("left out on purpose" in m for m in c.messages)


def test_confidence_note_has_no_jargon():
    root = root_of(build_xml([("S", "C", 5)], measures=6, piano=False))
    for m in root.find("part").findall("measure")[1:5]:
        m.remove(m.findall("note")[-1])
    rep = {"page": 1, "report": {"status": "ok", "reason": "", "overflow": 2, "measures_overflow": [3, 4], "syllables_attached": 5,
                                 "image_measures": 6, "xml_measures": 6, "lines_read": 3, "lines_shown": 1, "lines_hidden": 2}}
    c = confidence.assess([page(1, 6)], {1: {"measures": 9, "parts": 2, "notes": 10, "staves_per_part": [1, 1], "engine": "homr"}}, [rep], root)
    text = (c.as_markdown() + " ".join(c.checks)).lower()
    for word in ("omr", "engine", "measure", "barline", "recognis", "ocr", "musicxml", "syllables without"):
        assert word not in text, (word, text)
    assert any("left out on purpose" in m for m in c.messages)


def test_doubts_name_the_bars_in_player_numbering():
    from lxml import etree
    from scorescan import doubts
    a = root_of(build_xml([("S", "C", 5)], measures=3, piano=False))
    b = root_of(build_xml([("S", "D", 5)], measures=4, piano=False))
    joined = mx.join_pages([a, b])
    ms = joined.find("part").findall("measure")
    ms[4].remove(ms[4].findall("note")[-1])  # bar 5 = page 2, bar 2: too short
    rep1 = {"page": 1, "report": {"status": "ok", "measures_overflow": [2], "hidden_reasons": [
        {"system": 0, "part": "P1", "verse": 1, "reason": "x", "first_measure": 0, "n_measures": 3}]}}
    rep2 = {"page": 2, "report": {"status": "ok", "measures_overflow": [4], "hidden_reasons": [
        {"system": 0, "part": "P1", "verse": 1, "reason": "x", "first_measure": 2, "n_measures": 2}]}}
    d = doubts.collect([a, b], [rep1, rep2], [None, None], joined, [1, 2])
    assert d.bars == {5: ["length"], 2: ["lyrics"], 7: ["lyrics"]}
    assert d.omitted == {1: 3, 6: 2}
    out = d.as_dict()
    assert out["bars"][0] == {"bar": 2, "kinds": ["lyrics"], "say": "A note in this bar may be misread (a word has no note to sit on). Compare it with your copy."}
    d.add_cross([2])
    assert d.as_dict()["bars"][0]["kinds"] == ["lyrics", "cross"]
