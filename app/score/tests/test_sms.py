"""The sheet-music-scanner reader as a second engine: token -> MusicXML mapping with known answers, its limits, and the vote with it."""
import json
from fractions import Fraction
from pathlib import Path

import pytest
from lxml import etree

from scorescan import musicxml as mx, sms, vote

DATA = Path(__file__).parent / "data"
Q = sms.DIVISIONS


def pitches(tokens, state=None):
    return [t for t in sms.positions_to_pitches(tokens.split(), state)]


# ----------------------------------------------------------------------------- positions -> pitches (known answers)

def test_treble_places():
    # bottom line E4; L1 E4, S1 F4, L2 G4, S2 A4, L3 B4, S3 C5, L4 D5, S4 E5, L5 F5, L0 (first ledger below) C4, S0 D4, L6 A5
    got = pitches("clef-G2 note-L1_4 note-S1_4 note-L2_4 note-S2_4 note-L3_4 note-S3_4 note-L4_4 note-S4_4 note-L5_4 note-S0_4 note-L0_4 note-L6_4")
    assert [t.split("-")[1].split("_")[0] for t in got[1:]] == ["E4", "F4", "G4", "A4", "B4", "C5", "D5", "E5", "F5", "D4", "C4", "A5"]


def test_clefs_other_than_treble():
    # F4: bottom line G2; C3 (alto): bottom line F3; C4 (tenor): bottom line D3; G2_8vb sounds an octave below the treble clef
    first = lambda c: pitches(f"clef-{c} note-L1_4")[1].split("-")[1].split("_")[0]
    assert (first("G2"), first("F4"), first("C3"), first("C4"), first("G2_8vb")) == ("E4", "G2", "F3", "D3", "E3")
    # the middle line of each C clef is middle C
    assert pitches("clef-C3 note-L3_4")[1].startswith("note-C4")  # alto: the clef sits on the middle line
    assert pitches("clef-C4 note-L4_4")[1].startswith("note-C4")  # tenor: on the fourth line


def test_key_accidentals_measure_memory_and_tie():
    # D major (2 sharps): F and C sharp; a natural cancels for the rest of the bar; the barline resets; a tie keeps the tied-from accidental
    t = "clef-G2 key-2# note-L5_4 note-S3_4 acc-n note-L5_4 note-L5_4 barline note-L5_4 acc-b note-S4_4 tie note-S4_4 note-S4_4"
    got = [x.split("-")[1].split("_")[0] for x in pitches(t) if x.startswith("note")]
    assert got == ["F#5", "C#5", "F5", "F5", "F#5", "Eb5", "Eb5", "Eb5"]


def test_flats_key_and_chord_order_kept():
    t = "clef-F4 key-3b note-L3_4 note-S1_8 chord note-S3_8"
    got = pitches(t)
    assert [x.split("-")[1].split("_")[0] for x in got if x.startswith("note")] == ["D3", "Ab2", "Eb3"]
    assert got[-2] == "chord"


def test_note_before_a_clef_is_an_error_not_a_guess():
    with pytest.raises(sms.SmsError, match="before any clef"):
        sms.positions_to_pitches("note-L1_4".split())


def test_state_carries_over_between_lines():
    st = sms.State()
    sms.positions_to_pitches("clef-F4 key-1# time-3/4 note-L1_4".split(), st)
    nxt = sms.positions_to_pitches("note-L4_4".split(), st)  # a later line of the same staff without its own clef or key
    assert nxt == ["note-F#3_4"] and st.time == (3, 4)


@pytest.mark.parametrize("line", json.loads((DATA / "sms_real_lines.json").read_text())["lines"], ids=lambda l: f"{l['photo']}-{l['clef']}")
def test_matches_the_models_own_conversion_on_real_readings(line):
    """Lines the reader really wrote on phone photos (G2, F4, C3, C4); the model's own ``to_pitches`` gave the ``pitches`` field."""
    assert sms.positions_to_pitches(line["checked"]) == line["pitches"]


def test_lengths():
    assert sms.tuplet_length("4") == 1 and sms.tuplet_length("2.") == 3 and sms.tuplet_length("8:3") == Fraction(1, 3)
    assert sms.tuplet_length("16:5/4") == Fraction(1, 5) and sms.tuplet_length("4..") == Fraction(7, 4)
    assert sms.tuplet_length("16:6") == Fraction(1, 6)  # six in the time of four


# ----------------------------------------------------------------------------- tokens -> MusicXML

def tree(lines, n=None):
    return mx.parse(sms.lines_to_musicxml(lines, n))


def bars_of(root, part=0):
    out = []
    for m in root.findall("part")[part].findall("measure"):
        out.append([(n.findtext("pitch/step") + (("#" if n.findtext("pitch/alter") == "1" else "b" if n.findtext("pitch/alter") == "-1" else "")) + n.findtext("pitch/octave")
                      if n.find("pitch") is not None else "rest", int(n.findtext("duration")) if n.find("duration") is not None else 0) for n in m.findall("note")])
    return out


def test_musicxml_of_one_line():
    root = tree(["clef-G2 key-2b time-3/4 note-S1_4 acc-# note-L2_4 note-L2_2 barline rest-2. barline note-L3_8:3 note-L3_8:3 note-L3_8:3 note-L3_2".split()])
    assert root.findtext("part/measure/attributes/key/fifths") == "-2"
    assert (root.findtext("part/measure/attributes/time/beats"), root.findtext("part/measure/attributes/time/beat-type")) == ("3", "4")
    b = bars_of(root)
    assert b[0] == [("F4", Q), ("G#4", Q), ("G#4", 2 * Q)]
    assert b[1] == [("rest", 3 * Q)]
    assert [x[1] for x in b[2]] == [16, 16, 16, 96]  # three triplet eighths (1/3 quarter each) and a half
    tm = root.findall("part/measure")[2].find("note/time-modification")
    assert (tm.findtext("actual-notes"), tm.findtext("normal-notes")) == ("3", "2")


def test_chords_ties_graces_and_multirests():
    root = tree(["clef-G2 time-2/4 note-L1_8 chord note-L2_8 note-L1_4 tie barline note-L1_2 grace-S1_16 note-L2_2 multirest count-3 barline".split()])
    ms = root.findall("part/measure")
    n0 = ms[0].findall("note")
    assert n0[1].find("chord") is not None and n0[0].findtext("duration") == n0[1].findtext("duration") == str(Q // 2)
    assert n0[2].find("tie") is not None and n0[2].find("tie").get("type") == "start"
    assert ms[1].find("note/tie").get("type") == "stop"  # the tie closes on the next E4
    assert ms[1].find("note/grace") is not None
    assert len(ms) == 5 and all(m.find("note/rest") is not None for m in ms[2:])


def test_unsupported_or_unreadable_line_is_recorded_not_guessed():
    xml = sms.lines_to_musicxml(["clef-G2 note-L1_4 barline".split(), "note-L1_4 barline".split()], 2)
    assert sms.bad_lines(xml).keys() == {1}  # the second staff never showed a clef: no notes from it, and the line is flagged
    with pytest.raises(sms.SmsError):
        sms.lines_to_musicxml(["note-L1_4".split()], strict=True)


def test_slots_join_systems_and_staff_count_must_divide():
    a = "clef-G2 key-1# time-2/4 note-L1_4 note-L2_4 barline".split()
    b = "clef-F4 key-1# note-L1_4 note-L2_4 barline".split()
    c = "clef-G2 key-1# note-L3_4 note-L4_4 barline".split()
    d = "clef-F4 key-1# note-L3_4 note-L4_4 barline".split()
    root = tree([a, b, c, d], 2)
    assert len(root.findall("part")) == 2 and len(root.findall("part")[0].findall("measure")) == 2
    assert bars_of(root, 1)[1][0][0] == "D3"  # second system, second staff: F clef, bottom line G2, third line D3
    with pytest.raises(sms.SmsError, match="do not divide"):
        sms.lines_to_musicxml([a, b, c], 2)
    # the tokens survive, and the same reading can be laid out for another staff count
    assert sms.lines_of(sms.lines_to_musicxml([a, b, c, d])) == [a, b, c, d]
    assert len(tree([a, b, c, d]).findall("part")) == 4 and len(mx.parse(sms.regroup(sms.lines_to_musicxml([a, b, c, d]), 2)).findall("part")) == 2


# ----------------------------------------------------------------------------- eligibility and the vote

BAR = "note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline"  # E F G A in treble


def line(*bars, head="clef-G2 key-0 time-4/4"):
    return (head + " " + " ".join(bars)).split()


def single(lines):
    return sms.lines_to_musicxml(lines, 1)


def two_voice(xml):
    """Add a second voice to bar 1 of the copista tree."""
    root = etree.fromstring(xml)
    m = root.find("part/measure")
    bk = etree.SubElement(m, "backup")
    etree.SubElement(bk, "duration").text = str(4 * Q)
    for p in "CCCC":
        n = etree.SubElement(m, "note")
        pt = etree.SubElement(n, "pitch")
        etree.SubElement(pt, "step").text = p
        etree.SubElement(pt, "octave").text = "4"
        etree.SubElement(n, "duration").text = str(Q)
        etree.SubElement(n, "voice").text = "2"
    return etree.tostring(root)


GOOD = [BAR, "note-S3_4 note-L4_4 note-S4_4 note-L3_4 barline", "note-L3_4 note-S2_4 note-L2_4 note-S1_4 barline", "note-L2_1 barline"]


def voted(copista_bars, sms_bars, **kw):
    pv = vote.vote_page(single([line(*copista_bars)]), single([line(*sms_bars)]), second="sms", **kw)
    return pv


def test_vote_takes_the_bar_that_fits_when_copista_does_not():
    bad_c = list(GOOD)
    bad_c[1] = "note-S3_4 note-L4_4 note-S4_4 barline"  # three quarters in 4/4: the bar does not add up (hard check)
    pv = voted(bad_c, GOOD)
    assert pv.homr == 1 and pv.xml is not None
    assert bars_of(mx.parse(pv.xml))[1] == bars_of(mx.parse(single([line(*GOOD)])))[1]
    assert pv.as_dict()["second_engine"] == "sms"


def test_vote_keeps_copista_when_both_fit_and_differ_a_little():
    other = list(GOOD)
    other[2] = "note-L3_4 note-S2_4 note-L2_4 note-L2_4 barline"  # also fills and sits in the key: no evidence for the swap
    pv = voted(GOOD, other)
    assert pv.homr == 0 and pv.xml is None


def test_vote_keeps_copista_when_the_second_reader_is_the_one_that_fails():
    bad_s = list(GOOD)
    bad_s[1] = "note-S3_4 note-L4_4 barline"
    pv = voted(GOOD, bad_s)
    assert pv.homr == 0 and pv.xml is None


def test_vote_tints_a_bar_neither_reading_fits():
    bad_c, bad_s = list(GOOD), list(GOOD)
    bad_c[1] = "note-S3_4 note-L4_4 barline"
    bad_s[1] = "note-S3_4 barline"
    pv = voted(bad_c, bad_s)
    assert pv.homr == 0 and pv.doubtful == [(0, "2")]


def test_two_voice_staff_is_never_read_with_the_second_reader():
    bad_c = list(GOOD)
    bad_c[1] = "note-S3_4 note-L4_4 barline"
    xml_c = two_voice(single([line(*bad_c)]))
    pv = vote.vote_page(xml_c, single([line(*GOOD)]), second="sms")
    assert pv.homr == 0 and pv.xml is None
    assert any("two voices" in s["reason"] for s in pv.skipped)


def test_unsupported_clef_and_clef_disagreement_are_skipped():
    bad_c = list(GOOD)
    bad_c[1] = "note-S3_4 note-L4_4 barline"
    c1 = single([line(*bad_c)])
    root = etree.fromstring(c1)
    root.find("part/measure/attributes/clef/line").text = "1"  # C1 is not on the reader's list (and the reader says G2 anyway)
    root.find("part/measure/attributes/clef/sign").text = "C"
    pv = vote.vote_page(etree.tostring(root), single([line(*GOOD)]), second="sms")
    assert pv.homr == 0 and any("not on the reader's list" in s["reason"] for s in pv.skipped)
    pv = vote.vote_page(single([line(*bad_c, head="clef-F4 key-0 time-4/4")]), single([line(*GOOD)]), second="sms")  # both supported, they disagree
    assert pv.homr == 0 and any("clef differs" in s["reason"] for s in pv.skipped)


def test_staff_count_mismatch_is_reported_not_voted():
    two_slot_c = sms.lines_to_musicxml([line(*GOOD)] * 2, 2)
    odd = sms.lines_to_musicxml([line(*GOOD)] * 3)  # three staves read for two slots: nothing is dropped or invented to make it fit
    pv = vote.vote_page(two_slot_c, odd, second="sms")
    assert pv.xml is None and pv.homr == 0 and any("do not divide" in s["reason"] for s in pv.skipped)


# ----------------------------------------------------------------------------- the real reader on a drawn staff (skipped without its environment)

import os


def _reader_ready():
    py = os.environ.get("SMS_PYTHON")
    if not py or not Path(py).exists():
        return False, "SMS_PYTHON is not set (see RUN.md section 3)"
    try:
        import cairosvg, verovio  # noqa: F401
    except ImportError as e:
        return False, f"needs verovio and cairosvg to draw the staff: {e}"
    return True, ""


needs_reader = pytest.mark.skipif(not _reader_ready()[0], reason=_reader_ready()[1])


def _draw(xml: bytes, tmp_path: Path) -> Path:
    import cairosvg
    import verovio

    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": 2100, "pageHeight": 600, "scale": 60, "header": "none", "footer": "none", "adjustPageHeight": True})
    assert tk.loadData(xml.decode())
    png = tmp_path / "staff.png"
    cairosvg.svg2png(bytestring=tk.renderToSVG(1).encode(), write_to=str(png), output_width=2480, background_color="white")
    return png


@needs_reader
@pytest.mark.parametrize("clef,head", [("G2", "clef-G2 key-2# time-4/4"), ("F4", "clef-F4 key-1b time-4/4"), ("C3", "clef-C3 key-0 time-4/4"), ("C4", "clef-C4 key-0 time-4/4"),
                                         ("G2_8vb", "clef-G2_8vb key-0 time-4/4")])
def test_the_reader_reads_a_drawn_staff_to_the_notes_that_were_drawn(clef, head, tmp_path):
    bars = ["note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline", "note-L3_2 note-S3_4 note-L4_4 barline", "note-S4_8 note-L5_8 note-S4_4 rest-2 barline",
            "note-L3_4. note-S3_8 note-L2_2 barline"]
    truth = (head + " " + " ".join(bars)).split()
    xml = sms.lines_to_musicxml([truth], 1)
    be = sms.SmsBackend()
    got = be.recognize(_draw(xml, tmp_path))
    want_tree, got_tree = mx.parse(xml), mx.parse(got)
    a, b = vote.read_tracks(want_tree)[0], vote.read_tracks(got_tree)[0]
    assert len(a.bars) == len(b.bars) == 4
    assert [x.key() for x in a.bars] == [x.key() for x in b.bars], f"clef {clef}: the reader's bars differ from the drawn ones"


def test_common_and_cut_time_are_time_signatures_not_ignored_tokens():
    from fractions import Fraction
    assert sms.parse_time("time-C") == (4, 4) and sms.parse_time("time-C|") == (2, 2) and sms.parse_time("time-6/8") == (6, 8)
    with pytest.raises(sms.SmsError):
        sms.parse_time("time-X")
    bar = "note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline"
    xml = sms.lines_to_musicxml([f"clef-G2 key-0 time-C| {bar} {bar}".split()], 1)
    root = etree.fromstring(xml)
    assert [(t.findtext("beats"), t.findtext("beat-type")) for t in root.iter("time")] == [("2", "2")]
