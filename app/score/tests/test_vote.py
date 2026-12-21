"""Known-answer tests for the engine vote (scorescan.vote): hand-built MusicXML, every expected choice worked out by hand."""
from lxml import etree

from scorescan import musicxml as mx, vote

STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note(p, dur, voice=1, staff=None, chord=False):
    step, octave = p[0], int(p[1:])
    x = "<note>" + ("<chord/>" if chord else "") + f"<pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>{dur}</duration><voice>{voice}</voice>"
    if staff:
        x += f"<staff>{staff}</staff>"
    return x + "</note>"


def rest(dur, voice=1):
    return f"<note><rest/><duration>{dur}</duration><voice>{voice}</voice></note>"


def bar(*voices, staff=None):
    """voices: lists of (pitch|None, dur); durations in divisions (4 = a quarter)."""
    out = ""
    for k, v in enumerate(voices):
        if k:
            out += f"<backup><duration>{sum(d for _, d in voices[k - 1])}</duration></backup>"
        out += "".join(note(p, d, k + 1, staff) if p else rest(d, k + 1) for p, d in v)
    return out


def score(staves, divisions=4, beats=4, beat_type=4, fifths=0, clefs=("G",)):
    """staves: list (one part each) of list of measure bodies."""
    pl = "".join(f'<score-part id="P{i + 1}"><part-name>P{i + 1}</part-name></score-part>' for i in range(len(staves)))
    body = ""
    for i, ms in enumerate(staves):
        sign, line = ("F", 4) if clefs[min(i, len(clefs) - 1)] == "F" else ("G", 2)
        body += f'<part id="P{i + 1}">'
        for k, m in enumerate(ms):
            a = (f"<attributes><divisions>{divisions}</divisions><key><fifths>{fifths}</fifths></key><time><beats>{beats}</beats>"
                 f"<beat-type>{beat_type}</beat-type></time><clef><sign>{sign}</sign><line>{line}</line></clef></attributes>") if k == 0 else ""
            body += f'<measure number="{k + 1}">{a}{m}</measure>'
        body += "</part>"
    return f'<?xml version="1.0"?><score-partwise version="3.1"><part-list>{pl}</part-list>{body}</score-partwise>'.encode()


Q = 4  # a quarter in divisions
C4 = [("C5", Q), ("D5", Q), ("E5", Q), ("D5", Q)]  # one full 4/4 bar


def voted_notes(rep: vote.PageVote, part=0):
    root = mx.parse(rep.xml)
    out = []
    for m in root.findall("part")[part].findall("measure"):
        out.append([(n.findtext("pitch/step") + n.findtext("pitch/octave"), int(n.findtext("duration"))) for n in m.findall("note") if n.find("pitch") is not None])
    return out


def test_identical_readings_are_never_touched():
    x = score([[bar(C4)] * 3])
    rep = vote.vote_page(x, x)
    assert rep.xml is None and rep.agree == 3 and rep.doubtful == [] and rep.homr == 0


def test_bar_that_does_not_add_up_takes_the_other_engines_reading():
    c = score([[bar(C4), bar([("C5", Q), ("D5", Q), ("E5", Q)]), bar(C4)]])  # bar 2 lost a quarter
    h = score([[bar(C4), bar(C4), bar(C4)]])
    rep = vote.vote_page(c, h)
    assert rep.homr == 1 and rep.doubtful == []
    nb = voted_notes(rep)
    assert [n for n, _ in nb[1]] == ["C5", "D5", "E5", "D5"]
    assert mx.measure_length_problems(mx.parse(rep.xml))["details"] == []


def test_octave_misread_is_outvoted_by_the_range_check():
    # copista has the soprano line an octave and a half too high in bar 2 (C8): outside the staff's range, a leap of 2 octaves
    c = score([[bar(C4), bar([("C8", Q), ("D8", Q), ("E8", Q), ("D8", Q)]), bar(C4)]])
    h = score([[bar(C4), bar(C4), bar(C4)]])
    rep = vote.vote_page(c, h)
    assert rep.homr == 1
    assert [n for n, _ in voted_notes(rep)[1]] == ["C5", "D5", "E5", "D5"]


def test_when_neither_reading_passes_copista_is_kept_and_the_bar_is_doubtful():
    short_c = [("C5", Q), ("D5", Q), ("E5", Q)]
    short_h = [("C5", Q), ("D5", Q)]
    c = score([[bar(C4), bar(short_c), bar(C4)]])
    h = score([[bar(C4), bar(short_h), bar(C4)]])
    rep = vote.vote_page(c, h)
    assert rep.homr == 0 and rep.xml is None
    assert rep.doubtful == [(0, "2")]
    assert any(v.doubtful for v in rep.votes)


def test_both_pass_copista_is_kept_unless_the_other_fits_the_other_voices_better():
    # staff 1 (G): bar 2 reads G5 D5 C5 D5 or F5 D5 C5 D5; staff 2 (F) holds E3 for the bar.  F5 against E3 is a minor second on the
    # strong beat (no chord has both), G5 against E3 is consonant.  Copista with the consonant reading stays:
    low = [bar([("E3", 16)])] * 3
    top_c = [bar(C4), bar([("G5", Q), ("D5", Q), ("C5", Q), ("D5", Q)]), bar(C4)]
    top_h = [bar(C4), bar([("F5", Q), ("D5", Q), ("C5", Q), ("D5", Q)]), bar(C4)]
    rep = vote.vote_page(score([top_c, low], clefs=("G", "F")), score([top_h, low], clefs=("G", "F")))
    assert rep.homr == 0 and rep.xml is None
    # the other way round: copista has the clash, homr the consonant G5 -> homr wins on the vertical check alone (both pass the hard checks)
    rep = vote.vote_page(score([top_h, low], clefs=("G", "F")), score([top_c, low], clefs=("G", "F")))
    assert rep.homr == 1 and voted_notes(rep)[1][0][0] == "G5"


def test_two_voice_bar_can_mix_the_engines_per_voice():
    # copista: upper voice right, lower voice an octave and a half too low (C1, outside the range of a G staff);
    # homr: upper voice a leap of two octaves, lower right.  Neither whole reading passes, the mixed one does.
    up_ok = [("E5", Q), ("D5", Q), ("E5", Q), ("D5", Q)]
    up_bad = [("E5", Q), ("D5", Q), ("E7", Q), ("D5", Q)]
    lo_ok = [("C4", Q), ("B3", Q), ("C4", Q), ("B3", Q)]
    lo_bad = [("C1", Q), ("B0", Q), ("C1", Q), ("B0", Q)]
    two = lambda u, l: bar(u, l)
    c = score([[two(up_ok, lo_ok), two(up_ok, lo_bad), two(up_ok, lo_ok)]])
    h = score([[two(up_ok, lo_ok), two(up_bad, lo_ok), two(up_ok, lo_ok)]])
    rep = vote.vote_page(c, h)
    assert rep.mixed == 1 and rep.doubtful == []
    nb = voted_notes(rep)[1]
    assert [n for n, _ in nb] == ["E5", "D5", "E5", "D5", "C4", "B3", "C4", "B3"]
    assert mx.measure_length_problems(mx.parse(rep.xml))["details"] == []


def test_a_wrong_time_signature_of_one_engine_does_not_decide():
    # homr says 3/4 (every bar "too long"), copista 4/4 and its bars fill: the bars are held to copista's
    c = score([[bar(C4)] * 4])
    h = score([[bar(C4)] * 4], beats=3)
    tr = vote.vote_tracks(vote.read_tracks(mx.parse(c)), vote.read_tracks(mx.parse(h)))
    assert tr == {}  # identical notes: nothing to exchange, in particular nothing flagged against homr's meter
    rep = vote.vote_page(c, h)
    assert rep.time_signature["used"] == "copista" and rep.doubtful == []


def test_staff_count_mismatch_is_reported_not_voted():
    c = score([[bar(C4)] * 2, [bar(C4)] * 2])
    h = score([[bar(C4)] * 2])
    rep = vote.vote_page(c, h)
    assert rep.xml is None and rep.skipped and "staves" in rep.skipped[0]["reason"]


def test_reclef_moves_every_note_by_its_place_on_the_staff():
    # E4 is on the bottom line of a treble staff; the bottom line of a bass staff is G2, of an alto (C3) staff F3, of a tenor (C4) staff D3
    x = score([[bar([("E4", 16)]), bar([("G4", 16)])]])
    for new, want in (((("F", 4)), ["G2", "B2"]), ((("C", 3)), ["F3", "A3"]), ((("C", 4)), ["D3", "F3"])):
        root = mx.parse(x)
        part = root.find("part")
        assert vote.reclef_staff(part, 1, ("G", 2, 0), new) == 2
        got = [n.findtext("pitch/step") + n.findtext("pitch/octave") for n in part.iter("note")]
        assert got == want, (new, got)
        assert part.find("measure/attributes/clef/sign").text == new[0] and part.find("measure/attributes/clef/line").text == str(new[1])


def test_reclef_follows_the_key_signature_but_keeps_explicit_accidentals():
    # F5 under a treble clef moved to a bass clef is A3 (12 steps down).  In G major the F# came from the key signature: A3 has none.
    root = mx.parse(score([[bar([("F5", 16)])]], fifths=1).replace(b"<step>F</step>", b"<step>F</step><alter>1</alter>"))
    vote.reclef_staff(root.find("part"), 1, ("G", 2, 0), ("F", 4))
    n = root.find("part/measure/note/pitch")
    assert (n.findtext("step"), n.findtext("octave"), n.findtext("alter")) == ("A", "3", None)
    # in C major the same F# is an accidental written in the bar: it stays a sharp
    root = mx.parse(score([[bar([("F5", 16)])]], fifths=0).replace(b"<step>F</step>", b"<step>F</step><alter>1</alter>"))
    vote.reclef_staff(root.find("part"), 1, ("G", 2, 0), ("F", 4))
    n = root.find("part/measure/note/pitch")
    assert (n.findtext("step"), n.findtext("octave"), n.findtext("alter")) == ("A", "3", "1")


def test_choose_clef_image_engines_and_the_tie():
    assert vote.choose_clef(("G", 2, 0), ("C", 3, 0), ("C3", 0.9, 0.5)) == (("C", 3), "image + one engine")
    assert vote.choose_clef(("G", 2, 0), ("G", 2, 0), ("C3", 0.9, 0.5))[0] == ("C", 3)                 # a confident image outvotes two engines
    assert vote.choose_clef(("G", 2, 0), ("G", 2, 0), ("C3", 0.5, 0.05))[0] == ("G", 2)                # an unsure image does not
    assert vote.choose_clef(("G", 2, 0), ("C", 3, 0), None)[0] == ("G", 2)                             # nothing breaks the tie: copista
    assert vote.choose_clef(("G", 2, 0), ("C", 3, 0), ("C3", 0.5, 0.05))[0] == ("C", 3)                # the image sides with homr
    assert vote.choose_clef(("G", 2, 0), ("C", 3, 0), ("C4", 0.5, 0.05))[0] == ("G", 2)


def test_misread_c_clef_is_repaired_from_the_image_and_the_engines_then_agree():
    # an alto staff: homr read the C clef, copista read a treble clef (every pitch a sixth too high); the image shows C3
    c = score([[bar([("E4", 16)]), bar([("G4", 16)])]])
    h = score([[bar([("F3", 16)]), bar([("A3", 16)])]]).replace(b"<sign>G</sign><line>2</line>", b"<sign>C</sign><line>3</line>")
    rep = vote.vote_page(c, h, glyphs={0: ("C3", 0.9, 0.4)})
    assert rep.clef_choices[0]["chosen"] == ["C", 3] and rep.clef_choices[0]["basis"] == "image + one engine"
    assert rep.agree == 2 and rep.homr == 0 and rep.xml is not None   # the clef fix alone changes the tree
    root = mx.parse(rep.xml)
    assert [n.findtext("pitch/step") + n.findtext("pitch/octave") for n in root.iter("note")] == ["F3", "A3"]
    assert root.find("part/measure/attributes/clef/sign").text == "C"


def test_bars_are_aligned_when_one_engine_has_an_extra_bar():
    a = [bar([(p, 16)]) for p in ("C5", "D5", "E5", "F5", "G5")]
    b = [bar([(p, 16)]) for p in ("C5", "D5", "D5", "E5", "F5", "G5")]  # homr read one bar twice
    c, h = vote.read_tracks(mx.parse(score([a]))), vote.read_tracks(mx.parse(score([b])))
    al = vote.align_bars(c[0].bars, h[0].bars)
    assert [p for p in al if p[0] is not None and p[1] is not None] == [(0, 0), (1, 1), (2, 3), (3, 4), (4, 5)] or \
        [p for p in al if p[0] is not None and p[1] is not None] == [(0, 0), (1, 2), (2, 3), (3, 4), (4, 5)]
    assert sum(1 for p in al if p[0] is None) == 1


def test_homr_divisions_are_rescaled_into_the_copista_tree():
    # homr counts a quarter as 1, copista as 4; a voted bar must carry durations in the tree's one unit
    c = score([[bar(C4), bar([("C5", Q), ("D5", Q), ("E5", Q)]), bar(C4)]], divisions=4)
    h = score([[bar([(p, 1) for p, _ in C4])] * 3], divisions=1)
    rep = vote.vote_page(c, h)
    assert rep.homr == 1
    root = mx.parse(rep.xml)
    durs = [int(n.findtext("duration")) for n in root.findall("part/measure")[1].findall("note")]
    assert durs == [vote.D] * 4  # a quarter = D divisions in every bar of the part
    assert mx.measure_length_problems(root)["details"] == []


def test_lyric_overflow_is_a_hard_failure():
    # 5 syllables read under a bar of 4 notes: copista's 4 notes fail, homr's 5 notes pass
    five = [("C5", Q // 2), ("D5", Q // 2)] + [("E5", Q), ("D5", Q), ("C5", Q)]
    c = score([[bar(C4), bar(C4), bar(C4)]])
    h = score([[bar(C4), bar(five), bar(C4)]])
    rep = vote.vote_page(c, h, syllables={(0, 1): 5})
    assert rep.homr == 1
    rep = vote.vote_page(c, h)
    assert rep.homr == 0  # without the words copista's bar passes and the other has no advantage


def test_normalising_a_part_scales_bars_that_do_not_repeat_the_divisions():
    # divisions are declared in bar 1 only; every later bar must be scaled by the same factor (the bug that made a swapped page unreadable)
    c = score([[bar(C4), bar([("C5", Q), ("D5", Q), ("E5", Q)]), bar(C4), bar(C4)]], divisions=4)
    h = score([[bar([(p, 1) for p, _ in C4])] * 4], divisions=1)
    rep = vote.vote_page(c, h)
    root = mx.parse(rep.xml)
    assert [sum(int(n.findtext("duration")) for n in m.findall("note")) for m in root.findall("part/measure")] == [vote.D * 4] * 4
    assert root.find("part/measure/attributes/divisions").text == str(vote.D) and root.findall("part/measure")[2].find("attributes") is None


# ----------------------------------------------------------------------------- the pipeline with two engines (fake backends)
import cv2  # noqa: E402
import pytest  # noqa: E402

import synth  # noqa: E402
from scorescan import omr, pipeline  # noqa: E402


class _Fake(omr.Backend):
    xml = b""

    def available(self):
        return True, "ok"

    def recognize(self, image):
        return self.xml

    def recognize_timed(self, image, sp=None):
        return self.xml, {}


def _two_engine_page(tmp_path):
    bars = [60, 300, 540, 780, 1020]
    img = synth.make_page([], bars, [[100, 150, 200, 250], [340, 390, 440, 490], [580, 630, 680, 730], [820, 870, 920, 970]])
    cv2.imwrite(str(tmp_path / "page.png"), img)
    good = [["C", "D", "E", "F"], ["G", "A", "B", "C"], ["D", "E", "F", "G"], ["C", "C", "C", "C"]]
    bad = [list(b) for b in good]
    bad[1] = bad[1][:3]  # copista lost the last note of bar 2
    return tmp_path / "page.png", synth.make_xml(bad), synth.make_xml(good)


def test_pipeline_returns_the_voted_score_and_reports_it(tmp_path):
    page, xml_c, xml_h = _two_engine_page(tmp_path)

    class C(_Fake):
        name, xml = "fakec", xml_c

    class H(_Fake):
        name, xml = "fakeh", xml_h

    omr.register_backend("fakec", C)
    omr.register_backend("fakeh", H)
    plain = pipeline.scan(page, tmp_path / "plain", backend="fakec", cross_check="fakeh", read_lyrics=False, render_tracks=False, reader="off")
    voted = pipeline.scan(page, tmp_path / "voted", backend="fakec", cross_check="fakeh", read_lyrics=False, render_tracks=False, vote=True, reader="off")
    n_notes = lambda r: sum(1 for _ in mx.parse(r.musicxml).iter("note"))
    assert voted.report["vote"]["engines"] == ["fakec", "fakeh"]
    pv = voted.report["vote"]["pages"][0]
    assert pv["homr"] == 1 and pv["doubtful"] == []
    assert n_notes(voted) == n_notes(plain) + 1        # the lost quarter is back (the voice part), nothing else changed
    assert any("taken from fakeh" in c for c in voted.confidence.checks)
    assert "vote" not in plain.report


def test_vote_without_a_second_engine_fails_loudly(tmp_path):
    page, xml_c, _ = _two_engine_page(tmp_path)

    class C(_Fake):
        name, xml = "fakec", xml_c

    omr.register_backend("fakec", C)
    with pytest.raises(omr.OMRError, match="second engine"):
        pipeline.scan(page, tmp_path / "o", backend="fakec", read_lyrics=False, render_tracks=False, vote=True)


def test_engines_with_another_octave_sign_are_brought_to_one_convention():
    # copista: tenor staff as G8 with the sounding pitches (octave 3); homr: plain G with the written pitches (octave 4).  The bars are the same
    # notes; homr's staff is moved down an octave and carries copista's sign, so the vote can compare (and finds nothing to exchange).
    tenor = lambda o: [bar([(f"{p}{o}", Q) for p in "CDEF"]), bar([(f"{p}{o}", Q) for p in "GABC"]), bar([(f"{p}{o}", Q) for p in "DEFG"])]
    c = score([tenor(3)]).replace(b"<line>2</line>", b"<line>2</line><clef-octave-change>-1</clef-octave-change>")
    h = score([tenor(4)])
    rep = vote.vote_page(c, h)
    assert rep.skipped == [] and rep.agree == 3 and rep.xml is None
    assert any("moved -1 octave" in x.get("octave_sign", "") for x in rep.clef_choices)
    # a page whose bars differ in one place: the vote still sees the other bars as alike
    h2 = score([[tenor(4)[0], bar([("G4", Q), ("A4", Q), ("B4", Q)]), tenor(4)[2]]])
    rep = vote.vote_page(c, h2)
    assert rep.skipped == [] and rep.agree == 2


def test_a_clef_label_without_pitch_evidence_is_reported_and_nothing_is_touched():
    # old-clef incipit pages: copista labels the staff C1 but its pitches are the ones read under the treble clef the music is printed in;
    # homr says G and gets the same pitches; the image shows G.  The engines already agree on every pitch, so re-reading would show
    # nothing: the notes stay, the label stays (later steps read it), the staff is reported.
    c = score([[bar(C4), bar(C4), bar(C4)]]).replace(b"<sign>G</sign><line>2</line>", b"<sign>C</sign><line>1</line>")
    h = score([[bar(C4), bar(C4), bar(C4)]])
    rep = vote.vote_page(c, h, glyphs={0: ("G2", 0.85, 0.4)})
    e = rep.clef_choices[0]
    assert e["chosen"] == ["G", 2] and e["pitches_moved"] == [] and e["label_differs"] == ["copista"]
    assert rep.xml is None and rep.agree == 3


def test_the_image_alone_never_moves_a_pitch():
    # both engines say C3 and agree on every note; the image says G2: nothing is changed, the staff is reported
    both = score([[bar(C4), bar(C4)]]).replace(b"<sign>G</sign><line>2</line>", b"<sign>C</sign><line>3</line>")
    rep = vote.vote_page(both, both, glyphs={0: ("G2", 0.9, 0.5)})
    assert rep.clef_choices[0]["pitches_moved"] == [] and rep.clef_choices[0]["label_differs"] == ["copista", "homr"]
    assert rep.xml is None and rep.agree == 2
