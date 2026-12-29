"""Choir layouts: voice splitting known answers, layout decisions, part names, lyric sharing on a drawn page."""
import pytest
from conftest import needs_drawn_text_ocr
from lxml import etree

import synth_choir as S
from scorescan import choir, layout, lyrics as L, musicxml as mx, names, pipeline, tracks


def measure_events(spec, staff=None):
    m = etree.Element("measure", number="1")
    S._fill(m, spec, staff)
    return choir.read_measure(m)


def split(spec):
    rep = choir.SplitReport()
    up, lo = choir.split_measure(measure_events(spec), rep, 1)
    pitch = lambda notes: [choir._midi(n.el) for n in notes]
    return pitch(up), pitch(lo), rep


M = S.midi

# ----------------------------------------------------------------------------- labels


@pytest.mark.parametrize("text,want", [
    ("Soprano.", ["Soprano"]), ("Alto", ["Alto"]), ("Tenor", ["Tenor"]), ("Bass.", ["Bass"]), ("BASS", ["Bass"]),
    ("S. A.", ["Soprano", "Alto"]), ("T B", ["Tenor", "Bass"]), ("SA", ["Soprano", "Alto"]), ("Sopran Alt", ["Soprano", "Alto"]),
    ("Tenor / Bass", ["Tenor", "Bass"]), ("Sopraano", ["Soprano"]), ("Allegro", []), ("Andante con moto", []),
    ("Hymn 12", []), ("", []), ("Moderato", [])])
def test_parse_label(text, want):
    assert choir.parse_label(text) == want


def test_keyboard_label():
    assert choir.is_keyboard_label("Piano") and choir.is_keyboard_label("Orgel") and not choir.is_keyboard_label("Tenor")

# ----------------------------------------------------------------------------- one staff, one measure


def test_two_voices_by_voice_number_and_stems():
    up, lo, rep = split({"v1": ["G4", "A4", "B4", "C5"], "v2": ["C4", "D4", "E4", "F4"]})
    assert up == [M(x) for x in ("G4", "A4", "B4", "C5")] and lo == [M(x) for x in ("C4", "D4", "E4", "F4")]
    assert rep.two_streams == 1 and rep.stem_decided == 1 and rep.unison_filled == 0


def test_voice_numbers_swapped_stems_decide():
    """Engine labelled the lower voice 1; the stems (up for the upper voice) still decide."""
    spec = {"v1": ["C4", "D4", "E4", "F4"], "v2": ["G4", "A4", "B4", "C5"]}
    up, lo, rep = split(spec)
    # stems say: voice 1 (low notes) up -> upper; voice 2 (high notes) down -> lower: stems win over pitch
    assert up == [M(x) for x in ("C4", "D4", "E4", "F4")] and rep.stem_decided == 1


def test_no_stems_pitch_decides():
    up, lo, rep = split({"v1": ["C4", "D4", "E4", "F4"], "v2": ["G4", "A4", "B4", "C5"], "stems": False})
    assert up == [M(x) for x in ("G4", "A4", "B4", "C5")] and rep.pitch_decided == 1 and rep.stem_decided == 0


def test_chords_on_shared_stem_split_top_and_bottom():
    up, lo, rep = split({"v1": ["G4", "A4", "B4", "C5"], "chord_lower": ["C4", "D4", "E4", "F4"]})
    assert up == [M(x) for x in ("G4", "A4", "B4", "C5")] and lo == [M(x) for x in ("C4", "D4", "E4", "F4")]
    assert rep.chord_split == 1 and rep.unison_filled == 0


def test_single_notes_without_second_voice_are_unison_and_counted():
    up, lo, rep = split({"v1": ["G4", "A4", "B4", "C5"]})
    assert up == lo == [M(x) for x in ("G4", "A4", "B4", "C5")]
    assert rep.unison_filled == 1 and rep.unison_measures == [1]


def test_rest_in_other_voice_is_a_rest_not_unison():
    up, lo, rep = split({"v1": ["G4", "A4", "B4", "C5"], "v2": [None, None, "E4", "F4"]})
    assert lo == [M("E4"), M("F4")] and len(up) == 4 and rep.unison_filled == 0


def test_chord_inside_two_voice_measure_with_free_lower_voice():
    """Shared stem on beat 1 only (lower voice silent then), separate voices after."""
    spec = {"v1": ["G4", "A4", "B4", "C5"], "chord_lower": ["C4", None, None, None], "v2": [None, "D4", "E4", "F4"]}
    up, lo, rep = split(spec)
    assert lo[0] == M("C4") and up[0] == M("G4") and lo[1:] == [M(x) for x in ("D4", "E4", "F4")]


def test_three_streams_merge_into_two_by_pitch():
    m = etree.Element("measure")
    S._fill(m, {"v1": ["G4"] * 4, "v2": ["C4"] * 4}, None)
    bk = etree.SubElement(m, "backup")
    etree.SubElement(bk, "duration").text = "4"
    for _ in range(4):
        S._note(m, "F4", voice=3, stem=None)
    rep = choir.SplitReport()
    up, lo = choir.split_measure(choir.read_measure(m), rep, 1)
    assert rep.merged_streams == 1
    assert [choir._midi(n.el) for n in up] == [M("G4")] * 4  # the middle stream (F4) joins the nearer voice
    assert [choir._midi(n.el) for n in lo] == [M("C4")] * 4


def test_same_voice_number_after_backup_is_a_parallel_stream():
    """An engine that numbers both voices 1 but separates them with <backup> is still read as two voices."""
    m = etree.Element("measure")
    for p in ("G4", "A4", "B4", "C5"):
        S._note(m, p, voice=1, stem="up")
    bk = etree.SubElement(m, "backup")
    etree.SubElement(bk, "duration").text = "4"
    for p in ("C4", "D4", "E4", "F4"):
        S._note(m, p, voice=1, stem="down")
    rep = choir.SplitReport()
    up, lo = choir.split_measure(choir.read_measure(m), rep, 1)
    assert [choir._midi(n.el) for n in up][0] == M("G4") and [choir._midi(n.el) for n in lo][0] == M("C4")
    assert rep.two_streams == 1

# ----------------------------------------------------------------------------- layout decisions


def full(name_clefs, polyphonic=True):
    parts = []
    for name, clef in name_clefs:
        meas = [{"v1": ["G4"] * 4, "v2": ["C4"] * 4} if polyphonic else {"v1": ["G4"] * 4}] * 2
        parts.append({"name": name, "clef": clef, "measures": meas})
    return S.score(parts)


def test_closed_satb_from_lyric_evidence_gets_names():
    root = full([(None, "G"), (None, "F")])
    lay = choir.decide(root, choir.Evidence(lyrics_under={0: True, 1: False}))
    assert lay.kind == "closed" and [v.name for v in lay.voices] == ["Soprano", "Alto", "Tenor", "Bass"]
    assert [v.role for v in lay.voices] == ["upper", "lower", "upper", "lower"]


def test_two_staves_without_lyrics_or_names_are_not_assumed_choir():
    lay = choir.decide(full([(None, "G"), (None, "F")]), choir.Evidence(lyrics_under={0: False, 1: False}))
    assert lay.kind == "generic" and any("not taken to be a choir" in n for n in lay.notes)
    lay = choir.decide(full([(None, "G"), (None, "F")]), choir.Evidence(lyrics_under={0: False, 1: False}), hint="closed")
    assert lay.kind == "closed"


def test_open_score_four_staves():
    root = full([(None, "G"), (None, "G"), (None, "G8"), (None, "F")], polyphonic=False)
    lay = choir.decide(root, choir.Evidence(lyrics_under={0: True, 1: True, 2: True, 3: True}))
    assert lay.kind == "open" and [v.name for v in lay.voices] == ["Soprano", "Alto", "Tenor", "Bass"]
    plan = choir.apply(root, lay)
    assert plan.names == ["Soprano", "Alto", "Tenor", "Bass"] and plan.kinds == ["voice"] * 4


def test_printed_names_override_inference():
    root = full([(None, "G"), (None, "G"), (None, "F")], polyphonic=False)
    ev = choir.Evidence(labels={0: ["Soprano"], 1: ["Tenor"], 2: ["Bass"]}, raw_labels={0: "Soprano.", 1: "Tenor.", 2: "Bass."})
    lay = choir.decide(root, ev)
    assert lay.kind == "open" and [v.name for v in lay.voices] == ["Soprano", "Tenor", "Bass"] and lay.names_from == "page"


def test_printed_sa_tb_labels_make_closed_score():
    root = full([(None, "G"), (None, "F")])
    ev = choir.Evidence(labels={0: ["Soprano", "Alto"], 1: ["Tenor", "Bass"]})
    lay = choir.decide(root, ev)
    assert lay.kind == "closed" and lay.names_from == "page"
    assert [v.name for v in lay.voices] == ["Soprano", "Alto", "Tenor", "Bass"]


def test_satb_closed_plus_piano_reduction_part():
    piano = {"name": "Piano", "clef": ["G", "F"], "staves": 2,
             "measures": [{"v1": ["C4"] * 4, "staff2": {"v1": ["C3"] * 4}}] * 2}
    root = S.score([{"name": None, "clef": "G", "measures": [{"v1": ["G4"] * 4, "v2": ["C4"] * 4}] * 2},
                    {"name": None, "clef": "F", "measures": [{"v1": ["G3"] * 4, "v2": ["C3"] * 4}] * 2}, piano])
    lay = choir.decide(root, choir.Evidence(lyrics_under={0: True}))
    assert lay.kind == "closed" and lay.accompaniment_slots == [2, 3]
    plan = choir.apply(root, lay)
    assert plan.names == ["Soprano", "Alto", "Tenor", "Bass", "Piano"]
    assert plan.kinds == ["voice"] * 4 + ["keyboard"] and plan.slots[-1] == [2, 3]
    m = tracks.load_score(mx.tostring(plan.root))
    assert [p.kind for p in m.parts] == ["voice"] * 4 + ["keyboard"]


def test_satb_closed_plus_two_separate_unlabelled_piano_staves_uses_clef_pattern():
    parts = [{"name": None, "clef": c, "measures": [{"v1": ["G4"] * 4, "v2": ["C4"] * 4}] * 2} for c in ("G", "F", "G", "F")]
    lay = choir.decide(S.score(parts), choir.Evidence(lyrics_under={0: True, 1: False, 2: False, 3: False}))
    assert lay.kind == "closed" and lay.accompaniment_slots == [2, 3] and len(lay.voices) == 4


def test_open_satb_plus_piano():
    parts = [{"name": None, "clef": c, "measures": [{"v1": ["G4"] * 4}] * 2} for c in ("G", "G", "G8", "F")]
    parts.append({"name": "Klavier", "clef": ["G", "F"], "staves": 2, "measures": [{"v1": ["C4"] * 4, "staff2": {"v1": ["C3"] * 4}}] * 2})
    lay = choir.decide(S.score(parts), choir.Evidence(lyrics_under={0: True, 1: True, 2: True, 3: True}))
    assert lay.kind == "open" and lay.accompaniment_slots == [4, 5]
    plan = choir.apply(S.score(parts), lay)
    assert plan.names == ["Soprano", "Alto", "Tenor", "Bass", "Klavier"]


def test_open_ttbb_plus_piano_with_joined_bass_staves():
    tt = {"name": None, "clef": ["G8", "G8"], "staves": 2,
          "measures": [{"v1": ["G3"] * 4, "staff2": {"v1": ["E3"] * 4}}] * 2}
    bb = {"name": None, "clef": ["F", "F"], "staves": 2,
          "measures": [{"v1": ["C3"] * 4, "staff2": {"v1": ["G2"] * 4}}] * 2}
    piano = {"name": "Piano", "clef": ["G", "F"], "staves": 2,
             "measures": [{"v1": ["C4"] * 4, "staff2": {"v1": ["C3"] * 4}}] * 2}
    lay = choir.decide(S.score([tt, bb, piano]), choir.Evidence(lyrics_under={0: True, 1: True, 2: False, 3: False}))
    assert lay.kind == "open" and len(lay.voices) == 4 and lay.accompaniment_slots == [4, 5]
    plan = choir.apply(S.score([tt, bb, piano]), lay)
    assert plan.names == ["Tenor 1", "Tenor 2", "Bass 1", "Bass 2", "Piano"]
    assert plan.kinds == ["voice"] * 4 + ["keyboard"]


def test_piano_vocal_lied_is_left_alone_and_named():
    voice = {"name": None, "clef": "G", "measures": [{"v1": ["G4"] * 4}] * 2}
    piano = {"name": None, "clef": ["G", "F"], "staves": 2, "measures": [{"v1": ["C4"] * 4, "staff2": {"v1": ["C3"] * 4}}] * 2}
    root = S.score([voice, piano])
    lay = choir.decide(root, choir.Evidence(lyrics_under={0: True, 1: False, 2: False}))
    plan = choir.apply(root, lay)
    assert lay.kind == "generic" and plan.names == ["Voice", "Piano"] and plan.kinds == ["voice", "keyboard"]
    assert len(plan.root.findall("part")) == 2


def test_merged_two_staff_part_with_lyrics_is_a_choir_pair():
    """An engine that joins the two hymn staves into one two-staff part: lyric evidence makes it a choir pair."""
    both = {"name": None, "clef": ["G", "F"], "staves": 2,
            "measures": [{"v1": ["G4"] * 4, "v2": ["C4"] * 4, "staff2": {"v1": ["G3"] * 4, "v2": ["C3"] * 4}}] * 2}
    root = S.score([both])
    lay = choir.decide(root, choir.Evidence(lyrics_under={0: True}))
    assert lay.kind == "closed"
    plan = choir.apply(root, lay)
    assert plan.names == ["Soprano", "Alto", "Tenor", "Bass"]
    got = [[choir._midi(n) for n in p.findall(".//note")][:2] for p in plan.root.findall("part")]
    assert got == [[M("G4")] * 2, [M("C4")] * 2, [M("G3")] * 2, [M("C3")] * 2]


def test_unknown_hint_is_an_error():
    with pytest.raises(ValueError, match="unknown layout hint"):
        choir.decide(full([(None, "G")]), hint="satb")

# ----------------------------------------------------------------------------- built parts


def test_apply_closed_builds_four_valid_single_voice_parts_with_rests_filled():
    spec = {"v1": ["G4", "A4", "B4", "C5"], "v2": [None, None, "E4", "F4"]}
    root = S.score([{"name": None, "clef": "G", "measures": [spec]}, {"name": None, "clef": "F", "measures": [{"v1": ["C3"] * 4, "v2": ["C2"] * 4}]}])
    plan = choir.apply(root, choir.decide(root, choir.Evidence(lyrics_under={0: True})))
    out = mx.parse(mx.tostring(plan.root))
    alto = out.findall("part")[1]
    notes = alto.findall(".//note")
    assert [n.find("rest") is not None for n in notes] == [True, False, False]  # one 2-beat rest, then E4, F4
    assert notes[0].findtext("duration") == "2"
    st = mx.stats(out)
    assert st["parts"] == 4 and st["measures"] == 1
    assert mx.measure_length_problems(out)["measures_wrong"] == 0


def test_tracks_are_named_by_voice_and_file_names_carry_the_names(tmp_path):
    root = full([(None, "G"), (None, "F")])
    plan = choir.apply(root, choir.decide(root, choir.Evidence(lyrics_under={0: True})))
    man = tracks.make_tracks(mx.tostring(plan.root), tmp_path, render_audio=False)
    labels = [t["label"] for t in man["tracks"]]
    assert any(l.startswith("Soprano:") for l in labels) and any(l.startswith("Bass:") for l in labels)
    files = sorted(p.name for p in tmp_path.glob("*.mid"))
    assert "1_Soprano_mix.mid" in files and "4_Bass_alone.mid" in files and not any("Part" in f for f in files)

# ----------------------------------------------------------------------------- drawn pages


BARS = [160, 560, 960, 1260]


def closed_score_xml():
    m1 = {"v1": ["G4", "A4", "B4", "C5"], "v2": ["C4", "D4", "E4", "F4"]}
    m2 = {"v1": ["B4", "A4", "G4", "F4"], "v2": ["E4", "D4", "C4", "B3"]}
    m3 = {"v1": ["E5", "D5", "C5", "B4"], "v2": ["C4", "C4", "C4", "C4"]}
    low = {"v1": ["E3", "F3", "G3", "A3"], "v2": ["C3", "D3", "E3", "F3"]}
    return S.score([{"name": None, "clef": "G", "measures": [m1, m2, m3]}, {"name": None, "clef": "F", "measures": [low] * 3}])


ROWS = [("God", 215), ("of", 300), ("all", 390), ("things", 470), ("Praise", 590), ("and", 700), ("glad", 790),
        ("thanks", 870), ("Sing", 975), ("to", 1060), ("him", 1115), ("now", 1190)]   # no two words touch (cv2 Hershey 0.9)


@needs_drawn_text_ocr
def test_one_lyric_line_between_staves_attaches_to_all_four_voices():
    """Real Tesseract on a drawn hymn-style system: the line under the treble staff goes to S and A (one staff) and, by
    sharing, to T and B."""
    img = S.closed_page(BARS, ROWS)
    root = closed_score_xml()
    ev = choir.Evidence(lyrics_under={0: True})
    lay = choir.decide(root, ev)
    plan = choir.apply(root, lay, ev)
    # the calibrated gate hides this drawn line (a hyphenation its patterns doubt); the test is about sharing, so the
    # tolerant gate that the lyric tests also use is given
    rep = L.attach_lyrics(plan.root, img, "eng", pipeline._lyric_plan(plan, lay), None, 2,
                          gate=L.Gate(budget_slack=0.2, min_hyphen=0.0, min_agree=2))
    assert rep.status == "ok", rep.reason
    per = [[ly.findtext("text") for ly in p.findall(".//lyric")] for p in plan.root.findall("part")]
    assert all(len(x) >= 9 for x in per), per
    assert per[0][:4] == per[1][:4] == per[2][:4] == per[3][:4] == ["God", "of", "all", "things"]
    assert rep.shared_from_neighbour >= 1


def test_an_engraved_capital_l_next_to_the_system_line_keeps_its_l():
    """The system line of a closed score runs through the lyric crop; the first syllable still keeps its capital L."""
    pytest.importorskip("playwright")
    pytest.importorskip("verovio")
    from pathlib import Path
    import barmap_render as R
    xml = R.load(Path(__file__).parent / "data" / "engrave" / "bcb1922-018-hail-jesu-christ.musicxml.gz").replace("<text>Hail</text>", "<text>Lord</text>", 1)
    lines = L.PageReader(R.render(xml)[0]["gray"], 2).candidates(0, 0)
    line = next(lr for lr in lines if any("Christ" in [s for s, _ in h.syl] for h in lr.hyps))
    assert float((line.gray[:, :8] < 128).mean(axis=0).max()) >= 0.85
    assert [h.syl[0][0] for h in line.hyps[:4]] == ["Lord"] * 4


@needs_drawn_text_ocr
def test_lyrics_still_attach_when_a_courtesy_signature_ends_the_system():
    import cv2
    img = S.closed_page(BARS, ROWS, width=1400)
    for i in range(2):
        S.draw_staff(img, 60 + i * (4 * S.SP + 110), BARS[-1], BARS[-1] + 80)
        cv2.putText(img, "3", (BARS[-1] + 30, 60 + i * (4 * S.SP + 110) + 2 * S.SP), cv2.FONT_HERSHEY_DUPLEX, 0.8, 0, 2)
    root = closed_score_xml()
    ev = choir.Evidence(lyrics_under={0: True})
    lay = choir.decide(root, ev)
    plan = choir.apply(root, lay, ev)
    rep = L.attach_lyrics(plan.root, img, "eng", pipeline._lyric_plan(plan, lay), None, 2,
                          gate=L.Gate(budget_slack=0.2, min_hyphen=0.0, min_agree=2))
    assert rep.status == "ok" and rep.image_measures == rep.xml_measures == 3, rep.reason
    assert [ly.findtext("text") for ly in plan.root.find("part").findall(".//lyric")][:4] == ["God", "of", "all", "things"]


def test_voice_names_in_the_left_margin_are_read_from_the_page():
    img = S.closed_page([260, 700, 1100, 1260], [], labels=["Soprano.", "Alto.", "Tenor.", "Bass."], staves=4)
    page = layout.analyze(img)
    labels, raw = names.read_labels(page, page.staves[:4])
    assert [labels.get(i) for i in range(4)] == [["Soprano"], ["Alto"], ["Tenor"], ["Bass"]], raw


def test_sa_tb_labels_in_the_margin_make_a_closed_score_with_page_names():
    img = S.closed_page([260, 700, 1100, 1260], [], labels=["S. A.", "T. B."], staves=2)
    page = layout.analyze(img)
    labels, raw = names.read_labels(page, page.staves[:2])
    assert labels.get(0) == ["Soprano", "Alto"] and labels.get(1) == ["Tenor", "Bass"], raw


def test_unreadable_margin_gives_no_names_not_wrong_names():
    img = S.closed_page(BARS, [], labels=None, staves=2)
    page = layout.analyze(img)
    labels, raw = names.read_labels(page, page.staves[:2])
    assert labels == {} and raw == {}


def test_a_courtesy_signature_after_the_last_barline_is_joined_to_the_last_bar():
    import cv2
    img = S.closed_page(BARS, [], width=1400)
    for i in range(2):
        S.draw_staff(img, 60 + i * (4 * S.SP + 110), BARS[-1], BARS[-1] + 80)   # staff lines run on past the last barline
        cv2.putText(img, "3", (BARS[-1] + 30, 60 + i * (4 * S.SP + 110) + 2 * S.SP), cv2.FONT_HERSHEY_DUPLEX, 0.8, 0, 2)
    page = layout.analyze(img)
    sys_ = layout.group_systems(page.staves, 2)[0]
    bars = layout.barlines_each(page.binary, sys_, sys_)
    assert len(bars) - 1 == 4                                                     # the courtesy stretch reads as a bar
    joined = layout.merge_courtesy_ends(page.binary, [sys_], [bars], [0, 1])[0]
    assert len(joined) - 1 == 3 and abs(joined[-2] - BARS[-2]) < 6 and joined[-1] > BARS[-1] + 60
    plain_page = layout.analyze(S.closed_page(BARS, [], width=1400))                # a system that ends on its barline keeps it
    plain_sys = layout.group_systems(plain_page.staves, 2)[0]
    plain = layout.barlines_each(plain_page.binary, plain_sys, plain_sys)
    assert layout.merge_courtesy_ends(plain_page.binary, [plain_sys], [plain], [0, 1])[0] == plain


def test_barlines_each_on_unjoined_staves_and_rejects_a_stem():
    import cv2
    img = S.closed_page(BARS, [])
    top = 60
    cv2.line(img, (400, top - 2), (400, top + 4 * S.SP + 2), 0, 2)  # a long stem on the treble staff only
    page = layout.analyze(img)
    sys_ = layout.group_systems(page.staves, 2)[0]
    bars = layout.barlines_each(page.binary, sys_, sys_)
    assert len(bars) - 1 == 3 and all(abs(a - b) < 6 for a, b in zip(bars, BARS))


def test_courtesy_signature_on_a_system_missing_a_voice_staff():
    import numpy as np
    binary = np.zeros((120, 200), dtype=np.uint8)
    system = [layout.Staff([10, 20, 30, 40, 50], 0, 199)]
    bars = [[0, 125, 199]]
    assert layout.merge_courtesy_ends(binary, [system], bars, [0, 1]) == [[0, 199]]
    binary[10:51, 197] = 255
    assert layout.merge_courtesy_ends(binary, [system], bars, [0, 1]) == bars
