"""Pickups / short bars, the bar repair step, the audio-vs-score check, the rhythm metrics and the lyric digit filter:
constructed scores with known answers (no OMR engine needed)."""
from fractions import Fraction

import numpy as np
import pytest
from lxml import etree

from scorescan import audiocheck, lyrics as L, rhythm, rhythm_eval as RE, tracks

D = 2  # divisions per quarter in the constructed scores


def raw_xml(measures, beats=4, beat_type=4):
    """One part, one staff; a measure = list of voices; a voice = list of (step | None for a rest, divisions)."""
    root = etree.Element("score-partwise", version="3.1")
    pl = etree.SubElement(root, "part-list")
    sp = etree.SubElement(pl, "score-part", id="P1")
    etree.SubElement(sp, "part-name").text = "Choir"
    part = etree.SubElement(root, "part", id="P1")
    for mi, voices in enumerate(measures, start=1):
        m = etree.SubElement(part, "measure", number=str(mi))
        if mi == 1:
            a = etree.SubElement(m, "attributes")
            etree.SubElement(a, "divisions").text = str(D)
            t = etree.SubElement(a, "time")
            etree.SubElement(t, "beats").text = str(beats)
            etree.SubElement(t, "beat-type").text = str(beat_type)
        for vi, voice in enumerate(voices, start=1):
            if vi > 1:
                bk = etree.SubElement(m, "backup")
                etree.SubElement(bk, "duration").text = str(sum(d for _, d in voices[vi - 2]))
            for step, dur in voice:
                n = etree.SubElement(m, "note")
                if step is None:
                    etree.SubElement(n, "rest")
                else:
                    p = etree.SubElement(n, "pitch")
                    etree.SubElement(p, "step").text = step
                    etree.SubElement(p, "octave").text = "4"
                etree.SubElement(n, "duration").text = str(dur)
                etree.SubElement(n, "voice").text = str(vi)
    return root


def lens(root):
    out = []
    for m in root.find("part").findall("measure"):
        ss = rhythm.read_streams(m)
        out.append({k: s.end for k, s in ss.items()})
    return out


def has_rest(m):
    return any(n.find("rest") is not None for n in m.findall("note"))


Q = D  # a quarter note in divisions

# ---- pickups -----------------------------------------------------------------------------------------------------


def hymn_with_pickup():
    full = [[("C", Q)] * 4, [("E", Q)] * 4]
    pick = [[("G", Q), (None, 3 * Q)], [("E", Q)]]  # soprano padded with a rest, alto not: the engine's signature
    last = [[("C", 3 * Q)], [("E", 3 * Q)]]
    return [pick, full, full, last]


def test_pickup_rest_removed_and_bar_marked_implicit():
    root = raw_xml(hymn_with_pickup())
    rep = rhythm.fix_short_bars(root)
    ms = root.find("part").findall("measure")
    assert ms[0].get("implicit") == "yes" and ms[3].get("implicit") == "yes"
    assert not has_rest(ms[0])  # the padding rest is gone
    assert lens(root)[0] == {(1, 1): Q, (1, 2): Q}  # backups rewritten: both voices one quarter long
    assert rep.trimmed[0]["measure"] == "1" and rep.trimmed[0]["basis"] == "complement"
    assert lens(root)[1] == {(1, 1): 4 * Q, (1, 2): 4 * Q}  # full bars untouched
    assert ms[1].get("implicit") is None


def test_pickup_notes_keep_their_durations_and_positions():
    root = raw_xml(hymn_with_pickup())
    rhythm.fix_short_bars(root)
    m = root.find("part").findall("measure")[0]
    notes = [(n.findtext("pitch/step"), n.findtext("duration"), n.findtext("voice")) for n in m.findall("note")]
    assert notes == [("G", str(Q), "1"), ("E", str(Q), "2")]


def test_no_evidence_no_change_when_every_voice_is_padded():
    # both voices carry a rest to the full bar: could be a real rest; nothing says the bar is short
    m1 = [[("G", Q), (None, 3 * Q)], [("E", Q), (None, 3 * Q)]]
    root = raw_xml([m1] + hymn_with_pickup()[1:3])
    before = etree.tostring(root)
    rep = rhythm.fix_short_bars(root)
    assert etree.tostring(root) == before and not rep.trimmed and not rep.implicit


def test_genuine_rest_in_one_voice_while_the_other_sings_is_kept():
    bar = [[("C", 2 * Q), (None, 2 * Q)], [("E", 2 * Q), ("G", 2 * Q)]]
    root = raw_xml([bar, bar])
    rep = rhythm.fix_short_bars(root)
    assert not rep.trimmed and not rep.implicit
    assert has_rest(root.find("part").findall("measure")[0])


def test_short_bar_without_complement_is_left_alone():
    full = [[("C", Q)] * 4]
    root = raw_xml([full, [[("C", Q), ("D", Q), (None, 2 * Q)], [("E", Q)]], full])
    rep = rhythm.fix_short_bars(root)
    assert not rep.trimmed and rep.unexplained == ["2"]
    assert root.find("part").findall("measure")[1].get("implicit") is None


def test_short_bars_without_padding_rests_are_marked_implicit_when_complemented():
    # a bar a fermata cuts short (3 beats) followed by its pickup (1 beat), neither padded
    full = [[("C", Q)] * 4]
    root = raw_xml([full, [[("C", 3 * Q)]], [[("G", Q)]], full])
    rep = rhythm.fix_short_bars(root)
    assert [m.get("implicit") for m in root.find("part").findall("measure")] == [None, "yes", "yes", None]
    assert not rep.trimmed


def test_bar_length_check_accepts_implicit_bars_only():
    from scorescan import musicxml as mx
    root = raw_xml(hymn_with_pickup())
    rhythm.fix_short_bars(root)
    assert mx.measure_length_problems(root)["measures_wrong"] == 0
    root2 = raw_xml([[[("C", Q)] * 4], [[("C", 3 * Q)]], [[("C", Q)] * 4]])
    assert mx.measure_length_problems(root2)["measures_wrong"] == 1  # an unexplained short bar is still reported


def _mark_trailing_rests_hidden(root: etree._Element) -> None:
    """Mark every rest in ``root`` with ``print-object="no"``, matching copista's synthetic bar-fill rests."""
    for n in root.findall(".//note"):
        if n.find("rest") is not None:
            n.set("print-object", "no")


def test_hymnal_hidden_padding_rests_trimmed_across_all_line_pickups():
    """Closed-score 6/8 hymnal where every voice is chord-stemmed and copista pads every pickup/split bar with
    ``print-object="no"`` rests: all pickup and closing bars trim cleanly with zero audible gaps."""
    from scorescan import musicxml as mx
    # 6/8 with D=2 -> 1 eighth = 1 div, full bar = 6 divs; 2-line hymn: [1, 6, 5] + [1, 6, 5]
    pickup = [[("F", 1), (None, 5)], [("B", 1), (None, 5)]]
    full = [[("C", 2), ("D", 1), ("E", 2), ("F", 1)], [("A", 2), ("B", 1), ("C", 2), ("D", 1)]]
    close_padded = [[("G", 3), ("G", 2), (None, 1)], [("C", 3), ("C", 2), (None, 1)]]
    close_final = [[("G", 3), ("G", 2)], [("C", 3), ("C", 2)]]
    root = raw_xml([pickup, full, close_padded, pickup, full, close_final], beats=6, beat_type=8)
    _mark_trailing_rests_hidden(root)
    rep = rhythm.fix_short_bars(root)
    assert [t["measure"] for t in rep.trimmed] == ["1", "3", "4"]
    assert rep.implicit == ["1", "3", "4", "6"]
    assert rep.unexplained == []
    assert mx.measure_length_problems(root)["measures_wrong"] == 0
    for idx in (0, 2, 3, 5):
        assert not has_rest(root.find("part").findall("measure")[idx])
    ivs = audiocheck.xml_note_intervals(etree.tostring(root))[0]
    gaps = [b - a for (_, a), (b, _) in zip(ivs, ivs[1:]) if b - a > 0.05]
    assert gaps == []


def test_printed_rests_in_every_voice_not_trimmed_even_with_complement():
    """Real printed rests (no ``print-object="no"``) in every voice are never mistaken for pickup padding."""
    m1 = [[("G", Q), (None, 3 * Q)], [("E", Q), (None, 3 * Q)]]
    full = [[("C", Q)] * 4, [("E", Q)] * 4]
    last = [[("C", 3 * Q)], [("E", 3 * Q)]]
    root = raw_xml([m1, full, last])
    rep = rhythm.fix_short_bars(root)
    assert not rep.trimmed
    assert "1" not in rep.implicit
    assert has_rest(root.find("part").findall("measure")[0])


def test_hidden_padding_rest_without_complement_is_not_trimmed():
    """An interior bar padded with ``print-object="no"`` (e.g., a missed note) without a complement stays untouched."""
    full = [[("C", Q)] * 4, [("E", Q)] * 4]
    short = [[("C", 2 * Q), (None, 2 * Q)], [("E", 2 * Q), (None, 2 * Q)]]
    root = raw_xml([full, short, full])
    _mark_trailing_rests_hidden(root)
    rep = rhythm.fix_short_bars(root)
    assert not rep.trimmed and rep.unexplained == ["2"]
    assert root.find("part").findall("measure")[1].get("implicit") is None


def test_multi_hymn_page_double_bar_pairs_second_hymn_pickup_with_its_closing_bar():
    """A page holding the end of Hymn 1 (ending in a double bar) followed by Hymn 2 (opening pickup + closing bar)
    pairs Hymn 2's opening pickup with its own closing bar."""
    full = [[("C", 2), ("D", 1), ("E", 2), ("F", 1)], [("A", 2), ("B", 1), ("C", 2), ("D", 1)]]
    pickup = [[("F", 1), (None, 5)], [("B", 1), (None, 5)]]
    close_final = [[("G", 3), ("G", 2)], [("C", 3), ("C", 2)]]
    root = raw_xml([full, full, pickup, full, close_final], beats=6, beat_type=8)
    _mark_trailing_rests_hidden(root)
    ms = root.find("part").findall("measure")
    bl = etree.SubElement(ms[1], "barline", location="right")
    etree.SubElement(bl, "bar-style").text = "light-light"
    bl2 = etree.SubElement(ms[4], "barline", location="right")
    etree.SubElement(bl2, "bar-style").text = "light-heavy"
    rep = rhythm.fix_short_bars(root)
    assert [t["measure"] for t in rep.trimmed] == ["3"]
    assert rep.implicit == ["3", "5"]
    assert rep.unexplained == []
    assert not has_rest(ms[2])


# ---- repair of wrong bar sums ----------------------------------------------------------------------------------


def hymn_bar(soprano):
    # alto, tenor, bass: four quarters; the middle ones move together with the soprano in the right reading
    return [soprano, [("E", Q)] * 4, [("C", Q)] * 4, [("G", Q)] * 4]


def test_repair_missing_dot_in_homophonic_bar():
    # soprano reads quarter, quarter, quarter, quarter -> its second note lost a dot: dotted quarter, eighth, quarter, quarter
    bad = hymn_bar([("A", Q), ("B", Q), ("C", Q), ("D", Q - 1)])  # last note short by an eighth
    root = raw_xml([hymn_bar([("A", Q)] * 4), bad])
    rep = rhythm.repair_bars(root)
    assert len(rep.repaired) == 1 and rep.repaired[0]["measure"] == "2"
    assert lens(root)[1][(1, 1)] == 4 * Q
    last = root.find("part").findall("measure")[1].findall("note")[3]
    assert last.findtext("duration") == str(Q) and last.findtext("type") == "quarter"


def test_repair_shifted_onsets_extra_dot_is_removed():
    # soprano: dotted quarter + eighth + quarter + quarter would be right; the engine wrote a dotted second note
    bad = hymn_bar([("A", Q), ("B", Q + Q // 2), ("C", Q), ("D", Q)])  # 5 beats worth -> overfull by an eighth... 
    root = raw_xml([hymn_bar([("A", Q)] * 4), bad])
    rep = rhythm.repair_bars(root)
    assert [r["kind"] for r in rep.repaired] == ["remove dot"]
    s = lens(root)[1][(1, 1)]
    assert s == 4 * Q
    onsets = [o for o, _, k, _ in rhythm.read_streams(root.find("part").findall("measure")[1])[(1, 1)].events]
    assert onsets == [0, Q, 2 * Q, 3 * Q]


def test_repair_refuses_when_the_other_voices_do_not_move_together():
    # the other three voices have different rhythms: no homophonic evidence, nothing is changed
    bar = [[("A", Q), ("B", Q), ("C", Q), ("D", Q - 1)], [("E", 2 * Q), ("F", 2 * Q)], [("C", Q)] * 2 + [(None, 2 * Q)],
           [("G", 3 * Q), ("A", Q)]]
    root = raw_xml([bar])
    before = etree.tostring(root)
    rep = rhythm.repair_bars(root)
    assert etree.tostring(root) == before and not rep.repaired and rep.unrepaired


def test_repair_never_lengthens_a_rest_and_never_touches_good_bars():
    bad = hymn_bar([("A", Q), ("B", Q), (None, Q), ])  # three quarters, last a rest: the engine often omits rests
    root = raw_xml([hymn_bar([("A", Q)] * 4), bad])
    rep = rhythm.repair_bars(root)
    assert not rep.repaired
    assert lens(root)[0] == {(1, 1): 4 * Q, (1, 2): 4 * Q, (1, 3): 4 * Q, (1, 4): 4 * Q}


def test_repair_needs_a_unique_best_correction():
    # two equally good single edits (either of two identical quarter notes could take the missing eighth in an
    # all-agreeing texture): the step must not guess
    bad = hymn_bar([("A", Q - 1), ("B", Q), ("C", Q), ("D", Q)])
    root = raw_xml([hymn_bar([("A", Q)] * 4), bad])
    rep = rhythm.repair_bars(root)
    # the first note is the only one whose lengthening makes the later onsets agree: unique, so repaired
    assert len(rep.repaired) == 1 and rep.repaired[0]["kind"].startswith("lengthen")


def test_stream_sum_problems_lists_bad_streams():
    root = raw_xml([hymn_bar([("A", Q), ("B", Q), ("C", Q), ("D", Q - 1)])])
    assert rhythm.stream_sum_problems(root) == [("1", "part1.staff1.voice1")]


# ---- audio vs score timeline ------------------------------------------------------------------------------------


def two_bar_score_with_rest(beats=4):
    """Soprano: bar 1 sounds, bar 2 is a whole-bar rest, bar 3 sounds. 120 bpm."""
    root = raw_xml([[[("C", Q)] * 4], [[(None, 4 * Q)]], [[("D", Q)] * 4]])
    root.find(".//part-name").text = "Soprano"
    a = root.find("part/measure/attributes")
    d = etree.SubElement(root.find("part/measure"), "direction")
    etree.SubElement(d, "sound", tempo="120")
    for n in root.findall(".//note/pitch/octave"):
        n.text = "5"
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8")


def test_audio_check_passes_on_rendered_tracks_with_a_silent_bar(tmp_path):
    m = tracks.make_tracks(two_bar_score_with_rest(), tmp_path, count_in=True)
    assert m["tracks"] and all(t["audio_check"]["ok"] for t in m["tracks"])
    t = next(t for t in m["tracks"] if t["label"].endswith("part alone"))
    # count-in (2 s) + bar 1 (2 s) + silent bar (2 s) + bar 3 (2 s): the silent bar shows as a gap between two segments
    segs = t["audio_check"]["audio_segments"]
    assert len(segs) == 2 and segs[-1][1] > 7.5
    # the first note's reverb rings into the silent bar (4 to 6 s): 0.5 s with FluidSynth 2.3, 1.1 s with 2.6
    assert segs[0][1] <= 5.5 and abs(segs[1][0] - 6.0) < 0.15


def test_audio_check_fails_loudly_when_audio_and_score_disagree(tmp_path):
    m = tracks.make_tracks(two_bar_score_with_rest(), tmp_path, count_in=False)
    mp3 = tmp_path / next(t["mp3"] for t in m["tracks"] if t["label"].endswith("part alone"))
    good = [(0.0, 2.0), (4.0, 6.0)]
    assert audiocheck.check_file(mp3, good).ok
    # the score says the rest is a held note: audio is silent where the score sounds
    assert not audiocheck.check_file(mp3, [(0.0, 6.0)]).ok
    # the score says the second bar sounds at the start: audio sounds where the score is silent
    assert not audiocheck.check_file(mp3, [(0.0, 2.0)]).ok
    # a shifted timeline fails too
    assert not audiocheck.check_file(mp3, [(1.5, 3.5), (5.5, 7.5)]).ok


def test_make_tracks_raises_when_rendering_disagrees_with_the_score(tmp_path, monkeypatch):
    monkeypatch.setattr(tracks, "build_midi", lambda *a, **k: _shifted_midi(*a, **k), raising=True)
    with pytest.raises(tracks.TrackError, match="does not match the score's note timeline"):
        tracks.make_tracks(two_bar_score_with_rest(), tmp_path, count_in=False)


_real_build = tracks.build_midi


def _shifted_midi(model, spec, **kw):
    pm = _real_build(model, spec, **kw)
    for inst in pm.instruments:
        for n in inst.notes:  # drop the second half of the music: a rendering bug
            n.start += 3.0
            n.end += 3.0
    return pm


def test_xml_timeline_matches_implicit_bars():
    root = raw_xml(hymn_with_pickup())
    rhythm.fix_short_bars(root)
    ivs = audiocheck.xml_note_intervals(etree.tostring(root))
    assert ivs[0][0] == (0.0, 1.0) and min(a for a, b in ivs[0] if a > 0) == 1.0  # the full bar follows the one-beat pickup directly


# ---- rhythm metrics ------------------------------------------------------------------------------------------------


def score_part(measures):
    return RE.to_et(raw_xml(measures).find("part"))


def test_note_f1_pitch_and_rhythm_are_separate_and_typed():
    gt = score_part([[[("C", Q), ("D", Q), ("E", Q), ("F", Q)]], [[("G", 2 * Q), ("A", 2 * Q)]]])
    # measure 1: third note a half instead of a quarter (wrong duration) and the 4th note replaced by a rest;
    # measure 2: A is a wrong pitch (B) with the right rhythm
    pred = score_part([[[("C", Q), ("D", Q), ("E", 2 * Q)]], [[("G", 2 * Q), ("B", 2 * Q)]]])
    r = RE.evaluate_voice(gt, pred, transpose=0, scale=Fraction(1))
    assert r["errors_notes"] == {"wrong_duration": 1, "missing_note": 1, "wrong_pitch": 1}
    # exact matches: C, D, G (3 of 4 ground-truth notes, 3 of 5 predicted... counted by the benchmark code)
    assert r["note_f1"] == pytest.approx(2 * (3 / 5) * (3 / 6) / ((3 / 5) + (3 / 6)), abs=0.2)
    assert r["rhythm_f1"] > r["note_f1"]  # the wrong pitch costs note F1 but not rhythm F1
    assert r["measures_exact"] == 0


def test_extra_rest_is_a_rest_where_the_ground_truth_has_a_note():
    gt = score_part([[[("C", Q), ("D", Q), ("E", Q), ("F", Q)]]])
    pred = score_part([[[("C", Q), (None, Q), ("E", Q), ("F", Q)]]])
    r = RE.evaluate_voice(gt, pred, transpose=0, scale=Fraction(1))
    assert r["errors_notes"] == {"extra_rest": 1}


def test_transposition_and_scale_are_estimated():
    gt = score_part([[[("C", Q), ("D", Q), ("E", Q), ("F", Q)]]])
    # the same tune written with doubled note values (half notes in a 4/2 bar) and a whole tone higher
    pred = score_part([[[("D", 2 * Q), ("E", 2 * Q), ("F", 2 * Q), ("G", 2 * Q)]]])
    r = RE.evaluate_voice(gt, pred)
    assert r["scale"] == "1/2"


def test_canonical_merges_split_bars_identically_on_both_sides():
    whole = score_part([[[("C", Q)] * 4], [[("D", Q)] * 4]])
    split = score_part([[[("C", Q)] * 4], [[("D", Q), ("D", Q)]], [[("D", Q), ("D", Q)]]])
    r = RE.evaluate_voice(whole, split, transpose=0, scale=Fraction(1))
    assert r["note_f1"] == 1.0 and r["measures_exact"] == 2 and r["gt_measures"] == r["pred_measures"] == 2


# ---- lyrics: numbers are not syllables ---------------------------------------------------------------------------


@pytest.mark.parametrize("tok", ["1", "7", "2.", "(18)", "18", "8.7.8.8.4.", "1)"])
def test_verse_page_and_measure_numbers_are_not_syllables(tok):
    assert L.is_numeric_token(tok)


@pytest.mark.parametrize("tok", ["Hail", "a", "'neath", "e-", "-", "—"])
def test_words_and_connectors_are_not_numeric(tok):
    assert not L.is_numeric_token(tok)


def test_leading_verse_number_is_stripped_and_digit_tokens_never_become_syllables():
    assert L.strip_leading_number("2The") == "The" and L.strip_leading_number("1.Hail") == "Hail"
    assert L.strip_leading_number("Hail") == "Hail"
    sy = L.assemble([{"text": "8&d", "x": 10, "w": 10, "conf": 90, "hyphen_after": False},
                     {"text": "1", "x": 30, "w": 5, "conf": 90, "hyphen_after": False},
                     {"text": "for", "x": 50, "w": 20, "conf": 90, "hyphen_after": False}], verse=1)
    assert [s.text for s in sy] == ["for"]
