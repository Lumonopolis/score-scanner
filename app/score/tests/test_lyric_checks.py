"""Known-answer tests of the lyric line checks: dictionary, hyphenation, notes, agreement, repair, hiding."""
import cv2
import numpy as np
import pytest
from lxml import etree

from scorescan import lyrics as L, musicxml as mx
from synth import make_page, make_xml


def hyp(text, source="t", lang="", conf=90.0):
    """"Amaz- ing grace" -> Hyp; a trailing dash marks a hyphenated syllable."""
    syl = []
    for tok in text.split():
        syl.append((tok.rstrip("-"), tok.endswith("-")))
    return L.Hyp(syl, source, lang, conf)


G2 = L.Gate(min_agree=2, min_hyphen=0.0)  # unit tests state the gate they test; the shipped default is calibrated on the benchmark


def test_wordlists_know_words_of_each_language():
    assert L.word_known("amazing", "eng") and not L.word_known("amazlng", "eng")
    assert L.word_known("Gloria", "lat") and L.word_known("Dominum", "lat")
    assert L.word_known("heilige", "deu") and L.word_known("Kinderlein", "deu")  # diminutive of a known noun
    assert L.word_known("l'heure", "fra") and L.word_known("peut-être", "fra")
    assert not L.word_known("heilige", "eng")


def test_hyphenation_agreement_with_pyphen_patterns():
    assert L.hyphenation_agreement([["won", "drous"]], "eng") == 1.0
    assert L.hyphenation_agreement([["wond", "rous"]], "eng") == 0.0  # pyphen: won-drous
    assert L.hyphenation_agreement([["Kin", "der", "lein"]], "deu") == 1.0
    assert L.hyphenation_agreement([["single"]], "eng") == 1.0  # no break, nothing to disagree about


def test_syllables_need_a_vowel():
    assert L.syllables_ok([("won", True), ("drous", False)]) == 1.0
    assert L.syllables_ok([("wn", True), ("drs", False)]) == 0.0


def test_fits_budget():
    assert L.fits_budget(8, 8, 8, 0.0) is True
    assert L.fits_budget(9, 8, 8, 0.2) is False        # more syllables than notes: always wrong
    assert L.fits_budget(5, 10, 10, 0.2) is False      # far fewer than the notes need
    assert L.fits_budget(8, 10, 10, 0.2) is True       # within the slack
    assert L.fits_budget(5, None, None, 0.2) is None   # no notes known


def test_note_budget_ties_and_slurs():
    xml = ('<score-partwise><part id="P1"><measure number="1"><attributes><divisions>1</divisions></attributes>'
           '<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><tie type="start"/></note>'
           '<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><tie type="stop"/></note>'
           '<note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><notations><slur type="start" number="1"/></notations></note>'
           '<note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><notations><slur type="stop" number="1"/></notations></note>'
           '<note><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration></note>'
           '</measure></part></score-partwise>')
    root = etree.fromstring(xml)
    # 5 notes, the tie continuation cannot take a syllable (4), the slurred second note is a melisma (3)
    assert L.note_budget(root.find("part").findall("measure")) == (4, 3)


def test_decide_shows_agreeing_dictionary_line():
    hs = [hyp("A- maz- ing grace how sweet the sound", s, "eng") for s in "abc"]
    d = L.decide_line(hs, n_attach=8, n_min=8, gate=G2)
    assert d.shown and d.agree == 3 and d.features["lang"] == "eng"
    assert [t for t, _ in d.hyp.syl][:3] == ["A", "maz", "ing"]


def test_decide_hides_with_reason():
    good = "A- maz- ing grace how sweet the sound"
    assert "agree" in L.decide_line([hyp(good, "a", "eng")], 8, 8, G2).reason           # one reading only
    bad = [hyp("A- maz- ing grace how swcet the sound", s, "eng") for s in "ab"]
    assert "not in the" in L.decide_line(bad, 8, 8, G2, repair=False).reason            # misread word not in the dictionary
    two = [hyp(good, s, "eng") for s in "ab"]
    assert "do not fit the notes" in L.decide_line(two, 6, 6, G2).reason                # 8 syllables, 6 notes
    assert "do not fit the notes" in L.decide_line(two, 12, 12, G2).reason              # 8 syllables, 12 notes need one
    assert L.decide_line([hyp("a b", s) for s in "ab"], None, None, G2).reason == "only 2 syllables"
    assert L.decide_line([], None, None).reason == "no text read"


def test_single_letter_misread_is_repaired_by_the_dictionary():
    hs = [hyp("A- maz- lng grace how sweet the sound", s, "eng") for s in "ab"]
    d = L.decide_line(hs, 8, 8, G2)
    assert d.shown and [t for t, _ in d.hyp.syl][2] == "ing" and d.hyp.source.endswith("+repair")


def test_hyphen_vote_follows_the_majority():
    hs = [hyp("A- maz- ing grace how sweet the sound", "a", "eng"), hyp("A maz- ing grace how sweet the sound", "b", "eng"),
          hyp("A- maz- ing grace how sweet the sound", "c", "eng")]
    d = L.decide_line(hs, 8, 8, G2)
    assert d.hyp.syl[0][1] is True and d.hyp.syl[1][1] is True


def test_garbage_line_on_a_page_is_hidden_not_shown_wrong():
    """Words that are in no dictionary: the reader reports a hidden line and attaches nothing."""
    rows = [("xqzk", 140), ("vwjp", 230), ("zzkq", 320), ("qxvw", 450), ("kjzq", 540), ("wvxq", 620), ("pqzk", 750), ("jxqv", 840)]
    img = make_page(rows, [100, 400, 700, 1000], [[150, 230, 320], [450, 540, 620], [750, 840, 920]])
    root = mx.parse(make_xml([["C", "D", "E"], ["F", "G", "A"], ["B", "C", "D"]]))
    rep = L.attach_lyrics(root, img, "eng")
    assert rep.status == "ok" and rep.syllables_attached == 0
    assert not root.findall(".//lyric")
    assert rep.lines_hidden == rep.lines_read >= 0


def test_read_candidates_vowel_free_noise_is_not_a_line():
    assert not L.plausible_line([{"text": t, "hyphen_after": False} for t in ["j", "f", "r", "x"]])


def test_overflow_in_a_measure_hides_the_verse():
    root = mx.parse(make_xml([["C", "D"], ["F", "G"]]))
    part = root.findall("part")[0]
    sy = [L.Syllable("a", 150), L.Syllable("b", 200), L.Syllable("c", 250), L.Syllable("d", 650)]
    rep = L.LyricReport()
    L._attach_system(part, 0, [100, 400, 700], sy, 12.0, "eng", rep, True, True, hide_overflow=True, ctx=(0, "P1"))
    assert rep.syllables_attached == 0 and not root.findall(".//lyric") and rep.lines_hidden == 1


def test_resplit_when_the_notes_demand_exactly_that_many_syllables():
    h = L.Hyp([("Domine", False), ("Deus", False)], "t", "lat")
    out = L.resplit_to_notes(h, "lat", 5, 5)
    assert [t for t, _ in out.syl] == ["Do", "mi", "ne", "De", "us"] and out.source.endswith("+resplit")
    assert [f for _, f in out.syl] == [True, True, False, True, False]
    assert L.resplit_to_notes(h, "lat", 4, 4) is h      # 3 extra syllables available, 2 needed: ambiguous, not guessed
    assert L.resplit_to_notes(h, "lat", 2, 2) is h      # nothing missing


def test_neural_reading_without_hyphens_confirms_the_words():
    good = "A- maz- ing grace how sweet the sound"
    tess = hyp(good, "tess", "eng")
    neural = L.Hyp([(w, False) for w in "Amazing grace how sweet the sound".split()], "paddle", "", 100.0, text_only=True)
    d = L.decide_line([tess, neural], 8, 8, G2)
    assert d.shown and d.agree == 2 and d.hyp.source == "tess"   # the neural reading never wins, it only agrees
    assert not L.decide_line([tess], 8, 8, G2).shown


def test_confusable_letter_repair_only_for_ocr_style_confusions():
    ok = L.repair_hyp(L.Hyp([("qlad", False)], "t", "eng"), "eng")
    assert ok.syl[0][0] == "glad"                          # q/g is an OCR confusion, and "glad" is the one candidate
    other = L.repair_hyp(L.Hyp([("blad", False)], "t", "eng"), "eng")
    assert other.syl[0][0] == "blad"                       # blad -> glad/clad/bald? no confusable pair: left alone


# ---- the second stage of the gate runs after the page is shown (extend=False), and the layout evidence is not the gate

def _linefake(monkeypatch, text="Hail Je- su"):
    calls = []
    monkeypatch.setattr(L, "tess_hypotheses", lambda *a, **k: calls.append(k.get("stage")) or [hyp("Hail Je- su", "stage2", "eng")])
    gray = np.zeros((40, 200), np.uint8)
    return L.LineRead(20.0, [hyp("Hail Je su", "strip", "eng")], 10.0, gray, 0.0, 0.0), calls


def test_decide_without_extension_defers_the_second_stage_and_with_it_runs_it(monkeypatch):
    # a line whose first readings do not pass (one reading only; the gate wants two that agree)
    g = L.Gate(min_agree=2, min_hyphen=0.0)
    line, calls = _linefake(monkeypatch)
    d = line.decide(None, None, g, extend=False)
    assert not d.shown and line.deferred and not line.extended and calls == []          # nothing slow ran
    d2 = line.decide(None, None, g, extend=True)
    assert calls == [2] and line.extended and not line.deferred and d2.shown               # the later pass reads again and shows it


def test_reader_defers_only_when_asked_and_reports_it(monkeypatch):
    """Deferral belongs to the Tesseract reader (the second stage adds readings); the trained reader's scored gate has nothing to add."""
    monkeypatch.setenv(L.READER_ENV, "tesseract")
    L.reset_trained_reader()
    page = make_page([("Sing", 140), ("-", 222), ("en", 240), ("wir", 440), ("heu", 530), ("-", 590), ("te", 610), ("al", 740), ("le", 830), ("sehr", 905)],
                     [100, 400, 700, 1000], [[150, 230, 320], [450, 540, 620], [750, 840, 920]])
    rd = L.PageReader(page, 1, "eng")
    rd.extend = False
    assert not any(rd.lines(0, 0, budget=(3, 3)))      # ten syllables cannot sit under three notes: hidden on the first readings
    assert rd.deferred                                  # ... and the second stage has not run yet
    rd.extend = True
    rd.lines(0, 0, budget=(3, 3))
    assert not rd.deferred and all(c.extended for c in rd.candidates(0, 0))
    L.reset_trained_reader()


def test_trained_reader_hides_without_a_second_stage():
    page = make_page([("Sing", 140), ("-", 222), ("en", 240), ("wir", 440), ("heu", 530), ("-", 590), ("te", 610), ("al", 740), ("le", 830), ("sehr", 905)],
                     [100, 400, 700, 1000], [[150, 230, 320], [450, 540, 620], [750, 840, 920]])
    L.reset_trained_reader()
    rd = L.PageReader(page, 1, "eng")
    rd.extend = False
    decs = rd.decisions(0, 0, budget=(3, 3))
    assert decs and not any(d.shown for d in decs) and not rd.deferred
    assert all(d.reason for d in decs)


def test_layout_evidence_counts_a_line_the_gate_hides():
    """Regression: has_lyrics used the show/hide decision, so a hidden line meant 'no lyrics under the staff', the layout fell
    back to 'generic' and the lyrics of the whole page were skipped."""
    page = make_page([("Sing", 140), ("-", 222), ("en", 240), ("wir", 440), ("heu", 530), ("-", 590), ("te", 610), ("al", 740), ("le", 830), ("sehr", 905)],
                     [100, 400, 700, 1000], [[150, 230, 320], [450, 540, 620], [750, 840, 920]])
    rd = L.PageReader(page, 1, "eng")
    assert not any(rd.lines(0, 0, budget=(3, 3))), "the test needs a line the gate hides"
    assert rd.has_lyrics(0)
    blank = L.PageReader(make_page([], [100, 400, 700, 1000], [[150, 230, 320], [450, 540, 620], [750, 840, 920]]), 1, "eng")
    assert not blank.has_lyrics(0)
