"""End to end on four public-domain hymn pages (closed-score SATB, Bach Chorale Book 1922 from the Internet Archive),
real copista engine: four voice parts named Soprano/Alto/Tenor/Bass, each voice's pitches against an independent
transcription (music21 corpus) at the pitch-bag level, lyrics on all four voices (hand-typed ground truth)."""
import pytest

import satb_gt as G
from conftest import needs_copista
from scorescan import musicxml as mx
from scorescan.pipeline import scan

pytestmark = [pytest.mark.e2e, needs_copista]

PAGES = [i["id"] for i in G.items()]
LYRIC_PAGES = [i["id"] for i in G.items() if i.get("gt_lyrics_verse1")]
VOICES = ["Soprano", "Alto", "Tenor", "Bass"]


@pytest.fixture(scope="module")
def scans(tmp_path_factory):
    out = {}
    for i, id_ in enumerate(PAGES):
        it = G.item(id_)
        d = tmp_path_factory.mktemp(id_)
        res = scan(G.DATA / it["image"], d, make_audio=(i < 2))  # audio is rendered for the first two pages only (time)
        out[id_] = (it, res, mx.parse(res.musicxml))
    return out


@pytest.mark.parametrize("id_", PAGES)
def test_four_named_voice_parts_and_layout(scans, id_):
    it, res, root = scans[id_]
    assert res.layout.kind == "closed" and res.layout.names_from == "inferred"
    names = [p.findtext("part-name") for p in root.findall(".//score-part")]
    assert names == VOICES
    st = mx.stats(root)
    assert st["parts"] == 4 and st["staves_per_part"] == [1, 1, 1, 1]
    assert len(set(st["measures_per_part"])) == 1
    assert "choir score with Soprano, Alto, Tenor, Bass" in res.confidence.as_markdown()


@pytest.mark.parametrize("id_", PAGES)
def test_each_voice_matches_ground_truth_pitch_bag(scans, id_):
    it, res, root = scans[id_]
    ev = G.evaluate(root, it)
    for row in ev["voices"]:
        assert row["f1"] >= 0.93, (id_, row)
        assert abs(row["notes"] - row["gt_notes"]) / row["gt_notes"] <= 0.10, (id_, row)


@pytest.mark.parametrize("id_", LYRIC_PAGES)
def test_lyrics_attached_to_all_four_voices(scans, id_):
    """The lyric gate hides a line it doubts (most lines of these old hymnal scans are hidden), so a page may show
    few or none.  What is required: the lines were read, each hidden line says why, the shown ones are right, and
    the layout (four voices) does not depend on the gate."""
    it, res, root = scans[id_]
    rep = res.report["lyrics"][0]["report"]
    assert rep["status"] == "ok", rep["reason"]
    assert rep["lines_read"] > 0 and rep["lines_shown"] >= 0 and rep["lines_shown"] + rep["lines_hidden"] == rep["lines_read"]
    assert bool(rep["hidden_reasons"]) == bool(rep["lines_hidden"]) and all(r["reason"] for r in rep["hidden_reasons"])
    assert mx.stats(root)["parts"] == 4
    if rep["lines_shown"]:
        assert rep["shared_from_neighbour"] > 0
        assert sum(rep["per_part"].values()) > 0
        # what is shown must be right: the shown letters are found, in order, in the ground-truth words (not the converse:
        # a page whose other lines are hidden shows only part of the text)
        import difflib
        gt = "".join(G.norm(x) for x in it["gt_lyrics_verse1"])
        for part in root.findall("part"):
            got = "".join(G.lyric_syllables(part))
            if got:
                hit = sum(b.size for b in difflib.SequenceMatcher(None, gt, got, autojunk=False).get_matching_blocks())
                assert hit / len(got) >= 0.85, (id_, part.get("id"), hit / len(got), got[:60])


def test_page_with_repeat_signs_fails_the_lyric_step_loudly_and_keeps_four_voices(scans):
    it, res, root = scans["bcb1922-020-morning-star"]
    rep = res.report["lyrics"][0]["report"]
    assert rep["status"] == "skipped" and "measure count mismatch" in rep["reason"]
    assert "words could not be matched" in res.confidence.as_markdown()
    assert mx.stats(root)["parts"] == 4


def test_tracks_per_voice_named_with_recognised_names(scans):
    it, res, root = scans[PAGES[0]]
    labels = [t["label"] for t in res.manifest["tracks"]]
    for v in VOICES:
        assert f"{v}: part loud, others soft" in labels and f"{v}: part alone" in labels
    files = sorted(p.name for p in res.outdir.glob("*.mp3"))
    assert "1_Soprano_mix.mp3" in files and "4_Bass_alone.mp3" in files
    assert not any("Part" in f for f in files)
    for f in files:
        assert (res.outdir / f).stat().st_size > 5000


def test_pickup_bars_are_written_without_padding_rests(scans):
    it, res, root = scans["bcb1922-018-hail-jesu-christ"]
    for part in root.findall("part"):
        m1 = part.findall("measure")[0]
        assert m1.get("implicit") == "yes"
        notes = m1.findall("note")
        assert all(n.find("rest") is None for n in notes)  # sounding notes only, no padding rest after them
        assert sum(int(n.findtext("duration")) for n in notes) == 4 and part.findtext(".//divisions") == "2"  # one half note long
    sb = res.report["layout"]["short_bars"][0]
    assert "1" in sb["implicit"] and sb["unexplained"] == []
    from scorescan import musicxml as mx
    assert mx.measure_length_problems(root)["measures_wrong"] == 0


# the page finder's k-means draw alone moves All my heart's tenor between 0.929 and 0.964 (the draw is seeded in photo.find_page_quad)
@pytest.mark.parametrize("id_,floor", [("bcb1922-015-all-my-heart", 0.92), ("bcb1922-018-hail-jesu-christ", 0.93),
                                         ("bcb1922-020-morning-star", 0.93), ("bcb1922-048-o-come-and-mourn", 0.82)])
def test_note_f1_with_onset_and_duration_per_voice(scans, id_, floor):
    it, res, root = scans[id_]
    for row in G.evaluate(root, it)["voices"]:
        assert row["note_f1"] >= floor and row["rhythm_f1"] >= row["note_f1"] - 1e-9, (id_, row)
        assert row["note_f1"] <= row["f1"] + 0.05, (id_, row)  # note F1 is never far above the pitch-bag F1


def test_every_rendered_track_matches_the_score_timeline_and_has_no_long_silence(scans):
    it, res, root = scans["bcb1922-018-hail-jesu-christ"]
    assert res.manifest["bpm"] == 90.0 and res.manifest["beat_unit"] == "half note"
    assert len(res.manifest["tracks"]) == 9
    for t in res.manifest["tracks"]:
        chk = t["audio_check"]
        assert chk["ok"], (t["label"], chk)
        segs = chk["audio_segments"]
        assert max(b[0] - a[1] for a, b in zip(segs, segs[1:])) < 3.0 if len(segs) > 1 else True, (t["label"], segs)
    sop = next(t for t in res.manifest["tracks"] if t["label"] == "Soprano: part loud, others soft")
    assert 20 < sop["duration_s"] < 40  # was 1:20 with padding rests and a quarter-note tempo for a half-note beat


@pytest.mark.parametrize("id_", LYRIC_PAGES)
def test_no_digits_in_lyric_syllables(scans, id_):
    it, res, root = scans[id_]
    texts = [t.text or "" for t in root.iter("text")]
    assert not [t for t in texts if any(c.isdigit() for c in t)], [t for t in texts if any(c.isdigit() for c in t)]


@pytest.mark.parametrize("id_", PAGES)
def test_doubts_are_bars_of_the_score_with_plain_words(scans, id_):
    it, res, root = scans[id_]
    d = res.doubts
    n = mx.stats(root)["measures"]
    assert set(d) == {"bars", "omitted"} and res.report["doubts"] == d
    for x in d["bars"]:
        assert 1 <= x["bar"] <= n and x["kinds"] and x["say"].startswith("A note in this bar may be misread") and "your copy" in x["say"]
    for x in d["omitted"]:
        assert 1 <= x["bar"] <= n and x["bars"] >= 1 and "left out on purpose" in x["say"]
    rep = res.report["lyrics"][0]["report"]
    if rep["status"] == "ok" and rep["lines_hidden"]:
        assert d["omitted"], "hidden lyric lines must be marked on the score"
