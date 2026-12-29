import subprocess
import wave
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
from lxml import etree

from scorescan import tracks


def build_xml(parts, bpm=120, measures=4, piano=True, beats=4):
    """parts: [(name, step, octave)]: one whole-note-per-beat line of one pitch each, voices; optional piano."""
    root = etree.Element("score-partwise", version="3.1")
    pl = etree.SubElement(root, "part-list")
    allparts = [(n, s, o, False) for n, s, o in parts] + ([("Piano", "C", 3, True)] if piano else [])
    for i, (n, s, o, kb) in enumerate(allparts, start=1):
        sp = etree.SubElement(pl, "score-part", id=f"P{i}")
        etree.SubElement(sp, "part-name").text = n
    for i, (n, s, o, kb) in enumerate(allparts, start=1):
        part = etree.SubElement(root, "part", id=f"P{i}")
        for mi in range(1, measures + 1):
            m = etree.SubElement(part, "measure", number=str(mi))
            if mi == 1:
                a = etree.SubElement(m, "attributes")
                etree.SubElement(a, "divisions").text = "1"
                t = etree.SubElement(a, "time")
                etree.SubElement(t, "beats").text = str(beats)
                etree.SubElement(t, "beat-type").text = "4"
                if kb:
                    etree.SubElement(a, "staves").text = "2"
                d = etree.SubElement(m, "direction")
                etree.SubElement(d, "sound", tempo=str(bpm))
            for _ in range(beats):
                nt = etree.SubElement(m, "note")
                p = etree.SubElement(nt, "pitch")
                etree.SubElement(p, "step").text = s
                etree.SubElement(p, "octave").text = str(o)
                etree.SubElement(nt, "duration").text = "1"
                etree.SubElement(nt, "voice").text = "1"
                etree.SubElement(nt, "type").text = "quarter"
                if kb:
                    etree.SubElement(nt, "staff").text = "1"
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8")


SATB = [("Soprano", "C", 5), ("Alto", "G", 4), ("Tenor", "E", 3)]


def decode(mp3: Path):
    wav = mp3.with_suffix(".test.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-ac", "2", "-ar", "22050", str(wav)], check=True)
    with wave.open(str(wav)) as w:
        n, ch = w.getnframes(), w.getnchannels()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch).astype(float) / 32768
        return x, w.getframerate()


def band_power(x, sr, f0, width=12):
    """Power near f0 (Hz) of each channel."""
    sp = np.abs(np.fft.rfft(x, axis=0)) ** 2
    fr = np.fft.rfftfreq(len(x), 1 / sr)
    sel = (fr > f0 - width) & (fr < f0 + width)
    return sp[sel].sum(axis=0)


def test_manifest_files_and_parts(tmp_path):
    m = tracks.make_tracks(build_xml(SATB), tmp_path, count_in=True)
    labels = [t["label"] for t in m["tracks"]]
    for name in ("Soprano", "Alto", "Tenor"):
        assert any(l.startswith(name) and "loud" in l for l in labels)
        assert any(l.startswith(name) and "alone" in l for l in labels)
    assert "Accompaniment only" in labels and "All parts" in labels
    assert (tmp_path / "score.musicxml").exists() and (tmp_path / m["midi"]).exists()
    for t in m["tracks"]:
        mp3 = tmp_path / t["mp3"]
        assert mp3.stat().st_size > 5000
        x, sr = decode(mp3)
        assert np.abs(x).max() > 0.02, f"{t['label']} is silent"
        assert abs(len(x) / sr - t["duration_s"]) < 6.0  # reverb and release tail only


def test_mix_levels_and_pans_in_midi(tmp_path):
    m = tracks.make_tracks(build_xml(SATB), tmp_path, render_audio=False)
    pm = pretty_midi.PrettyMIDI(str(tmp_path / next(t["midi"] for t in m["tracks"] if t["label"].startswith("Alto: part loud"))))
    cc = {i.name: {c.number: c.value for c in i.control_changes} for i in pm.instruments if not i.is_drum}
    assert cc["Alto"][7] == 120 and cc["Alto"][10] == 64  # selected part loud and centred
    assert cc["Soprano"][7] < 60 and cc["Tenor"][7] < 60 and cc["Piano"][7] < 60  # others soft
    assert cc["Soprano"][10] != 64 and cc["Tenor"][10] != 64
    assert cc["Soprano"][10] < 64 < cc["Tenor"][10]  # panned apart, on opposite sides
    alone = pretty_midi.PrettyMIDI(str(tmp_path / next(t["midi"] for t in m["tracks"] if t["label"] == "Alto: part alone")))
    assert [i.name for i in alone.instruments if not i.is_drum] == ["Alto"]


def test_audio_selected_part_is_louder_and_centred_others_panned(tmp_path):
    parts = [("Soprano", "C", 5), ("Alto", "C", 4)]  # 523.25 Hz and 261.63 Hz
    m = tracks.make_tracks(build_xml(parts, piano=False), tmp_path, count_in=False)
    by = {t["label"]: tmp_path / t["mp3"] for t in m["tracks"]}
    x_sop, sr = decode(by["Soprano: part loud, others soft"])
    x_alt, _ = decode(by["Alto: part loud, others soft"])
    f_s, f_a = 523.25, 261.63
    # the selected part is centred: left and right power agree within 15 %
    ps_in_s = band_power(x_sop, sr, f_s)
    assert abs(ps_in_s[0] - ps_in_s[1]) / ps_in_s.sum() < 0.15
    # the other part sits to one side
    pa_in_s = band_power(x_sop, sr, f_a)
    assert max(pa_in_s) / min(pa_in_s) > 2.0
    # the same voice is much louder when selected than when it is one of the others
    ps_as_other = band_power(x_alt, sr, f_s).sum()
    assert ps_in_s.sum() / ps_as_other > 10


def test_tempo_scale_halves_speed(tmp_path):
    a = tracks.make_tracks(build_xml(SATB, bpm=120), tmp_path / "a", count_in=False, render_audio=False)
    b = tracks.make_tracks(build_xml(SATB, bpm=120), tmp_path / "b", tempo_scale=0.5, count_in=False, render_audio=False)
    da, db = a["tracks"][0]["duration_s"], b["tracks"][0]["duration_s"]
    assert da == pytest.approx(4 * 4 * 60 / 120 - 0.02, abs=0.1)  # 16 quarter notes at 120 bpm = 8 s
    assert db / da == pytest.approx(2.0, abs=0.05)
    assert b["bpm"] == 60.0


def test_absolute_bpm_overrides_marking(tmp_path):
    m = tracks.make_tracks(build_xml(SATB, bpm=120), tmp_path, bpm=60, count_in=False, render_audio=False)
    assert m["tracks"][0]["duration_s"] == pytest.approx(16.0, abs=0.1)


def test_count_in_is_one_bar_of_clicks_before_the_music(tmp_path):
    m = tracks.make_tracks(build_xml(SATB, bpm=120, beats=3), tmp_path, render_audio=False)
    pm = pretty_midi.PrettyMIDI(str(tmp_path / m["midi"]))
    drum = [i for i in pm.instruments if i.is_drum][0]
    assert [round(n.start, 3) for n in drum.notes] == [0.0, 0.5, 1.0]  # three clicks at 120 bpm
    first = min(n.start for i in pm.instruments if not i.is_drum for n in i.notes)
    assert first == pytest.approx(1.5, abs=0.01)  # music starts after the bar
    m2 = tracks.make_tracks(build_xml(SATB, bpm=120, beats=3), tmp_path / "no", count_in=False, render_audio=False)
    pm2 = pretty_midi.PrettyMIDI(str(tmp_path / "no" / m2["midi"]))
    assert not [i for i in pm2.instruments if i.is_drum]


def test_piano_optional_in_mixes(tmp_path):
    m = tracks.make_tracks(build_xml(SATB), tmp_path, include_piano=False, render_audio=False)
    pm = pretty_midi.PrettyMIDI(str(tmp_path / next(t["midi"] for t in m["tracks"] if t["label"].startswith("Alto: part loud"))))
    assert "Piano" not in [i.name for i in pm.instruments]


def test_missing_soundfont_fails_loudly(monkeypatch):
    monkeypatch.setenv("SCORESCAN_SOUNDFONT", "/nonexistent.sf2")
    monkeypatch.setattr(tracks, "SF_CANDIDATES", [])
    with pytest.raises(tracks.TrackError, match="no soundfont"):
        tracks.find_soundfont()


def _instrument_xml(specs):
    """specs: [(name, step, octave, clef_sign, clef_line, has_lyric, staves)]."""
    root = etree.Element("score-partwise", version="3.1")
    pl = etree.SubElement(root, "part-list")
    for i, (name, *_rest) in enumerate(specs, start=1):
        sp = etree.SubElement(pl, "score-part", id=f"P{i}")
        etree.SubElement(sp, "part-name").text = name
    for i, (name, step, octave, sign, line, has_lyric, staves) in enumerate(specs, start=1):
        part = etree.SubElement(root, "part", id=f"P{i}")
        m = etree.SubElement(part, "measure", number="1")
        a = etree.SubElement(m, "attributes")
        etree.SubElement(a, "divisions").text = "1"
        t = etree.SubElement(a, "time")
        etree.SubElement(t, "beats").text = "4"
        etree.SubElement(t, "beat-type").text = "4"
        if staves > 1:
            etree.SubElement(a, "staves").text = str(staves)
        cl = etree.SubElement(a, "clef")
        etree.SubElement(cl, "sign").text = sign
        etree.SubElement(cl, "line").text = str(line)
        for _ in range(4):
            nt = etree.SubElement(m, "note")
            p = etree.SubElement(nt, "pitch")
            etree.SubElement(p, "step").text = step
            etree.SubElement(p, "octave").text = str(octave)
            etree.SubElement(nt, "duration").text = "1"
            etree.SubElement(nt, "voice").text = "1"
            etree.SubElement(nt, "type").text = "quarter"
            if staves > 1:
                etree.SubElement(nt, "staff").text = "1"
            if has_lyric:
                ly = etree.SubElement(nt, "lyric", number="1")
                etree.SubElement(ly, "text").text = "la"
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8")


def test_instrument_programs_for_strings_voices_and_unlabeled_parts():
    xml = _instrument_xml([
        ("Viola", "C", 4, "C", 3, False, 1),
        ("Violin", "G", 4, "G", 2, False, 1),
        ("Cello", "C", 3, "F", 4, False, 1),
        ("Double Bass", "E", 2, "F", 4, False, 1),
        ("Staff", "C", 4, "C", 3, False, 1),
        ("Treble staff", "E", 4, "G", 2, False, 1),
        ("Bass staff", "G", 2, "F", 4, False, 1),
        ("Part 8", "A", 4, "G", 2, True, 1),
        ("Soprano", "C", 5, "G", 2, False, 1),
    ])
    model = tracks.load_score(xml)
    pm = tracks.build_midi(model, tracks.MixSpec(None, list(model.parts)), count_in=True)
    progs = {i.name: i.program for i in pm.instruments if not i.is_drum}
    assert progs == {
        "Viola": 41,
        "Violin": 40,
        "Cello": 42,
        "Double Bass": 43,
        "Staff": 41,
        "Treble staff": 0,
        "Bass staff": 0,
        "Part 8": 53,
        "Soprano": 53,
    }
    drum = [i for i in pm.instruments if i.is_drum][0]
    assert [n.pitch for n in drum.notes] == [76, 77, 77, 77]


def test_real_viola_photo_and_piano_only_never_use_voice_oohs():
    import gzip

    viola_gz = Path(__file__).parent / "data" / "gregology_photo" / "o2-stand-01.app.musicxml.gz"
    model = tracks.load_score(gzip.open(viola_gz, "rb").read())
    pm = tracks.build_midi(model, tracks.MixSpec(None, list(model.parts)), count_in=True)
    insts = [i for i in pm.instruments if not i.is_drum]
    assert len(insts) == 1 and insts[0].program == 41

    piano_only = _instrument_xml([("Piano", "C", 4, "G", 2, False, 2)])
    pm2 = tracks.build_midi(tracks.load_score(piano_only), tracks.MixSpec(None, tracks.load_score(piano_only).parts), count_in=False)
    assert [i.program for i in pm2.instruments if not i.is_drum] == [0]

    # Tenor clef (C4) is ambiguous (cello/bassoon/trombone) -> Piano 0, NOT Viola 41.
    tenor_clef = _instrument_xml([("Staff", "C", 4, "C", 4, False, 1)])
    m_c4 = tracks.load_score(tenor_clef)
    pm_c4 = tracks.build_midi(m_c4, tracks.MixSpec(None, list(m_c4.parts)), count_in=False)
    assert [i.program for i in pm_c4.instruments if not i.is_drum] == [0]

    # Opening F4 clef followed by a mid-piece C3 clef change -> opening clef drives fallback (Piano 0, NOT Viola 41).
    root = etree.fromstring(_instrument_xml([("Staff", "C", 3, "F", 4, False, 1)]))
    m2 = etree.SubElement(root.find("part"), "measure", number="2")
    a2 = etree.SubElement(m2, "attributes")
    cl2 = etree.SubElement(a2, "clef")
    etree.SubElement(cl2, "sign").text = "C"
    etree.SubElement(cl2, "line").text = "3"
    nt2 = etree.SubElement(m2, "note")
    p2 = etree.SubElement(nt2, "pitch")
    etree.SubElement(p2, "step").text = "G"
    etree.SubElement(p2, "octave").text = "3"
    etree.SubElement(nt2, "duration").text = "4"
    etree.SubElement(nt2, "voice").text = "1"
    etree.SubElement(nt2, "type").text = "whole"
    m_chg = tracks.load_score(etree.tostring(root, xml_declaration=True, encoding="UTF-8"))
    pm_chg = tracks.build_midi(m_chg, tracks.MixSpec(None, list(m_chg.parts)), count_in=False)
    assert [i.program for i in pm_chg.instruments if not i.is_drum] == [0]
