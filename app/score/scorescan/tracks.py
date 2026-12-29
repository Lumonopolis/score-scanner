"""Rehearsal tracks: MusicXML -> MIDI -> one MP3 per voice part (plus MIDI and the MusicXML).

For every voice part P two files are written:
  <P>_mix    P loud and centred, every other voice soft and panned apart, piano soft (optional)
  <P>_alone  P only
Also: <score>.mid (all parts at equal level), and ``accompaniment`` (piano only) when a piano part exists.
All tracks share tempo control (``tempo_scale`` or an absolute ``bpm``) and an optional count-in bar of clicks.

Audio is rendered with FluidSynth (CLI) and a General MIDI soundfont, then encoded with ffmpeg (libmp3lame).
The soundfont is looked up by ``find_soundfont`` and its licence is recorded in ``soundfonts/LICENSES.md``.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pretty_midi
from lxml import etree

from . import audiocheck
from .timing import stage

warnings.filterwarnings("ignore", category=FutureWarning)

SF_CANDIDATES = [
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/default-GM.sf2",
]
DEFAULT_BPM = 90.0
VOICE_PROGRAM = 53  # Voice Oohs (pans cleanly; Choir Aahs samples are pre-panned stereo)
PIANO_PROGRAM = 0  # Acoustic Grand
VIOLA_PROGRAM = 41
CLICK_HI, CLICK_LO = 76, 77  # GM percussion: Hi / Low Wood Block


class TrackError(RuntimeError):
    pass


def find_soundfont() -> Path:
    env = os.environ.get("SCORESCAN_SOUNDFONT")
    for c in ([env] if env else []) + SF_CANDIDATES:
        if c and Path(c).exists():
            return Path(c)
    raise TrackError("no soundfont found: set SCORESCAN_SOUNDFONT or install fluid-soundfont-gm "
                     "(FluidR3_GM.sf2, licence in soundfonts/LICENSES.md)")


@dataclass
class PartInfo:
    index: int
    name: str
    xml_id: str
    staves: int
    kind: str  # "voice" | "keyboard"
    notes: list = field(default_factory=list)  # (start_ql, dur_ql, midi)
    has_lyrics: bool = False
    clef: str = ""


@dataclass
class ScoreModel:
    parts: list[PartInfo]
    tempo_map: list[tuple[float, float, float]]  # (start_ql, end_ql, bpm)
    tempo_assumed: bool
    beats: int
    beat_type: int
    total_ql: float

    def voices(self):
        return [p for p in self.parts if p.kind == "voice"]

    def keyboards(self):
        return [p for p in self.parts if p.kind == "keyboard"]


_KEYBOARD = re.compile(r"piano|klavier|keyboard|organ|orgel|accomp|pianoforte|clavier|cembalo|harp|harpsichord|celesta", re.I)
_GENERIC_STAFF = re.compile(r"^(treble|bass|alto|tenor)?\s*staff(\s*\d+)?$", re.I)
_VOICE_NAME = re.compile(r"\b(voice|soprano|alto|tenor|bass|sopran|alt|chor|choir|stimme|descant|baritone|mezzo|contralto|cantus|altus|bassus|vocals?|singer)\b", re.I)
_INSTRUMENT_PROGRAMS = (
    (re.compile(r"\b(contrabass|double\s+bass|string\s+bass|kontrabass|contrebasse)\b|\b(?:cb|db)\.", re.I), 43),
    (re.compile(r"\b(violin|violine|violino|violon|vln|fiddle|geige)\b|\bvl\.", re.I), 40),
    (re.compile(r"\b(viola|vla|bratsche)\b", re.I), 41),
    (re.compile(r"\b(cello|violoncello|violoncelle|vlc|vc)\b", re.I), 42),
    (re.compile(r"\b(trumpet|trompete|trompette|tromba|trp|tpt|cornet)\b", re.I), 56),
    (re.compile(r"\b(oboe|hautbois|cor\s+anglais|english\s+horn)\b|\bob\.", re.I), 68),
    (re.compile(r"\b(clarinet|klarinette|clarinette|clarinetto|clar)\b|\bcl\.", re.I), 71),
    (re.compile(r"\b(flute|flöte|flûte|flauto|piccolo)\b|\bfl\.", re.I), 73),
)


def part_program(part: PartInfo, voice_program: int = VOICE_PROGRAM) -> int:
    """GM program for a part: named instruments to their preset, voices/lyrics to voice_program, C3 to Viola, else Piano."""
    name = (part.name or "").strip()
    if part.kind == "keyboard" or _KEYBOARD.search(name):
        return PIANO_PROGRAM
    for rx, prog in _INSTRUMENT_PROGRAMS:
        if rx.search(name):
            return prog
    is_voice = bool(part.has_lyrics) or (not _GENERIC_STAFF.match(name) and bool(_VOICE_NAME.search(name)))
    if part.staves > 1 and not is_voice:
        return PIANO_PROGRAM
    if is_voice:
        return voice_program
    if part.clef == "C3":
        return VIOLA_PROGRAM
    return PIANO_PROGRAM


def load_score(xml: bytes) -> ScoreModel:
    """Parse MusicXML into per-part note lists (ties merged, offsets in quarter lengths)."""
    from music21 import converter, tempo as m21tempo

    with tempfile.NamedTemporaryFile(suffix=".musicxml", delete=False) as f:
        f.write(xml)
        tmp = f.name
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = converter.parse(tmp, forceSource=True)
    finally:
        os.unlink(tmp)
    root = etree.fromstring(xml)
    names = {sp.get("id"): (sp.findtext("part-name") or "") for sp in root.findall(".//score-part")}
    clefs: dict[str, str] = {}
    clefs_by_idx: list[str] = []
    for pt_el in root.findall("part"):
        cl = pt_el.find(".//clef")
        tag = ""
        if cl is not None:
            sign = (cl.findtext("sign") or "").strip()
            line = (cl.findtext("line") or "").strip()
            tag = f"{sign}{line}" if sign and line else sign
        clefs[pt_el.get("id") or ""] = tag
        clefs_by_idx.append(tag)
    explicit_tempo = bool(root.findall(".//sound[@tempo]")) or bool(root.findall(".//metronome"))

    groups: list[list] = []
    for p in s.parts:
        pid = str(p.id)
        base = pid.split("-Staff")[0] if "-Staff" in pid else pid
        if groups and "-Staff" in pid and groups[-1][0] == base:
            groups[-1][1].append(p)
        else:
            groups.append([base, [p]])

    parts: list[PartInfo] = []
    for i, (base, ps) in enumerate(groups):
        name = ps[0].partName or names.get(base) or f"Part {i + 1}"
        has_lyrics = any(n.lyrics for p in ps for n in p.recurse().notes)
        staves = len(ps)
        kind = "keyboard" if (staves > 1 or _KEYBOARD.search(name or "")) and not has_lyrics else "voice"
        clef = clefs.get(base) or (clefs_by_idx[i] if i < len(clefs_by_idx) else "")
        info = PartInfo(i, name, base, staves, kind, has_lyrics=has_lyrics, clef=clef)
        for p in ps:
            q = p.stripTies()
            for n in q.recurse().notes:
                if n.duration.isGrace:
                    continue
                off = float(n.getOffsetInHierarchy(q)) if q else float(n.offset)
                ql = float(n.duration.quarterLength)
                if ql <= 0:
                    continue
                pitches = n.pitches if n.isChord else [n.pitch]
                for pt in pitches:
                    info.notes.append((off, ql, int(pt.midi)))
        info.notes.sort()
        if not info.notes:
            raise TrackError(f"part {i + 1} ({name}) has no pitched notes")
        parts.append(info)

    if not any(p.kind == "voice" for p in parts):
        for p in parts:  # no sung part found (e.g. piano-only page): every part is rehearsable
            p.kind = "voice"
    ts = s.recurse().getElementsByClass("TimeSignature")
    beats, beat_type = (ts[0].numerator, ts[0].denominator) if len(ts) else (4, 4)
    total = float(s.highestTime)
    bounds = s.metronomeMarkBoundaries()
    tmap = []
    for a, b, mm in bounds:
        bpm = float(mm.getQuarterBPM() or DEFAULT_BPM)
        tmap.append((float(a), float(b), bpm))
    if not explicit_tempo:
        # the assumed tempo is per beat: a half note in x/2 meters (a 4/2 hymn at quarter = 90 would crawl)
        tmap = [(0.0, total, DEFAULT_BPM * 2 if beat_type == 2 else DEFAULT_BPM)]
    return ScoreModel(parts, tmap, not explicit_tempo, beats, beat_type, total)


def _seconds(ql: float, tmap, scale: float, bpm_override: float | None) -> float:
    """Quarter-length position -> seconds, honouring the tempo map (or one fixed bpm)."""
    if bpm_override:
        return ql * 60.0 / bpm_override
    t = 0.0
    for a, b, bpm in tmap:
        eff = bpm * scale
        if ql <= a:
            break
        t += (min(ql, b) - a) * 60.0 / eff
        if ql <= b:
            return t
    last = tmap[-1]
    if ql > last[1]:
        t += (ql - last[1]) * 60.0 / (last[2] * scale)
    return t


def _count_in(model: ScoreModel, tmap, scale, bpm_override) -> tuple[list[float], float]:
    """Click times (seconds) of one bar and the bar's length in seconds."""
    step = 1.5 if (model.beat_type == 8 and model.beats % 3 == 0) else 4.0 / model.beat_type
    n = model.beats // 3 if step == 1.5 else model.beats
    bpm0 = bpm_override or tmap[0][2] * scale
    spb = step * 60.0 / bpm0
    return [k * spb for k in range(n)], n * spb


@dataclass
class MixSpec:
    solo: PartInfo | None = None  # None -> every part at equal level
    include: list[PartInfo] = field(default_factory=list)
    solo_vol: int = 120
    other_vol: int = 48
    keyboard_vol: int = 52
    spread: float = 0.8


def build_midi(model: ScoreModel, spec: MixSpec, tempo_scale: float = 1.0, bpm: float | None = None,
               count_in: bool = True, voice_program: int = VOICE_PROGRAM) -> pretty_midi.PrettyMIDI:
    if tempo_scale <= 0:
        raise TrackError("tempo_scale must be positive")
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm or model.tempo_map[0][2] * tempo_scale)
    offset = 0.0
    if count_in:
        clicks, offset = _count_in(model, model.tempo_map, tempo_scale, bpm)
        drum = pretty_midi.Instrument(program=0, is_drum=True, name="count-in")
        for k, t in enumerate(clicks):
            drum.notes.append(pretty_midi.Note(velocity=110 if k == 0 else 80, pitch=CLICK_HI if k == 0 else CLICK_LO,
                                               start=t, end=t + 0.1))
        pm.instruments.append(drum)
    others = [p for p in spec.include if p is not spec.solo and p.kind == "voice"]
    for p in spec.include:
        inst = pretty_midi.Instrument(program=part_program(p, voice_program),
                                      name=p.name)
        if spec.solo is None:
            vol, pan = 100, 0.0
        elif p is spec.solo:
            vol, pan = spec.solo_vol, 0.0
        elif p.kind == "keyboard":
            vol, pan = spec.keyboard_vol, 0.0
        else:
            k = others.index(p)
            pan = 0.0 if len(others) == 1 else -spec.spread + 2 * spec.spread * k / (len(others) - 1)
            vol = spec.other_vol
        if spec.solo is not None and p is not spec.solo and p.kind == "voice" and len(others) == 1:
            pan = 0.6  # a single other voice sits to the right of the centred part
        inst.control_changes.append(pretty_midi.ControlChange(7, vol, 0.0))
        inst.control_changes.append(pretty_midi.ControlChange(10, int(round(64 + pan * 63)), 0.0))
        for start, dur, midi in p.notes:
            s = offset + _seconds(start, model.tempo_map, tempo_scale, bpm)
            e = offset + _seconds(start + dur, model.tempo_map, tempo_scale, bpm)
            inst.notes.append(pretty_midi.Note(velocity=84, pitch=midi, start=s, end=max(e - 0.02, s + 0.05)))
        pm.instruments.append(inst)
    return pm


def render_midi_to_mp3(midi_path: Path, mp3_path: Path, soundfont: Path | None = None, rate: int = 44100) -> None:
    for tool in ("fluidsynth", "ffmpeg"):
        if not shutil.which(tool):
            raise TrackError(f"{tool} not found on PATH (see README: apt install fluidsynth ffmpeg)")
    sf = soundfont or find_soundfont()
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "o.wav"
        with stage("fluidsynth"):
            p = subprocess.run(["fluidsynth", "-ni", "-g", "0.8", "-r", str(rate), "-F", str(wav), str(sf), str(midi_path)],
                               capture_output=True, text=True)
        if p.returncode != 0 or not wav.exists() or wav.stat().st_size < 1000:
            raise TrackError(f"fluidsynth failed ({p.returncode}): {(p.stderr or p.stdout)[-800:]}")
        with stage("ffmpeg"):
            q = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-codec:a", "libmp3lame",
                                "-q:a", "4", str(mp3_path)], capture_output=True, text=True)
        if q.returncode != 0 or not mp3_path.exists():
            raise TrackError(f"ffmpeg failed: {q.stderr[-800:]}")


def _check_audio(model, xml_ivs, spec: MixSpec, mp3: Path, tempo_scale, bpm, count_in) -> dict:
    """Compare the MP3 with the score's note timeline (computed from the XML, not from the MIDI path)."""
    offset = 0.0
    ivs: list[tuple[float, float]] = []
    if count_in:
        clicks, offset = _count_in(model, model.tempo_map, tempo_scale, bpm)
        ivs.extend((t, t + 0.12) for t in clicks)
    for p in spec.include:
        for a, b in xml_ivs[p.index]:
            ivs.append((offset + _seconds(a, model.tempo_map, tempo_scale, bpm),
                        offset + _seconds(b, model.tempo_map, tempo_scale, bpm)))
    res = audiocheck.check_file(mp3, ivs)
    if not res.ok:
        raise TrackError(f"{mp3.name}: rendered audio does not match the score's note timeline "
                         f"(silent while notes sound {res.missing_s:.1f} s, sounding while the score is silent "
                         f"{res.extra_s:.1f} s; audio {res.audio_s:.1f} s, score ends {res.timeline_end_s:.1f} s; "
                         f"audio segments {res.audio_segments}, score segments {res.timeline_segments})")
    return res.as_dict()


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_") or "part"


def make_tracks(xml: bytes, outdir: Path, tempo_scale: float = 1.0, bpm: float | None = None,
                count_in: bool = True, include_piano: bool = True, voice_program: int = VOICE_PROGRAM,
                render_audio: bool = True, stem: str = "score") -> dict:
    """Write MusicXML, MIDI and MP3s into outdir. Returns a manifest dict (paths are relative to outdir)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with stage("tracks_music21"):
        model = load_score(xml)
    (outdir / f"{stem}.musicxml").write_bytes(xml)
    beat_ql = 2.0 if (model.beat_type == 2 and model.tempo_assumed and not bpm) else 1.0  # quarter lengths per beat of the assumed tempo
    qbpm = bpm or model.tempo_map[0][2] * tempo_scale
    manifest = {"musicxml": f"{stem}.musicxml", "tempo_assumed": model.tempo_assumed,
                "bpm": round(qbpm / beat_ql, 1), "beat_unit": "half note" if beat_ql == 2.0 else "quarter note",
                "tracks": []}
    kw = dict(tempo_scale=tempo_scale, bpm=bpm, count_in=count_in, voice_program=voice_program)

    xml_ivs = None

    def emit(label: str, filename: str, spec: MixSpec):
        nonlocal xml_ivs
        with stage("midi"):
            pm = build_midi(model, spec, **kw)
            mid = outdir / f"{filename}.mid"
            pm.write(str(mid))
        entry = {"label": label, "midi": mid.name, "mp3": None,
                 "duration_s": round(pm.get_end_time(), 2)}
        if render_audio:
            mp3 = outdir / f"{filename}.mp3"
            render_midi_to_mp3(mid, mp3)
            entry["mp3"] = mp3.name
            with stage("audio_check"):
                if xml_ivs is None:
                    xml_ivs = audiocheck.xml_note_intervals(xml)
                    if len(xml_ivs) != len(model.parts):
                        raise TrackError(f"score has {len(xml_ivs)} parts but the model {len(model.parts)}: cannot check audio")
                entry["audio_check"] = _check_audio(model, xml_ivs, spec, mp3, tempo_scale, bpm, count_in)
        manifest["tracks"].append(entry)

    emit("All parts", f"{stem}_all", MixSpec(None, list(model.parts)))
    manifest["midi"] = f"{stem}_all.mid"
    keyboards = model.keyboards() if include_piano else []
    for v in model.voices():
        s = slug(f"{v.index + 1}_{v.name}")
        emit(f"{v.name}: part loud, others soft", f"{s}_mix", MixSpec(v, [v] + [x for x in model.voices() if x is not v] + keyboards))
        emit(f"{v.name}: part alone", f"{s}_alone", MixSpec(v, [v]))
    if model.keyboards():
        emit("Accompaniment only", f"{stem}_accompaniment", MixSpec(None, model.keyboards()))
    return manifest
