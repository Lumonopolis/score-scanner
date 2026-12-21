"""Check rendered audio against the score's note timeline.

The timeline is computed straight from the MusicXML (measure by measure, ``lxml`` only), independently of the
music21 -> MIDI path that produced the audio, so a timing bug anywhere on that path (padding rests, implicit bars, tempo
map, count-in offset) shows up as audio that is silent where the score sounds, or sounding where the score is silent.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lxml import etree

RATE = 22050
HOP = 0.025  # seconds per analysis frame


class AudioMismatch(RuntimeError):
    pass


def xml_note_intervals(xml: bytes) -> list[list[tuple[float, float]]]:
    """Per <part>: sounding intervals (start_ql, end_ql) of its pitched notes (ties are not merged; adjacent is fine)."""
    root = etree.fromstring(xml)
    out = []
    for p in root.findall("part"):
        divisions = 1
        pos = 0.0  # ql at the start of the measure
        ivs: list[tuple[float, float]] = []
        for m in p.findall("measure"):
            a = m.find("attributes")
            if a is not None and a.findtext("divisions"):
                divisions = int(a.findtext("divisions"))
            cur = last = longest = 0
            for el in m:
                if el.tag == "note":
                    if el.find("grace") is not None:
                        continue
                    dur = int(el.findtext("duration") or 0)
                    chord = el.find("chord") is not None
                    onset = last if chord else cur
                    if not chord:
                        last = cur
                        cur += dur
                    if el.find("pitch") is not None and dur > 0:
                        ivs.append((pos + onset / divisions, pos + (onset + dur) / divisions))
                elif el.tag == "backup":
                    cur -= int(el.findtext("duration") or 0)
                elif el.tag == "forward":
                    cur += int(el.findtext("duration") or 0)
                longest = max(longest, cur)
            pos += longest / divisions
        out.append(ivs)
    return out


def decode(path: Path) -> np.ndarray:
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(RATE), "-"],
                       capture_output=True)
    if p.returncode != 0 or not p.stdout:
        raise AudioMismatch(f"cannot decode {path}: {p.stderr.decode()[-300:]}")
    return np.frombuffer(p.stdout, dtype=np.float32)


def active_frames(y: np.ndarray, floor_db: float = -48.0) -> np.ndarray:
    """Boolean per frame: frame RMS above ``floor_db`` relative to the loudest frame."""
    hop = int(RATE * HOP)
    n = len(y) // hop
    if n == 0:
        return np.zeros(0, bool)
    rms = np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    return rms > rms.max() * 10 ** (floor_db / 20)


def _mask(intervals_s, n: int, grow: float = 0.0) -> np.ndarray:
    m = np.zeros(n, bool)
    for a, b in intervals_s:
        i, j = int(round((a - grow) / HOP)), int(round((b + grow) / HOP))
        m[max(0, i): max(0, min(n, j))] = True
    return m


def segments(mask: np.ndarray, min_gap: float = 0.0) -> list[tuple[float, float]]:
    """Runs of True as (start_s, end_s); runs separated by less than ``min_gap`` seconds are merged."""
    out: list[list[float]] = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if out and (i * HOP - out[-1][1]) < min_gap:
                out[-1][1] = j * HOP
            else:
                out.append([i * HOP, j * HOP])
            i = j
        else:
            i += 1
    return [(a, b) for a, b in out]


@dataclass
class Check:
    ok: bool
    audio_s: float
    timeline_end_s: float
    missing_s: float  # score sounds, audio silent
    extra_s: float  # audio sounds, score silent (beyond the release / reverb allowance)
    audio_segments: list
    timeline_segments: list

    def as_dict(self):
        return {"ok": self.ok, "audio_s": round(self.audio_s, 2), "timeline_end_s": round(self.timeline_end_s, 2),
                "missing_s": round(self.missing_s, 2), "extra_s": round(self.extra_s, 2),
                "audio_segments": [(round(a, 2), round(b, 2)) for a, b in self.audio_segments],
                "timeline_segments": [(round(a, 2), round(b, 2)) for a, b in self.timeline_segments]}


def compare(y: np.ndarray, intervals_s: list[tuple[float, float]], release: float = 1.5, attack: float = 0.2,
            tol_s: float = 0.6, tol_frac: float = 0.03) -> Check:
    """Compare audio samples with the expected sounding intervals (seconds).

    ``attack`` shrinks each expected interval at both ends (the sound needs time to start and the synth shortens
    notes); ``release`` lets audio ring on after a note ends (release + reverb tail). The audio may be silent for
    at most ``tol_s`` (or ``tol_frac`` of the expected sounding time) while the score sounds, and likewise sound
    while the score is silent.
    """
    act = active_frames(y)
    n = len(act)
    want_core = _mask([(a + attack, b - attack) for a, b in intervals_s if b - a > 2 * attack], n)
    want_wide = _mask([(a - 0.1, b + release) for a, b in intervals_s], n)
    missing = float((want_core & ~act).sum() * HOP)
    extra = float((act & ~want_wide).sum() * HOP)
    sounding = float(_mask(intervals_s, n).sum() * HOP)
    end = max([b for _, b in intervals_s] + [0.0])
    ok = missing <= max(tol_s, tol_frac * sounding) and extra <= max(tol_s, tol_frac * float(act.sum() * HOP))
    ok = ok and abs(len(y) / RATE - end) < release + 3.0
    return Check(ok, len(y) / RATE, end, missing, extra, segments(act, 0.5), segments(_mask(intervals_s, n), 0.5))


def check_file(mp3: Path, intervals_s: list[tuple[float, float]], **kw) -> Check:
    return compare(decode(mp3), intervals_s, **kw)
