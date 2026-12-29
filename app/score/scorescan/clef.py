"""Clefs and octaves: what the image, the part names and the voice ranges say about each staff's clef, and the fix.

The engines read pitches from the staff position of the clef they believe is there.  Three things go wrong on choral pages:

  * a tenor staff in treble clef with the printed small 8 under the clef: the engine writes the notes an octave too high
    (the written pitch), or only sometimes sees the 8;
  * a tenor staff in plain treble clef (the 8 is understood by every singer): the same;
  * a clef the engine got wrong (an 8 invented under an ordinary treble clef, a C clef read as treble).

What MusicXML carries (the convention of the CPDL files: 22 of the 23 tenor staves in the benchmark's ground truth): the
pitches are the *sounding* pitches, and the staff's clef is ``G`` with ``<clef-octave-change>-1</clef-octave-change>``
(the notes are drawn an octave higher than they sound).  Playback (Verovio's MIDI, music21) reads the pitches and ignores
the clef's octave change, so it sounds in the right octave; a score viewer draws the staff as it is printed.

Evidence, in the order it is used:

  1. the image: a small ``8`` below the treble clef at the staff start (``octave_sign``);
  2. the role of the staff: the voice name printed in the margin, else the position in an open SATB score;
  3. the pitch range of the staff against the range of that voice (a tenor sings about C3-A4, sounding).

A shift is made only when the evidence is decisive; every shift is reported (``ClefFix``) and stated in the layout notes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from lxml import etree

# sounding pitch (MIDI) a voice sits at: the middle of its usual range
CENTRE = {"Soprano": 69, "Alto": 63, "Tenor": 57, "Bass": 48}


# ----------------------------------------------------------------------------- the image: the small 8 under a treble clef


def octave_sign(binary: np.ndarray, top: float, bottom: float, x0: float) -> bool | None:
    """True when a small "8" sits under the treble clef at the start of the staff, False when the clef stands alone,
    None when the picture cannot tell (no clef-sized ink at the start of the staff).

    ``binary``: ink = 255; ``top``/``bottom``: first and last staff line (pixel rows); ``x0``: left end of the lines.
    The treble clef's lower curl reaches about one staff space below the bottom line; the 8 is a separate, smaller glyph
    centred about two spaces below it, inside the clef's own width.
    """
    sp = (bottom - top) / 4.0
    h, w = binary.shape[:2]
    if sp < 4:
        return None
    xa, xb = int(max(0, x0 + 0.1 * sp)), int(min(w, x0 + 4.0 * sp))
    ya = int(max(0, top - 1.0 * sp))
    yb = int(min(h, bottom + 3.6 * sp))
    if xb - xa < 3 * sp or yb - ya < 5 * sp:
        return None
    reg = binary[ya:yb, xa:xb] > 0
    # the clef itself must be there: ink on the staff's own height in this strip
    on_staff = reg[int(top - ya):int(bottom - ya) + 1, :]
    if on_staff.mean() < 0.12:
        return None
    # rows beyond the clef's curl: the 8 occupies roughly 1.5 .. 3.3 spaces below the bottom line
    y_lo = int(bottom - ya + 1.55 * sp)
    y_hi = int(bottom - ya + 3.35 * sp)
    band = reg[y_lo:y_hi, :]
    if band.size == 0:
        return None
    n, lab, stats, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        # an "8": about 0.8 x 1.2 staff spaces of ink with holes in it; not a system line running down past the staff
        # (a filled, thin, tall bar), not a thin horizontal stroke, not a long run
        fill = area / float(cw * ch)
        if 0.45 * sp <= cw <= 1.6 * sp and 0.7 * sp <= ch <= 1.9 * sp and cw >= 0.4 * ch and 0.2 <= fill <= 0.75 \
                and area >= 0.18 * sp * sp:
            return True
    return False


# ----------------------------------------------------------------------------- reading and writing the clef of a staff


@dataclass
class ClefFix:
    part: int
    staff: int
    role: str | None
    reason: str
    shift: int  # semitones added to every pitch of the staff (a multiple of 12)
    octave_change: int  # the octave change the staff's clef carries after the fix

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def staff_clef(part: etree._Element, staff: int) -> tuple[str, int]:
    """(sign, octave change) of the first clef of a staff."""
    for c in part.iter("clef"):
        if int(c.get("number", "1")) == staff:
            return (c.findtext("sign") or "G").upper(), int(c.findtext("clef-octave-change") or 0)
    return "G", 0


def set_octave_change(part: etree._Element, staff: int, change: int) -> None:
    """Every clef element of the staff gets ``clef-octave-change`` = change (removed for 0)."""
    for c in part.iter("clef"):
        if int(c.get("number", "1")) != staff:
            continue
        for old in c.findall("clef-octave-change"):
            c.remove(old)
        if change:
            e = etree.SubElement(c, "clef-octave-change")
            e.text = str(change)


def shift_staff(part: etree._Element, staff: int, semitones: int) -> int:
    """Move every pitched note of ``staff`` by ``semitones`` (a multiple of 12: octave only).  Returns the notes moved."""
    if semitones % 12:
        raise ValueError(f"only whole octaves are shifted, got {semitones}")
    n = 0
    for note in part.iter("note"):
        if int(note.findtext("staff") or 1) != staff:
            continue
        o = note.find("pitch/octave")
        if o is not None:
            o.text = str(int(o.text) + semitones // 12)
            n += 1
    return n


def staff_pitches(part: etree._Element, staff: int) -> list[int]:
    from .choir import _midi
    out = []
    for note in part.iter("note"):
        if int(note.findtext("staff") or 1) == staff and note.find("grace") is None:
            m = _midi(note)
            if m is not None:
                out.append(m)
    return out


def best_octave(pitches: list[int], voice: str) -> int:
    """The octave shift (-12, 0, +12) that puts the staff's median closest to the voice's centre."""
    if not pitches:
        return 0
    m = median(pitches)
    c = CENTRE[voice]
    return min((-12, 0, 12), key=lambda k: (abs(m + k - c), abs(k)))


# ----------------------------------------------------------------------------- the decision


def decide_octave(sign: str, engine_change: int, pitches: list[int], role: str | None, printed8: bool | None) -> tuple[int, int, str] | None:
    """-> (shift semitones, octave change after, reason) for a treble staff, or None to leave it as the engine gave it.

    ``engine_change``: the octave change the engine's clef carries (0 or -1); the pitches are what the engine wrote.
    ``role``: the voice name of the staff (Soprano, Alto, Tenor, Bass) or None; ``printed8``: the image's answer.
    """
    if sign != "G" or len(pitches) < 4:
        return None
    m = median(pitches)
    # what the engine's pitches mean: an engine that carried an octave change wrote sounding pitches already
    if printed8:
        # the 8 is printed: the staff sounds an octave below its written pitch, and its clef must say so
        if engine_change == -1:
            return None  # the engine saw it and wrote sounding pitches
        return -12, -1, "printed 8 under the treble clef (engine wrote the written pitches)"
    if engine_change == -1 and role == "Tenor":
        return None  # the clef already carries the octave sign: the engine wrote sounding pitches, a part's name never moves them again
    if role == "Tenor" and engine_change == 0:
        if printed8 is False:
            return None  # the printed clef is read with confidence (no 8 under it): the notes are what the page shows, whatever the part is called
        # a tenor staff in treble clef (the image cannot say whether an 8 stands under it) sings an octave below the written pitch
        if best_octave(pitches, "Tenor") == -12:
            return -12, -1, "tenor staff in treble clef: sounds an octave below the written pitch"
        return None  # the notes already sit in tenor range as written (a tenor line written at its sounding pitch)
    if printed8 is False and engine_change == -1 and role in ("Soprano", "Alto"):
        return 12, 0, "engine invented an 8 under an ordinary treble clef"
    return None


@dataclass
class ClefReport:
    fixes: list[ClefFix] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"fixes": [f.as_dict() for f in self.fixes]}


# ----------------------------------------------------------------------------- one page


def roles_of(lay) -> dict[int, str]:
    """Staff slot -> voice name (Soprano, Alto, Tenor, Bass) for the staves that carry exactly one voice."""
    if lay.kind not in ("open", "generic", "single"):
        return {}
    return {v.slot: v.name for v in lay.voices if v.role == "whole" and v.name in CENTRE}


def printed_octave_signs(reader, slot: int) -> bool | None:
    """The image's answer for the staff at ``slot``: the majority over the systems of the page (None: nowhere decidable)."""
    votes = []
    incomplete = getattr(reader, "incomplete_systems", set())
    for si, system in enumerate(reader.systems):
        if si in incomplete:
            continue
        if slot < len(system):
            st = system[slot]
            v = octave_sign(reader.page.binary, st.top, st.bottom, st.x0)
            if v is not None:
                votes.append(v)
    if not votes:
        return None
    yes = sum(votes)
    return True if yes * 2 > len(votes) else False if yes * 2 < len(votes) else None


def fix_page(root: etree._Element, lay, reader=None, reader_clefs: bool = False) -> ClefReport:
    """Correct the octave of the treble staves of one page's tree in place (see ``decide_octave``).  ``reader_clefs``: the page is the sheet-music-scanner reader's
    own; it names G2 and G2_8vb itself (it reads the sign under the clef), so no staff of it is moved by a name, a range or the page's own sign finder (a curl
    on a curved photo is not an 8)."""
    rep = ClefReport()
    if reader_clefs:
        return rep
    roles = roles_of(lay)
    parts = root.findall("part")
    for ref in lay.staves:
        if ref.slot in lay.accompaniment_slots or ref.part >= len(parts):
            continue
        part = parts[ref.part]
        sign, change = staff_clef(part, ref.staff)
        pitches = staff_pitches(part, ref.staff)
        printed = printed_octave_signs(reader, ref.slot) if reader is not None else None
        got = decide_octave(sign, change, pitches, roles.get(ref.slot), printed)
        if got is None:
            continue
        shift, new_change, why = got
        if shift:
            shift_staff(part, ref.staff, shift)
        set_octave_change(part, ref.staff, new_change)
        rep.fixes.append(ClefFix(ref.part, ref.staff, roles.get(ref.slot), why, shift, new_change))
    return rep


# ----------------------------------------------------------------------------- the image: which clef stands at the staff start
#
# The engines name the clef from their own reading of it; on old prints and C clefs they are wrong by a whole voice.  The image
# is the third witness: the glyph at the start of the staff is matched against clefs drawn by Verovio (G on line 2, F on line 4,
# C on lines 1-4), at the staff's own size, with the staff lines taken out of both.  The match position fixes the line of a C clef.

TPL_SP = 16.0  # staff space (pixels) the templates and the image strips are normalised to
GLYPHS = {"G2": ("G", 2), "F4": ("F", 4), "C1": ("C", 1), "C2": ("C", 2), "C3": ("C", 3), "C4": ("C", 4)}
_TEMPLATES: dict | None = None


def _remove_lines(binary: np.ndarray, sp: float) -> np.ndarray:
    """Ink without the long horizontal runs (staff lines); the glyph strokes that crossed a line lose one row, which a vertical close restores."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(1.6 * sp)), 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    lines = cv2.dilate(lines, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    out = cv2.subtract(binary, lines)
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))


def _staff_rows(ink: np.ndarray) -> list[float]:
    runs = np.where((ink > 0).sum(axis=1) > 0.2 * ink.shape[1])[0]
    groups = np.split(runs, np.where(np.diff(runs) > 2)[0] + 1)
    return sorted(float(g.mean()) for g in groups if len(g))[:5]


def template_from_render(ink: np.ndarray, name: str = "") -> dict:
    """From a Verovio drawing of a staff with one clef (ink = 255): the normalised glyph strip as a float image, plus where each starts relative to the top staff line (staff spaces).  Used by
    ``tools/make_clef_templates.py``; the result is stored in ``data/clef_templates.npz``."""
    centres = _staff_rows(ink)
    if len(centres) < 5:
        raise RuntimeError(f"clef template {name}: found {len(centres)} staff lines")
    sp = (centres[4] - centres[0]) / 4.0
    f = TPL_SP / sp
    ink = cv2.resize(ink, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    top, bottom = centres[0] * f, centres[4] * f
    clean = _remove_lines((ink > 127).astype(np.uint8) * 255, TPL_SP)
    cols = np.where((clean > 0).sum(axis=0) > 0)[0]
    x_start = int(cols[0])
    out = {}
    for tag, xs in (("glyph", x_start),):
        reg = clean[:, xs: xs + int(3.6 * TPL_SP)]
        # the ink of the clef: stop at the first empty column run wider than 0.8 space (the rest symbol of the bar follows later)
        colink = (reg > 0).sum(axis=0) > 0
        end = 0
        gap = 0
        for k, c in enumerate(colink):
            if c:
                end, gap = k + 1, 0
            else:
                gap += 1
                if gap > 0.8 * TPL_SP and end:
                    break
        reg = reg[:, :end]
        ys, xs_ = np.where(reg > 0)
        if len(ys) < 20:
            raise RuntimeError(f"clef template {name}/{tag} is empty")
        y0, y1, xa, xb = ys.min(), ys.max() + 1, xs_.min(), xs_.max() + 1
        glyph = cv2.GaussianBlur(reg[y0:y1, xa:xb].astype(np.float32) / 255.0, (0, 0), 0.12 * TPL_SP)
        out[tag] = glyph
        out[tag + "_dy"] = np.array([y0 - top])
    return out


def _templates() -> dict:
    """name -> list of (blurred glyph strip, its top relative to the top staff line in template pixels)."""
    global _TEMPLATES
    if _TEMPLATES is None:
        f = Path(__file__).with_name("data") / "clef_templates.npz"
        if not f.exists():
            raise RuntimeError(f"{f} is missing: run tools/make_clef_templates.py")
        z = np.load(f)
        _TEMPLATES = {n: [(z[f"{n}__{t}"], float(z[f"{n}__{t}_dy"][0])) for t in ("glyph",)] for n in GLYPHS}
    return _TEMPLATES


def glyph_clef(binary: np.ndarray, top: float, bottom: float, x0: float) -> tuple[str | None, float, float]:
    """(best clef name "G2"/"F4"/"C1".."C4", its correlation, the runner-up's) for the glyph at the start of the staff, or
    (None, 0, 0) when no clef-sized ink stands there.  ``binary``: ink = 255; ``top``/``bottom``: first and last staff line; ``x0``: left end of the lines."""
    sp = (bottom - top) / 4.0
    h, w = binary.shape[:2]
    if sp < 4:
        return None, 0.0, 0.0
    f = TPL_SP / sp
    ya, yb = int(max(0, top - 3.2 * sp)), int(min(h, bottom + 3.2 * sp))
    xa, xb = int(max(0, x0 - 0.5 * sp)), int(min(w, x0 + 5.0 * sp))
    if yb - ya < 5 * sp or xb - xa < 3 * sp:
        return None, 0.0, 0.0
    strip = (binary[ya:yb, xa:xb] > 0).astype(np.uint8) * 255
    strip = cv2.resize(strip, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    strip = _remove_lines((strip > 127).astype(np.uint8) * 255, TPL_SP)
    if (strip > 0).sum() < 0.8 * TPL_SP * TPL_SP:
        return None, 0.0, 0.0
    img = cv2.GaussianBlur(strip.astype(np.float32) / 255.0, (0, 0), 0.12 * TPL_SP)
    top_row = (top - ya) * f
    scores = {}
    for name, variants in _templates().items():
        best = None
        for tpl, dy in variants:
            if img.shape[0] < tpl.shape[0] + 2 or img.shape[1] < tpl.shape[1] + 2:
                continue
            res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
            # the glyph must stand where this clef stands relative to the staff lines (within half a space), near the staff start
            ok_y = np.abs(np.arange(res.shape[0]) - (top_row + dy)) <= 0.5 * TPL_SP
            ok_x = np.arange(res.shape[1]) <= (x0 - xa) * f + 2.2 * TPL_SP
            if not ok_y.any() or not ok_x.any():
                continue
            v = float(res[np.ix_(ok_y, ok_x)].max())
            best = v if best is None else max(best, v)
        if best is not None:
            scores[name] = best
    if not scores:
        return None, 0.0, 0.0
    order = sorted(scores.items(), key=lambda kv: -kv[1])
    return order[0][0], order[0][1], order[1][1] if len(order) > 1 else 0.0


def printed_glyph(reader, slot: int) -> tuple[str, float, float] | None:
    """The image's clef at ``slot``: (name, mean correlation, mean margin to the runner-up) of the winning name over the systems of the
    page (None when no system shows a clef-sized glyph there)."""
    votes: dict[str, list] = {}
    incomplete = getattr(reader, "incomplete_systems", set())
    for si, system in enumerate(reader.systems):
        if si in incomplete:
            continue
        if slot < len(system):
            st = system[slot]
            name, sc, sc2 = glyph_clef(reader.page.binary, st.top, st.bottom, st.x0)
            if name:
                votes.setdefault(name, []).append((sc, sc - sc2))
    if not votes:
        return None
    name = max(votes, key=lambda n: (len(votes[n]), sum(v[0] for v in votes[n])))
    v = votes[name]
    return name, sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)
