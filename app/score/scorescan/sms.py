"""Second reader: gregology/sheet-music-scanner (MIT; U-Net staff finder + per-staff CTC reader, 7.8M weights) as an engine
for *single-voice staves*, and the glue that lets ``vote.py`` use it as the second reader next to copista.

Why: copista and homr share most of their errors, so their vote gained 0.1 point.  This reader was trained
differently (rendered photos only; reads position tokens, not pitches) and fails differently.  Its own card sets the limits,
and they are enforced here, not left to the caller:

  * one line of music per staff, no two voices on one staff, no lyrics;
  * clefs G2, G2_8vb, F4, C3, C4 only (no C1 / C2).

What is in this module (no torch needed; the network runs in ``sms_worker.py`` inside the sheet-music-scanner environment):

  ``positions_to_pitches``   the reader's position tokens (``note-S3_4``, ``acc-#``) -> pitch tokens, with clef, key and
                             the measure's accidentals applied (the same rules as the model's own ``tokens.to_pitches``,
                             which the tests compare against when the environment is there)
  ``lines_to_musicxml``      the page's lines (top to bottom) -> MusicXML, one ``<part>`` per slot, systems joined
  ``SmsBackend``             ``omr.register_backend("sms", ...)``: image -> MusicXML through the worker process
  ``eligible_slots``         which staff slots may be read by it at all, given copista's tree (single voice, supported clef)

Environment: ``SMS_PYTHON`` interpreter of an environment with ``sheet_model`` (``pip install
git+https://github.com/gregology/sheet-music-scanner-model``) and torch; ``SMS_MODEL_DIR`` folder with config.json,
vocabulary.json, reader.safetensors, finder.safetensors (default: download ``gregology/sheet-music-scanner`` at the commit of tag v1.0, ``pins.READER_REVISION``).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from lxml import etree

from . import musicxml as mx
from . import omr

DIVISIONS = 48  # divisions per quarter of the MusicXML written: the unit ``vote.D`` (every duration of a voted tree divides it)
SUPPORTED_CLEFS = {"G2", "G2_8vb", "F4", "C3", "C4"}  # the card's list; anything else is never read with this engine
C_CLEFS_BY_GLYPH = {"C1", "C2"}  # not on the card: read right (positions) but named wrong; allowed only when the app's glyph classifier names them confidently
CONFUSED_WITH = {"C1": {"G2"}, "C2": {"C3"}}  # what the reader writes for them (measured on drawn staves)
GLYPH_CONFIDENT = (0.6, 0.12)  # correlation and margin of ``clef.glyph_clef``: 959 of 959 right on dev
CLEF_RE = re.compile(r"(?:clef-)?([GFC])([1-5])(_8vb)?$")
KEY_RE = re.compile(r"key-(0|[1-7][#b])$")
TIME_RE = re.compile(r"time-(\d+)/(\d+)$")
TIME_SYMBOLS = {"time-C": (4, 4), "time-C|": (2, 2)}  # common time and cut time: the only time tokens of the reader's vocabulary that are not n/m
BARLINES = {"barline", "barline-double", "barline-end", "repeat-end", "repeat-start"}
CLEF_NOTE = {"G": 32, "F": 24, "C": 28}  # steps above C0 of the note each clef names: G4, F3, C4
SHARP_ORDER = "fcgdaeb"
STEPS = "cdefgab"
DRAWN = {"##": 2, "#": 1, "n": 0, "b": -1, "bb": -2}
TYPES = {1: "whole", 2: "half", 4: "quarter", 8: "eighth", 16: "16th", 32: "32nd", 64: "64th"}


class SmsError(omr.OMRError):
    pass


# ----------------------------------------------------------------------------- tokens


def tuplet_length(text: str) -> Fraction:
    """Length in quarters of a duration token such as ``8``, ``4.``, ``8:3`` (triplet eighth), ``16:5/4``.  A tuplet's number
    alone means that many in the time of the power of two below it (the reader's convention)."""
    base, _, tup = text.partition(":")
    dots = base.count(".")
    value = Fraction(4, int(base.rstrip("."))) * (2 - Fraction(1, 2 ** dots))
    if tup:
        count, _, of = tup.partition("/")
        count = int(count)
        if count <= 0 or (of and int(of) <= 0):
            raise ValueError(text)
        value *= Fraction(int(of) if of else 2 ** (count.bit_length() - 1), count)
    return value


def clef_bottom(clef: str) -> int:
    """Steps above C0 of the staff's bottom line under a clef token (``clef-G2``, ``clef-G2_8vb``): the 8vb clef sounds an octave lower."""
    m = CLEF_RE.match(clef)
    if not m:
        raise SmsError(f"not a clef token: {clef!r}")
    return CLEF_NOTE[m.group(1)] - 2 * (int(m.group(2)) - 1) - (7 if m.group(3) else 0)


def parse_time(token: str) -> tuple[int, int]:
    """The (beats, beat type) of a ``time-`` token: ``time-3/4``, ``time-C`` (4/4), ``time-C|`` (2/2); anything else is an error (a time token that was ignored left
    the bars of a whole page without a time signature)."""
    if token in TIME_SYMBOLS:
        return TIME_SYMBOLS[token]
    m = TIME_RE.match(token)
    if not m:
        raise SmsError(f"unknown time token {token!r}")
    return int(m.group(1)), int(m.group(2))


def key_alter(sharps: int, step: str) -> int:
    if sharps > 0:
        return 1 if step in SHARP_ORDER[:sharps] else 0
    return -1 if step in SHARP_ORDER[::-1][:-sharps] else 0


def place_steps(name: str) -> int:
    """``L1``..``L5`` lines from the bottom, ``S1``..``S4`` the spaces between, ``S0``/``S5`` outside, ``L0``, ``L6``.. ledger lines."""
    if not re.fullmatch(r"[LS]-?\d+", name):
        raise ValueError(name)
    n = int(name[1:])
    return 2 * (n - 1) if name[0] == "L" else 2 * n - 1


@dataclass
class State:
    """What a line inherits from the line before it on the same slot (a system's first measure repeats the clef and key; the time
    signature is printed once)."""
    clef: str | None = None
    key: int = 0
    time: tuple | None = None


def positions_to_pitches(tokens: list[str], state: State | None = None) -> list[str]:
    """Position tokens as pitch tokens (``note-A4_4``, flats written ``b``): each place on the staff named under the clef, altered by
    the accidental drawn before it, by an earlier one in the measure, by the note it is tied from, or by the key.  ``state`` carries
    clef and key over from the previous line and is updated.  A note before any clef was seen raises: reading it in some default
    clef would be a silent guess."""
    st = state or State()
    out: list[str] = []
    marked: dict[int, int] = {}
    pending = None
    last = None
    opening: dict[int, int] = {}
    held: dict[int, int] = {}
    stacked = False
    for token in tokens:
        kind, _, rest = token.partition("-")
        if kind == "acc":
            if rest not in DRAWN:
                raise SmsError(f"unknown accidental token {token!r}")
            pending = DRAWN[rest]
            continue
        if kind in ("note", "grace"):
            if st.clef is None:
                raise SmsError(f"note token {token!r} before any clef was read on the line")
            place, _, long = rest.partition("_")
            try:
                count = clef_bottom(st.clef) + place_steps(place)
            except ValueError:
                raise SmsError(f"unreadable place in {token!r}") from None
            step = STEPS[count % 7]
            if kind == "note" and not stacked:
                held, opening = opening, {}
            if pending is not None:
                alter = pending
            elif kind == "note" and count in held:
                alter = held[count]
            else:
                alter = marked.get(count, key_alter(st.key, step))
            if kind == "note" or pending is not None:
                marked[count] = alter
            last = (count, alter)
            pending, stacked = None, False
            out.append(f"{kind}-{step.upper()}{'#' * alter if alter > 0 else 'b' * -alter}{count // 7}_{long}")
            continue
        pending = None
        stacked = token == "chord"
        if token == "tie":
            if last is not None:
                opening[last[0]] = last[1]
        elif kind == "clef":
            if not CLEF_RE.match(token):
                raise SmsError(f"unknown clef token {token!r}")
            st.clef = token[5:]
        elif kind == "key":
            if not KEY_RE.match(token):
                raise SmsError(f"unknown key token {token!r}")
            st.key = 0 if rest == "0" else int(rest[:-1]) * (1 if rest[-1] == "#" else -1)
        elif kind == "time":
            st.time = parse_time(token)
        elif token in BARLINES:
            marked = {}
        out.append(token)
    return out


# ----------------------------------------------------------------------------- tokens -> MusicXML


@dataclass
class Ev:
    kind: str  # "note" | "rest" | "grace" | "measure-rest"
    pitch: tuple | None = None  # (step, alter, octave)
    quarters: Fraction = Fraction(0)
    chord: bool = False
    tie_start: bool = False
    tie_stop: bool = False
    typ: str | None = None
    dots: int = 0
    tuplet: tuple | None = None  # (actual, normal)


def _parse_pitch(p: str) -> tuple:
    m = re.fullmatch(r"([A-G])(#*|b*)(\d+)", p)
    if not m:
        raise SmsError(f"unreadable pitch {p!r}")
    return m.group(1), len(m.group(2)) * (-1 if m.group(2).startswith("b") else 1), int(m.group(3))


def _duration(text: str) -> tuple[Fraction, str | None, int, tuple | None]:
    base, _, tup = text.partition(":")
    n = int(base.rstrip("."))
    tuplet = None
    if tup:
        a, _, b = tup.partition("/")
        a = int(a)
        tuplet = (a, int(b) if b else 2 ** (a.bit_length() - 1))
    return tuplet_length(text), TYPES.get(n), base.count("."), tuplet


@dataclass
class Bar:
    events: list = field(default_factory=list)
    multirest: int = 0  # >0: this entry stands for that many whole-measure rests
    clef: str | None = None
    key: int | None = None
    time: tuple | None = None
    tremolo: bool = False


def split_bars(pitch_tokens: list[str]) -> list[Bar]:
    """Pitch tokens of one line -> bars.  Clef, key and time tokens before a bar's notes belong to that bar's attributes.  An end of the
    line without a barline closes the last bar when it holds anything (the printed barline at the system end is often unread)."""
    bars: list[Bar] = []
    cur = Bar()
    chord_next = False
    tremolo_pending = None  # index into cur.events of the first member of a tremolo pair
    digits = None
    toks = list(pitch_tokens) + ["<end>"]

    def close():
        nonlocal cur
        if cur.events or cur.multirest:
            bars.append(cur)
        cur = Bar(clef=None, key=None, time=None)

    last_note_ev: list = []  # the events of the last chord (to attach a tie)
    for token in toks:
        kind, _, rest = token.partition("-")
        if digits is not None and kind == "count" and rest.isdigit():
            digits += rest
            continue
        if digits is not None:
            n = int(digits) if 0 < len(digits) < 4 else 1
            cur.multirest = n
            close()
            digits = None
        if token == "multirest":
            close()  # a rest of several bars stands alone; whatever came before it without a barline is a bar of its own
            digits = ""
            continue
        if token == "<end>" or token in BARLINES:
            close()
            last_note_ev = []
            continue
        if kind == "clef":
            cur.clef = token[5:]
            continue
        if kind == "key":
            cur.key = 0 if rest == "0" else int(rest[:-1]) * (1 if rest[-1] == "#" else -1)
            continue
        if kind == "time":
            cur.time = parse_time(token)
            continue
        if token == "chord":
            chord_next = True
            continue
        if token == "tie":
            for ev in last_note_ev:
                ev.tie_start = True
            continue
        if token == "tremolo":
            # two notes (or chords) joined: each was written at the length of both together and sounds half of it
            for ev in last_note_ev:
                ev.quarters = ev.quarters / 2
                ev.typ, ev.dots, ev.tuplet = None, 0, None  # type is recomputed from the length below
            tremolo_pending = list(last_note_ev)
            cur.tremolo = True
            continue
        if kind == "note":
            pitch, _, long = rest.partition("_")
            q, typ, dots, tup = _duration(long)
            ev = Ev("note", _parse_pitch(pitch), q, chord=chord_next and bool(last_note_ev), typ=typ, dots=dots, tuplet=tup)
            if tremolo_pending is not None and not chord_next:
                ev.quarters = q / 2
                ev.typ, ev.dots, ev.tuplet = None, 0, None
            if not ev.chord:
                last_note_ev = []
            cur.events.append(ev)
            last_note_ev.append(ev)
            chord_next = False
            continue
        if kind == "grace":
            pitch, _, long = rest.partition("_")
            cur.events.append(Ev("grace", _parse_pitch(pitch), Fraction(0)))
            chord_next = False
            continue
        if kind == "rest":
            if rest == "measure":
                cur.events.append(Ev("measure-rest"))
            else:
                q, typ, dots, tup = _duration(rest)
                cur.events.append(Ev("rest", None, q, typ=typ, dots=dots, tuplet=tup))
            last_note_ev = []
            chord_next = False
            continue
        raise SmsError(f"unknown token {token!r}")
    # a tie leaves a chord member and is closed by the note of the same pitch in the next chord (across bars too)
    groups: list[list[Ev]] = []
    for b in bars:
        for ev in b.events:
            if ev.kind != "note":
                continue
            if ev.chord and groups:
                groups[-1].append(ev)
            else:
                groups.append([ev])
    for prev, g in zip(groups, groups[1:]):
        for ev in g:
            if any(p.tie_start and p.pitch == ev.pitch for p in prev):
                ev.tie_stop = True
    return bars


def _bar_quarters(bar: Bar) -> Fraction:
    total = Fraction(0)
    for ev in bar.events:
        if ev.kind in ("note", "rest") and not ev.chord:
            total += ev.quarters
    return total


def _typed(ev: Ev) -> tuple[str | None, int]:
    """MusicXML note type and dots for a length in quarters, when the token's own type was lost (tremolo halves)."""
    if ev.typ:
        return ev.typ, ev.dots
    q = ev.quarters
    for n, name in TYPES.items():
        base = Fraction(4, n)
        if q == base:
            return name, 0
        if q == base * Fraction(3, 2):
            return name, 1
    return None, 0


@dataclass
class SlotPart:
    slot: int
    bars: list = field(default_factory=list)  # [(Bar, clef, key, time)] clef/key/time in force


def _units(q: Fraction) -> int:
    """Duration in DIVISIONS units; a length that is not a whole number of them (a quintuplet) is rounded, and the bar then fails the
    vote's fill check on purpose rather than pretending to be exact."""
    return int(round(q * DIVISIONS))


def _clef_xml(parent, clef: str):
    m = CLEF_RE.match(clef)
    c = etree.SubElement(parent, "clef")
    etree.SubElement(c, "sign").text = m.group(1)
    etree.SubElement(c, "line").text = m.group(2)
    if m.group(3):
        etree.SubElement(c, "clef-octave-change").text = "-1"


def _write_note(m: etree._Element, ev: Ev, voice: int = 1, bar_units: int | None = None):
    n = etree.SubElement(m, "note")
    if ev.kind == "grace":
        etree.SubElement(n, "grace")
        step, alter, octave = ev.pitch
        p = etree.SubElement(n, "pitch")
        etree.SubElement(p, "step").text = step
        if alter:
            etree.SubElement(p, "alter").text = str(alter)
        etree.SubElement(p, "octave").text = str(octave)
        etree.SubElement(n, "voice").text = str(voice)
        return n
    if ev.chord:
        etree.SubElement(n, "chord")
    if ev.kind == "note":
        step, alter, octave = ev.pitch
        p = etree.SubElement(n, "pitch")
        etree.SubElement(p, "step").text = step
        if alter:
            etree.SubElement(p, "alter").text = str(alter)
        etree.SubElement(p, "octave").text = str(octave)
    elif ev.kind == "measure-rest":
        etree.SubElement(n, "rest", measure="yes")
    else:
        etree.SubElement(n, "rest")
    etree.SubElement(n, "duration").text = str(bar_units if ev.kind == "measure-rest" else _units(ev.quarters))
    if ev.tie_stop:
        etree.SubElement(n, "tie", type="stop")
    if ev.tie_start:
        etree.SubElement(n, "tie", type="start")
    etree.SubElement(n, "voice").text = str(voice)
    typ, dots = _typed(ev)
    if typ and ev.kind != "measure-rest":
        etree.SubElement(n, "type").text = typ
        for _ in range(dots):
            etree.SubElement(n, "dot")
    if ev.tuplet and ev.kind != "measure-rest":
        tm = etree.SubElement(n, "time-modification")
        etree.SubElement(tm, "actual-notes").text = str(ev.tuplet[0])
        etree.SubElement(tm, "normal-notes").text = str(ev.tuplet[1])
    if ev.tie_stop or ev.tie_start:
        nt = etree.SubElement(n, "notations")
        if ev.tie_stop:
            etree.SubElement(nt, "tied", type="stop")
        if ev.tie_start:
            etree.SubElement(nt, "tied", type="start")
    return n


LINES_FIELD = "sms-lines"


BAD_FIELD = "sms-unreadable-lines"
SLOTS_FIELD = "sms-slots"


def lines_to_musicxml(lines: list[list[str]], n_slots: int | None = None, strict: bool = False, slots: list | None = None) -> bytes:
    """The page's lines (each a list of the reader's position tokens, top to bottom) -> MusicXML with one ``<part>`` per slot.  A page of
    S systems with T staves each has S*T lines and is written with ``n_slots`` = T: line ``i`` goes to slot ``i % T`` and the systems join
    into one part per slot.  ``n_slots=None`` writes one part per line.  The tokens are kept in the file (``<miscellaneous-field
    name="sms-lines">``) so ``regroup`` can lay the same reading out for another slot count.  Raises ``SmsError`` when the line count
    does not divide into the slots: no staff is dropped or invented to make it fit.  A line that cannot be turned into notes (a note before any
    clef was read, an unknown token) raises ``SmsError`` when ``strict``; otherwise it contributes no bars and its index is recorded in the file
    (``bad_lines``), so its notes count as missing in any score and ``vote`` never reads that slot with this engine.
    ``slots``: the slot of every line (``None`` = the line is left out), e.g. from ``assign_lines`` (geometry); it replaces the ``i % n_slots``
    rule, which is only right for a page whose every system has the same staves and that the reader read completely."""
    if not lines:
        raise SmsError("the reader found no staff on the page")
    if slots is not None:
        if len(slots) != len(lines):
            raise SmsError(f"{len(slots)} slots for {len(lines)} lines")
        n = n_slots or (max((x for x in slots if x is not None), default=-1) + 1)
        if n < 1:
            raise SmsError("no line of the reader has a staff slot")
        slot_of = list(slots)
    else:
        n = n_slots or len(lines)
        if len(lines) % n:
            raise SmsError(f"the reader found {len(lines)} staves, which do not divide into {n} staves per system")
        slot_of = [i % n for i in range(len(lines))]
    states = [State() for _ in range(n)]
    per_slot: list[list[tuple]] = [[] for _ in range(n)]  # (Bar, clef, key, time in force at its start)
    bad: dict[int, str] = {}
    for i, toks in enumerate(lines):
        if slot_of[i] is None:
            continue
        st = states[slot_of[i]]
        before = State(st.clef, st.key, st.time)
        cl, ky, tm = st.clef, st.key, st.time  # carried from the previous line of the slot
        try:
            bars = split_bars(positions_to_pitches(toks, st))
        except SmsError as e:
            if strict:
                raise
            bad[i] = str(e)
            states[slot_of[i]] = before
            continue
        for b in bars:
            cl = b.clef or cl
            ky = b.key if b.key is not None else ky
            tm = b.time or tm
            per_slot[slot_of[i]].append((b, cl, ky, tm))
    root = etree.Element("score-partwise", version="3.1")
    ident = etree.SubElement(root, "identification")
    misc = etree.SubElement(ident, "miscellaneous")
    etree.SubElement(misc, "miscellaneous-field", name=LINES_FIELD).text = json.dumps(lines)
    etree.SubElement(misc, "miscellaneous-field", name=SLOTS_FIELD).text = json.dumps(slot_of)
    if bad:
        etree.SubElement(misc, "miscellaneous-field", name=BAD_FIELD).text = json.dumps(bad)
    pl = etree.SubElement(root, "part-list")
    for s in range(n):
        etree.SubElement(etree.SubElement(pl, "score-part", id=f"P{s + 1}"), "part-name").text = ""
    for s in range(n):
        part = etree.SubElement(root, "part", id=f"P{s + 1}")
        cur = (None, None, None)
        for b, cl, ky, tm in per_slot[s]:
            m = etree.SubElement(part, "measure", number=str(len(part) + 1))
            first = len(part) == 1
            if first or (cl, ky, tm) != cur:
                a = etree.SubElement(m, "attributes")
                if first:
                    etree.SubElement(a, "divisions").text = str(DIVISIONS)
                if first or ky != cur[1]:
                    etree.SubElement(etree.SubElement(a, "key"), "fifths").text = str(ky or 0)
                if tm and (first or tm != cur[2]):
                    t = etree.SubElement(a, "time")
                    etree.SubElement(t, "beats").text = str(tm[0])
                    etree.SubElement(t, "beat-type").text = str(tm[1])
                if cl and (first or cl != cur[0]):
                    _clef_xml(a, cl)
                cur = (cl, ky, tm)
            bar_units = _units(Fraction(4 * tm[0], tm[1])) if tm else 0
            if b.multirest:
                for k in range(b.multirest):
                    if k:
                        m = etree.SubElement(part, "measure", number=str(len(part) + 1))
                    _write_note(m, Ev("measure-rest"), bar_units=bar_units)
                continue
            for ev in b.events:
                _write_note(m, ev, bar_units=bar_units)
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", pretty_print=True)


def lines_of(xml: bytes) -> list[list[str]]:
    """The reader's tokens stored in a file made by ``lines_to_musicxml``."""
    root = etree.fromstring(xml)
    for f in root.iter("miscellaneous-field"):
        if f.get("name") == LINES_FIELD:
            return json.loads(f.text)
    raise SmsError("this MusicXML does not carry the reader's tokens (not made by lines_to_musicxml)")


def bad_lines(xml: bytes) -> dict[int, str]:
    """{line index: why} of the lines ``lines_to_musicxml`` could not turn into notes."""
    for f in etree.fromstring(xml).iter("miscellaneous-field"):
        if f.get("name") == BAD_FIELD:
            return {int(k): v for k, v in json.loads(f.text).items()}
    return {}


def slots_of(xml: bytes) -> list:
    """The slot each of the file's lines was written to (``None`` = left out)."""
    for f in etree.fromstring(xml).iter("miscellaneous-field"):
        if f.get("name") == SLOTS_FIELD:
            return json.loads(f.text)
    raise SmsError("this MusicXML does not carry the reader's slots (not made by lines_to_musicxml)")


def regroup(xml: bytes, n_slots: int) -> bytes:
    """The same reading laid out as ``n_slots`` staves per system (copista's staff count), systems joined into parts."""
    return lines_to_musicxml(lines_of(xml), n_slots)


# ----------------------------------------------------------------------------- eligibility


def eligible_slots(copista_tracks: list, glyph_clefs: dict | None = None) -> tuple[set, dict]:
    """Slots of copista's tree this engine may read: every bar of the staff holds one voice (no two voices with notes), the clef is one of
    the card's list.  Returns (slots, {slot: reason it is out}).  ``copista_tracks``: ``vote.read_tracks`` of the copista tree.
    ``glyph_clefs``: {slot: "C1" | "C2"} where the app's glyph classifier is confident of that clef (``confident_c_clefs``): the staff is then
    read by its positions under that clef whatever copista's label says (the reader names these clefs wrong but places the notes right)."""
    ok: set = set()
    out: dict = {}
    for t in copista_tracks:
        sign, line, octv = t.clef
        name = f"{sign}{line}" + ("_8vb" if (sign == "G" and octv < 0) else "")
        if glyph_clefs and t.slot in glyph_clefs:
            name = glyph_clefs[t.slot]
        if name not in SUPPORTED_CLEFS and not (glyph_clefs and t.slot in glyph_clefs):
            out[t.slot] = f"clef {name} is not on the reader's list ({sorted(SUPPORTED_CLEFS)})"
            continue
        if sign == "G" and line == 2 and octv > 0:
            out[t.slot] = "treble clef with 8va: not on the reader's list"
            continue
        two = sum(1 for b in t.bars if sum(1 for s in b.streams if s.notes()) > 1)
        if two:
            out[t.slot] = f"two voices on the staff in {two} bar(s): the reader has one line per staff"
            continue
        ok.add(t.slot)
    return ok, out


# ----------------------------------------------------------------------------- C1 / C2: the app's glyph classifier names the clef


def confident_c_clefs(glyphs: dict | None, read_clefs: dict | None = None) -> dict:
    """{slot: "C1" | "C2"} for the slots where the image's clef glyph is C1 or C2 with correlation and margin at the confident setting
    (``GLYPH_CONFIDENT``) and, if ``read_clefs`` ({slot: the clef the reader wrote on the staff, e.g. "G2"}) is given, the reader wrote
    the name it is known to give that clef (C1 -> G2, C2 -> C3).  Any other disagreement leaves the staff to copista: it is not known
    which of the two is right."""
    out: dict = {}
    for slot, g in (glyphs or {}).items():
        if not g:
            continue
        name, corr, margin = g
        if name not in C_CLEFS_BY_GLYPH or corr < GLYPH_CONFIDENT[0] or margin < GLYPH_CONFIDENT[1]:
            continue
        if read_clefs is not None and read_clefs.get(slot) not in CONFUSED_WITH[name] | {name}:
            continue
        out[slot] = name
    return out


def first_clefs(lines: list[list[str]], slots: list) -> dict:
    """{slot: the clef (``G2``...) of the first clef token read on that slot's lines}."""
    out: dict = {}
    for toks, slot in zip(lines, slots):
        if slot is None or slot in out:
            continue
        for t in toks:
            if t.startswith("clef-"):
                out[slot] = t[5:]
                break
    return out


def set_slot_clefs(lines: list[list[str]], slots: list, clefs: dict) -> list[list[str]]:
    """The lines with every clef token of the slots in ``clefs`` ({slot: "C1"}) replaced; positions are untouched."""
    out = []
    for toks, slot in zip(lines, slots):
        if slot in clefs:
            toks = [f"clef-{clefs[slot]}" if t.startswith("clef-") else t for t in toks]
        out.append(toks)
    return out


# ----------------------------------------------------------------------------- which line of the reader is which staff of the page


@dataclass
class Assignment:
    slots: list  # per reader line: staff slot (index in the system) or None
    systems: list  # per reader line: system index or None
    reasons: list = field(default_factory=list)  # [(line index | None, why)] lines and systems left out, and why
    mode: str = "geometry"  # "geometry" (same pixels as the layout) | "order" (another picture of the page: counts must agree)
    n_systems: int = 0

    def used(self) -> int:
        return sum(1 for x in self.slots if x is not None)


def systems_of(page, n_slots: int) -> tuple[list, list]:
    """The staves of ``page`` (a ``layout.Page``; top to bottom) grouped into systems, and a note on every system that is not usable: the image's
    own system lines (``layout.joined_groups``) when every system holds ``n_slots`` staves, else, if no system line was seen at all (every staff
    alone, as on a photographed part or a scan with faint lines), the consecutive chunks of ``n_slots`` that the lyric step uses too
    (``layout.group_systems``), else the groups as drawn, of which only the ones with exactly ``n_slots`` staves are usable (an ossia or a
    cue staff makes a system longer; a tacet staff makes it shorter): returns ([[Staff]...], [(system index, why)])."""
    from . import layout

    staves = sorted(page.staves, key=lambda st: st.top)
    if n_slots == 1:   # one staff per system: nothing to group (and a dark edge strip must not "join" them)
        return [[st] for st in staves], []
    groups = layout.joined_groups(page)
    if all(len(g) == n_slots for g in groups):
        return groups, []
    if all(len(g) == 1 for g in groups) and n_slots > 1 and len(staves) % n_slots == 0:
        return [staves[i:i + n_slots] for i in range(0, len(staves), n_slots)], []
    bad = [(k, f"system {k + 1} has {len(g)} staves on the page, the score has {n_slots} per system (ossia, cue or tacet staff?)")
           for k, g in enumerate(groups) if len(g) != n_slots]
    return groups, bad


def system_sizes(read: dict, gray) -> list:
    """The number of staves in each system the picture shows (``layout.joined_groups`` over the reader's own staves): all 1 means no system line, brace or
    joining barline is drawn anywhere on the page (a single line of music, a part), whatever another engine believes."""
    import cv2

    from . import layout

    staves = [layout.Staff([int(round(y)) for y in l["box"]["ys"]], int(l["box"]["x0"]), int(l["box"]["x1"])) for l in read["lines"]]
    if not staves:
        return []
    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    return [len(x) for x in layout.joined_groups(layout.Page(g, layout._binarize(g), staves, 0.0))]


def assign_lines(read: dict, gray, n_slots: int) -> Assignment:
    """Which staff slot (system and index in the system) each line of the reader is, by geometry: the reader's own staves (its finder's five
    lines per staff, in the pixels of ``gray``, the picture it read) are grouped into systems by what the picture shows between them
    (``systems_of``: the system line / brace / barline drawn through the gap), and a staff's slot is its place in its system.  Nothing is
    taken from the order of the list: a system that does not have exactly ``n_slots`` staves (an ossia or cue staff the reader found, a staff
    it missed) is left out whole and recorded, and so is a line whose box is not a staff (not five lines apart evenly).  ``n_slots`` is the
    number of staves per system of the other engine's tree.  Works for any picture of the page (the raw photo as well as the straightened one):
    the layout's own staff finder is not needed, so a staff it misses does not matter."""
    import numpy as np

    from . import layout

    lines = read["lines"]
    a = Assignment([None] * len(lines), [None] * len(lines), [], "geometry", 0)
    staves, idx = [], []
    for j, ln in enumerate(lines):
        b = ln["box"]
        ys = b["ys"]
        gaps = np.diff(ys)
        if len(ys) != 5 or (gaps <= 0).any() or gaps.max() > 1.5 * gaps.min():
            a.reasons.append((j, f"line {j + 1} of the reader has no regular five-line staff box"))
            continue
        staves.append(layout.Staff([int(round(y)) for y in ys], int(b["x0"]), int(b["x1"])))
        idx.append(j)
    if not staves:
        return a
    g = gray if gray.ndim == 2 else __import__("cv2").cvtColor(gray, __import__("cv2").COLOR_BGR2GRAY)
    page = layout.Page(g, layout._binarize(g), staves, 0.0)
    groups, bad = systems_of(page, n_slots)
    a.n_systems = len(groups)
    a.reasons.extend((None, why) for _k, why in bad)
    bad_sys = {k for k, _ in bad}
    where = {id(st): (k, j) for k, grp in enumerate(groups) for j, st in enumerate(grp)}
    for st, j in zip(staves, idx):
        k, slot = where[id(st)]
        if k in bad_sys:
            continue
        a.slots[j], a.systems[j] = slot, k
    return a


# ----------------------------------------------------------------------------- what the reader read, how good, which picture is better


def count_bars(tokens: list[str]) -> int:
    """Bars on a line of tokens: the barlines, plus the open bar at the end of the line when it holds anything."""
    n = 0
    open_bar = False
    for t in tokens:
        if t in BARLINES:
            n += 1
            open_bar = False
        elif t.startswith(("note-", "rest-", "chord", "multirest", "grace-")):
            open_bar = True
    return n + (1 if open_bar else 0)


def read_quality(read: dict) -> dict:
    """What can be said about a reading without the answer: staves found, bars, bars whose notes add up (the reader's own arithmetic check;
    ``failed`` of them did not), the reader's mean confidence in the tokens it wrote.  ``bars_ok`` is the number to compare two readings of
    the same page by: it rises when more music is found and when it is read better."""
    lines = read["lines"]
    bars = sum(count_bars(l["checked"]) for l in lines)
    sure = [x for l in lines for x in l["sure"]]
    failed = min(int(read.get("failed", 0)), bars)
    return {"staves": len(lines), "bars": bars, "failed": failed, "bars_ok": bars - failed, "sure": round(sum(sure) / len(sure), 4) if sure else 0.0}


def better_read(a: dict | None, b: dict | None) -> int:
    """0 if reading ``a`` of the page is the better one, 1 if ``b``: more bars that add up; with equal numbers, the higher confidence; ``None`` (nothing
    read) loses.  Both ``None`` -> 0 (the caller sees it has nothing)."""
    if a is None:
        return 1 if b is not None else 0
    if b is None:
        return 0
    qa, qb = read_quality(a), read_quality(b)
    return 1 if (qb["bars_ok"], qb["sure"]) > (qa["bars_ok"], qa["sure"]) else 0


# ----------------------------------------------------------------------------- the engine process


def _python() -> str:
    return os.environ.get("SMS_PYTHON") or sys.executable


def inprocess() -> bool:
    """The reader runs in this process (the ZeroGPU Space, which bundles it) instead of in an ``SMS_PYTHON`` subprocess."""
    return os.environ.get("SCORESCAN_ENGINE_INPROCESS") == "1" and not os.environ.get("SMS_PYTHON")


class SmsBackend(omr.Backend):
    """image -> MusicXML of the page's staves, one ``<part>`` per staff found (top to bottom).  Single-voice staves only; whether a staff
    is single-voice is decided by the caller from the other engine's tree (``eligible_slots``); this class cannot know.  Two ways to run:
    a short subprocess per call in ``SMS_PYTHON`` (model load ~1 s, then ~0.35 s per staff on 2 CPU threads), or, with
    ``SCORESCAN_ENGINE_INPROCESS=1`` and no ``SMS_PYTHON`` (the ZeroGPU Space), in this process with the model loaded once, the read
    wrapped in ``inprocess_decorator`` (``spaces.GPU``) when one is set and read on the CPU when the GPU call is refused."""
    name = "sms"
    license = "MIT (code and weights: gregology/sheet-music-scanner)"
    inprocess_decorator = None  # the Space sets spaces.GPU(...) here
    _scanner = None
    _decorated_fn = None
    _cpu_scanner = None

    def available(self) -> tuple[bool, str]:
        if inprocess():
            import importlib.util

            return (True, "ok") if importlib.util.find_spec("sheet_model") else (False, "sheet_model is not installed in this environment")
        py = _python()
        if not Path(py).exists():
            return False, f"interpreter {py} not found (set SMS_PYTHON)"
        return True, "ok"

    # -- in process
    @classmethod
    def scanner(cls, device: str | None = None):
        """The model, loaded once (weights from the Hugging Face Hub, or ``SMS_MODEL_DIR``).  Call at import time on a ZeroGPU Space."""
        if cls._scanner is None:
            from sheet_model.hub import REPO, load

            from .pins import READER_REVISION
            cls._scanner = load(os.environ.get("SMS_MODEL_DIR") or REPO, READER_REVISION, device or os.environ.get("SCORESCAN_DEVICE") or None)
        return cls._scanner

    @classmethod
    def _cpu(cls):
        if cls._cpu_scanner is None:
            from sheet_model.hub import REPO, load

            from .pins import READER_REVISION
            cls._cpu_scanner = load(os.environ.get("SMS_MODEL_DIR") or REPO, READER_REVISION, "cpu")
        return cls._cpu_scanner

    @classmethod
    def _decorated(cls):
        if cls._decorated_fn is None:
            from . import sms_worker

            sc = cls.scanner()

            def on_gpu(images):
                import time as _t

                t = _t.perf_counter()
                out = [sms_worker.read_image(sc, im) for im in images]
                return out, _t.perf_counter() - t

            cls._decorated_fn = cls.inprocess_decorator(on_gpu)
        return cls._decorated_fn

    def _read_inprocess(self, images: list) -> list[dict]:
        import time as _t

        from . import sms_worker, timing

        t0 = _t.perf_counter()
        if self.inprocess_decorator is None:
            reads = [sms_worker.read_image(self.scanner(), str(im)) for im in images]
            return [{**r, "timings": {**r["timings"], "device": r["device"]}} for r in reads]
        try:
            reads, inner = self._decorated()([str(im) for im in images])
        except Exception as e:  # noqa: BLE001 - only a GPU refusal is turned into a CPU read; anything else is a real failure
            if not omr.CopistaServerBackend.is_gpu_refusal(e):
                raise
            print(f"ZeroGPU refused the reader's call ({type(e).__name__}: {str(e)[:200]}); reading on the CPU", file=sys.stderr, flush=True)
            reads = [sms_worker.read_image(self._cpu(), str(im)) for im in images]
            return [{**r, "timings": {**r["timings"], "gpu_fallback": f"{type(e).__name__}: {str(e)[:120]}"}} for r in reads]
        total = _t.perf_counter() - t0
        timing.add("sms_gpu_wait", max(0.0, total - inner))
        timing.add("sms_gpu_work", inner)
        return [{**r, "timings": {**r["timings"], "gpu_wait": round(max(0.0, total - inner), 3), "gpu_work": round(inner, 3)}} for r in reads]

    # -- subprocess
    def read_images(self, images: list, timeout: float | None = None) -> list[dict]:
        """One reading (``{"lines": [...], ...}``) per image, one model load for all of them."""
        ok, why = self.available()
        if not ok:
            raise omr.OMRError(f"backend sms unavailable: {why}")
        if inprocess():
            return self._read_inprocess(images)
        timeout = timeout or float(os.environ.get("SCORESCAN_OMR_TIMEOUT", "900"))
        worker = Path(__file__).with_name("sms_worker.py")
        with tempfile.TemporaryDirectory(prefix="scorescan_sms_") as td:
            out = Path(td) / "lines.json"
            cmd = [_python(), str(worker), "--out", str(out), "--threads", os.environ.get("SMS_THREADS", "2")]
            for im in images:
                cmd += ["--image", str(im)]
            if os.environ.get("SMS_MODEL_DIR"):
                cmd += ["--model", os.environ["SMS_MODEL_DIR"]]
            env = {**os.environ, "TMPDIR": td, "OMP_NUM_THREADS": os.environ.get("SMS_THREADS", "2")}
            names = ", ".join(Path(i).name for i in images)
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
            except subprocess.TimeoutExpired as e:
                raise omr.OMRError(f"sms timed out after {timeout:.0f}s on {names}") from e
            if p.returncode != 0:
                raise omr.OMRError(f"sms exited with code {p.returncode} on {names}: {(p.stderr or p.stdout)[-1500:]}")
            if not out.exists():
                raise omr.OMRError(f"sms exited 0 but wrote nothing for {names}")
            data = json.loads(out.read_text())
            return data["reads"] if "reads" in data else [data]

    def read_lines(self, image: Path, timeout: float | None = None) -> dict:
        return self.read_images([image], timeout)[0]

    def recognize(self, image: Path) -> bytes:
        return self.recognize_timed(image)[0]

    def recognize_timed(self, image: Path, sp: float | None = None) -> tuple[bytes, dict]:
        data = self.read_lines(image)
        lines = [l["checked"] for l in data["lines"]]
        try:
            xml = lines_to_musicxml(lines)
        except SmsError as e:
            raise omr.OMRError(f"sms on {Path(image).name}: {e}") from e
        return xml, data.get("timings", {})


omr.register_backend("sms", SmsBackend)
