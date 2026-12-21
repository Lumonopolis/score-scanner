"""Choir layouts: closed score (SATB on two staves), open score (one staff per voice), SATB + piano reduction.

OMR engines return one part per printed staff. For a choir that is not what rehearsal tracks need: a hymn prints
S+A on the treble staff and T+B on the bass staff. This module

  * decides which layout a score has (``decide``): from page evidence (voice names printed in the left margin,
    lyric lines under the staves), the clefs and staff structure, or an explicit hint from the user;
  * splits every closed-score staff into an upper and a lower voice (``apply``), and returns a new score-partwise
    tree with one single-voice part per voice (named Soprano, Alto, Tenor, Bass when the layout matches) and the
    accompaniment parts untouched.

How the two voices of a staff are separated (per staff and measure, so a wrong guess in one bar does not spread):

  1. Streams: notes with the same ``<voice>`` number are one stream (a ``<backup>`` that returns to an earlier time
     starts a parallel stream even if the engine reused the number).
  2. Two streams: the one with up stems is the upper voice, or, when the stems do not tell, the one that is higher
     on average where both sound. More than two streams are merged into the two by pitch.
  3. One stream: chords (two or more pitches on a shared stem) give the top note to the upper voice and the bottom
     note to the lower voice. A single note where the other voice has no note (and no rest) is a unison: both voices
     get it. The count of such bars is reported, because an engine that missed the second voice looks the same.
  4. In a bar where one stream is chorded and the other voice has nothing at that moment (shared stem inside
     a bar that otherwise has two voices) the chord is split the same way.

Nothing is dropped silently: ``SplitReport`` counts every bar by the case that applied.
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction

from lxml import etree

# ----------------------------------------------------------------------------- names

VOICE_NAMES = ["Soprano", "Alto", "Tenor", "Bass"]
_WORDS = {
    "Soprano": r"sopran[oa]?|sopraano|soprani|sop|descant|treble",
    "Alto": r"alto|alt|altto|alti|contralto|contr",
    "Tenor": r"tenor[ei]?|ténor|tenori|ten",
    "Bass": r"bass[oi]?|basse|bassi|bas",
}
_LETTERS = {"S": "Soprano", "A": "Alto", "T": "Tenor", "B": "Bass"}
_KEYBOARD = re.compile(r"piano|klavier|keyboard|organ|orgel|accomp|pianoforte|clavier|cembalo|harp|reduction|"
                       r"pf\b|urut|piano", re.I)
GENERIC_NAME = re.compile(r"^\s*(part\s*\d*|p\d+|staff\s*\d*|voice\s*\d*|\s*)$", re.I)


def parse_label(text: str) -> list[str]:
    """Voice names in a printed staff label: 'Soprano.' -> [Soprano]; 'S. A.' -> [Soprano, Alto]; 'T B' -> [Tenor, Bass].

    Empty list when the text is not a voice label (a title, a tempo word, noise). Single letters count only when
    the whole label is made of voice letters, so 'Allegro' is not read as Alto.
    """
    t = re.sub(r"[^\w\s/&+.\-]", " ", text, flags=re.UNICODE).strip()
    if not t:
        return []
    low = t.lower()
    toks = [x for x in re.split(r"[\s/&+.\-]+", low) if x]
    found = []
    for tok in toks:
        for name, rx in _WORDS.items():
            if re.fullmatch(rx, tok):
                found.append(name)
                break
        else:
            found = []
            break
    if found:
        return list(dict.fromkeys(found))
    letters = [x.upper() for x in re.split(r"[\s/&+.\-]+", t) if x]
    if letters and all(x in _LETTERS for x in letters):
        return list(dict.fromkeys(_LETTERS[x] for x in letters))
    glued = re.sub(r"[^A-Za-z]", "", t)
    for name, rx in _WORDS.items():  # OCR sometimes splits one word ("Ba $s.")
        if len(glued) >= 3 and re.fullmatch(rx, glued.lower()):
            return [name]
    if 2 <= len(glued) <= 4 and all(c in "SATB" for c in glued) and glued == glued.upper():
        return list(dict.fromkeys(_LETTERS[c] for c in glued))
    return []


def is_keyboard_label(text: str) -> bool:
    return bool(_KEYBOARD.search(text or ""))


# ----------------------------------------------------------------------------- reading a part into events


@dataclass
class Ev:
    onset: int  # divisions of the measure's own divisions value
    dur: int
    midi: int | None  # None: rest
    voice: int
    line: int  # incremented at every <backup>: notes written in one forward pass share a line
    stem: str | None
    chord: bool  # this note is a chord member (not the first of its chord)
    el: etree._Element
    staff: int = 1


@dataclass
class StaffRef:
    part: int
    staff: int  # 1-based inside the part
    slot: int  # staff index inside a system (image order)
    clef: str  # "G", "G8", "C", "F"
    name: str  # name from the engine, "" if generic
    polyphonic: bool = False
    single_line: bool = False  # one note at a time (no chords, one voice) within a singer's range (two octaves): a vocal line
    voice_like: bool = False  # two voices in most bars and never more than two notes sounding together: a choir staff, not a keyboard


def _midi(note: etree._Element) -> int | None:
    p = note.find("pitch")
    if p is None:
        return None
    step = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[p.findtext("step")]
    return (int(p.findtext("octave")) + 1) * 12 + step + int(float(p.findtext("alter") or 0))


def part_staves(part: etree._Element) -> int:
    return max([int(s.text) for s in part.findall(".//attributes/staves")] + [1])


def clef_class(part: etree._Element, staff: int) -> str:
    """G, G8 (treble with an octave sign: tenor), C or F, from the first clef of the staff."""
    for c in part.iter("clef"):
        n = int(c.get("number", "1"))
        if n == staff:
            sign = (c.findtext("sign") or "G").upper()
            octv = int(c.findtext("clef-octave-change") or 0)
            if sign == "G" and octv < 0:
                return "G8"
            return sign if sign in ("G", "F", "C") else "G"
    return "G"


def read_measure(measure: etree._Element) -> list[Ev]:
    """All notes and rests of a measure in time order with onsets (divisions)."""
    cur = 0
    last_onset = 0
    line = 0
    out: list[Ev] = []
    for el in measure:
        if el.tag == "note":
            dur = int(el.findtext("duration") or 0)
            is_chord = el.find("chord") is not None
            if el.find("grace") is not None:
                continue
            onset = last_onset if is_chord else cur
            if not is_chord:
                last_onset = cur
                onset = cur
                cur += dur
            out.append(Ev(onset, dur, _midi(el), int(el.findtext("voice") or 1), line, el.findtext("stem"),
                          is_chord, el, int(el.findtext("staff") or 1)))
        elif el.tag == "backup":
            cur -= int(el.findtext("duration") or 0)
            line += 1
        elif el.tag == "forward":
            cur += int(el.findtext("duration") or 0)
    return out


# ----------------------------------------------------------------------------- splitting one staff-measure


@dataclass
class SplitReport:
    measures: int = 0
    two_streams: int = 0
    chord_split: int = 0
    unison_filled: int = 0
    merged_streams: int = 0
    stem_decided: int = 0
    pitch_decided: int = 0
    unison_measures: list = field(default_factory=list)  # measure numbers (1-based, within the page)
    clipped_overlaps: int = 0
    per_staff: dict = field(default_factory=dict)

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class Stream:
    key: tuple
    evs: list[Ev]

    @property
    def pitched(self):
        return [e for e in self.evs if e.midi is not None]

    @property
    def mean(self):
        p = [e.midi for e in self.pitched]
        return sum(p) / len(p) if p else None

    @property
    def stem(self):
        s = [e.stem for e in self.pitched if e.stem in ("up", "down")]
        if not s:
            return None
        return "up" if s.count("up") > s.count("down") else "down" if s.count("down") > s.count("up") else None

    @property
    def span(self):
        return (min(e.onset for e in self.evs), max(e.onset + e.dur for e in self.evs))


def _streams(evs: list[Ev]) -> list[Stream]:
    by: dict[tuple, list[Ev]] = {}
    for e in evs:
        by.setdefault((e.voice, e.line), []).append(e)
    streams = [Stream(k, v) for k, v in by.items()]
    # same voice number on different lines that do not overlap in time is one stream (engine wrote it in two runs)
    merged: list[Stream] = []
    for s in sorted(streams, key=lambda s: (s.key[0], s.span[0])):
        for m in merged:
            if m.key[0] == s.key[0] and (s.span[0] >= m.span[1] or s.span[1] <= m.span[0]):
                m.evs.extend(s.evs)
                m.evs.sort(key=lambda e: e.onset)
                break
        else:
            merged.append(s)
    return merged


def _top_by_onset(s: Stream) -> dict[int, int]:
    d: dict[int, int] = {}
    for e in s.pitched:
        d[e.onset] = max(d.get(e.onset, -1), e.midi)
    return d


def _order_two(a: Stream, b: Stream, rep: SplitReport) -> tuple[Stream, Stream]:
    """Return (upper, lower)."""
    sa, sb = a.stem, b.stem
    if sa and sb and sa != sb:
        rep.stem_decided += 1
        return (a, b) if sa == "up" else (b, a)
    ta, tb = _top_by_onset(a), _top_by_onset(b)
    common = [o for o in ta if o in tb]
    if common:
        diff = sum(ta[o] - tb[o] for o in common)
        if diff != 0:
            rep.pitch_decided += 1
            return (a, b) if diff > 0 else (b, a)
    ma, mb = a.mean, b.mean
    rep.pitch_decided += 1
    if ma is None or mb is None:
        return (a, b) if a.key <= b.key else (b, a)
    return (a, b) if ma >= mb else (b, a)


@dataclass
class VNote:
    onset: int
    dur: int
    el: etree._Element  # template element (copied on output)


def _sounding_at(evs: list[Ev], t: int) -> bool:
    return any(e.onset <= t < e.onset + max(e.dur, 1) for e in evs)


def split_measure(evs: list[Ev], rep: SplitReport, number: int) -> tuple[list[VNote], list[VNote]]:
    """Notes of one staff-measure -> (upper voice notes, lower voice notes). Rests are not returned (gaps become rests)."""
    rep.measures += 1
    notes = [e for e in evs if e.midi is not None]
    if not notes:
        return [], []
    streams = [s for s in _streams(evs) if s.pitched]
    upper: list[Ev] = []
    lower: list[Ev] = []
    if len(streams) >= 3:
        rep.merged_streams += 1
        streams.sort(key=lambda s: -(s.mean or 0))
        hi, lo = streams[0], streams[-1]
        up_s, lo_s = [hi], [lo]
        for mid in streams[1:-1]:
            (up_s if abs(mid.mean - hi.mean) <= abs(mid.mean - lo.mean) else lo_s).append(mid)
        for s in up_s:
            upper.extend(s.evs)
        for s in lo_s:
            lower.extend(s.evs)
        rep.two_streams += 1
    elif len(streams) == 2:
        rep.two_streams += 1
        u, l = _order_two(streams[0], streams[1], rep)
        upper.extend(u.evs)
        lower.extend(l.evs)
    else:
        upper.extend(streams[0].evs)  # one stream; the lower voice is derived below
    other_has = lambda t, pool: _sounding_at([e for e in pool if e.midi is not None], t)

    def chords_of(pool):
        g: dict[int, list[Ev]] = {}
        for e in pool:
            if e.midi is not None:
                g.setdefault(e.onset, []).append(e)
        return g

    up_out: list[VNote] = []
    lo_out: list[VNote] = []
    used_chord = used_unison = False
    if not lower:  # single stream
        for t, g in sorted(chords_of(upper).items()):
            g.sort(key=lambda e: -e.midi)
            if len(g) >= 2:
                used_chord = True
                up_out.append(VNote(t, g[0].dur, g[0].el))
                lo_out.append(VNote(t, g[-1].dur, g[-1].el))
            else:
                used_unison = True
                up_out.append(VNote(t, g[0].dur, g[0].el))
                lo_out.append(VNote(t, g[0].dur, g[0].el))
    else:
        cu, cl = chords_of(upper), chords_of(lower)
        for t, g in sorted(cu.items()):
            g.sort(key=lambda e: -e.midi)
            if len(g) >= 2 and not other_has(t, lower):
                used_chord = True
                up_out.append(VNote(t, g[0].dur, g[0].el))
                lo_out.append(VNote(t, g[-1].dur, g[-1].el))
            else:
                up_out.append(VNote(t, g[0].dur, g[0].el))  # a chord inside a two-stream bar: top note is the voice's
        for t, g in sorted(cl.items()):
            g.sort(key=lambda e: e.midi)
            if len(g) >= 2 and not other_has(t, upper):
                used_chord = True
                lo_out.append(VNote(t, g[0].dur, g[0].el))
                up_out.append(VNote(t, g[-1].dur, g[-1].el))
            else:
                lo_out.append(VNote(t, g[0].dur, g[0].el))
    if used_chord:
        rep.chord_split += 1
    if used_unison:
        rep.unison_filled += 1
        rep.unison_measures.append(number)
    up_out.sort(key=lambda n: n.onset)
    lo_out.sort(key=lambda n: n.onset)
    return up_out, lo_out


# ----------------------------------------------------------------------------- building voice parts

_KEEP = {"pitch", "duration", "tie", "type", "dot", "accidental", "time-modification", "notations", "rest", "cue"}


def _clean_note(el: etree._Element, dur: int, scale: int) -> etree._Element:
    n = etree.Element("note")
    for ch in el:
        if ch.tag in ("pitch", "tie", "type", "dot", "accidental", "time-modification"):
            n.append(copy.deepcopy(ch))
    d = etree.Element("duration")
    d.text = str(dur * scale)
    # MusicXML order: pitch, duration, tie, voice, type, dot, accidental, time-modification, notations
    pitch = n.find("pitch")
    pitch.addnext(d)
    last = d
    for t in n.findall("tie"):
        last.addnext(t)
        last = t
    v = etree.Element("voice")
    v.text = "1"
    last.addnext(v)
    nt = el.find("notations")
    if nt is not None:
        keep = etree.Element("notations")
        for ch in nt:
            if ch.tag in ("tied", "slur", "fermata", "articulations", "ornaments"):
                keep.append(copy.deepcopy(ch))
        if len(keep):
            n.append(keep)
    return n


def _rest(dur: int, whole_measure: bool = False) -> etree._Element:
    n = etree.Element("note")
    r = etree.SubElement(n, "rest")
    if whole_measure:
        r.set("measure", "yes")
    etree.SubElement(n, "duration").text = str(dur)
    etree.SubElement(n, "voice").text = "1"
    return n


def _lcm(a: int, b: int) -> int:
    return a * b // math.gcd(a, b)


def build_voice_measure(notes: list[VNote], length: int, scale: int, rep: SplitReport) -> list[etree._Element]:
    """Sequence of note/rest elements covering ``length`` divisions (already scaled by ``scale`` where needed)."""
    out: list[etree._Element] = []
    pos = 0
    notes = sorted(notes, key=lambda n: n.onset)
    for i, n in enumerate(notes):
        if n.onset < pos:  # overlaps the previous note (a middle voice merged in): keep the earlier one
            rep.clipped_overlaps += 1
            continue
        if n.onset > pos:
            out.append(_rest((n.onset - pos) * scale))
        dur = n.dur
        end = n.onset + dur
        nxt = notes[i + 1].onset if i + 1 < len(notes) else None
        if nxt is not None and end > nxt > n.onset:
            rep.clipped_overlaps += 1
            dur = nxt - n.onset
            end = nxt
        el = _clean_note(n.el, dur, scale)
        if dur != n.dur:
            for tag in ("type", "dot", "time-modification"):
                for x in el.findall(tag):
                    el.remove(x)
        out.append(el)
        pos = end
    if pos < length:
        out.append(_rest((length - pos) * scale, whole_measure=not out))
    return out


# ----------------------------------------------------------------------------- layout decision


@dataclass
class VoiceSpec:
    name: str
    slot: int  # staff slot (image order) this voice is read from
    role: str  # "upper" | "lower" | "whole"


@dataclass
class Layout:
    kind: str  # "closed" | "open" | "single" | "generic"
    voices: list[VoiceSpec] = field(default_factory=list)
    accompaniment_slots: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    names_from: str = "inferred"  # "page" | "xml" | "inferred" | "hint"
    staves: list[StaffRef] = field(default_factory=list)

    def summary(self) -> str:
        v = ", ".join(f"{x.name}" for x in self.voices)
        a = f" + accompaniment (staves {self.accompaniment_slots})" if self.accompaniment_slots else ""
        return f"{self.kind}: {v}{a} (names {self.names_from})"


@dataclass
class Evidence:
    """What the page images say. ``None`` means unknown (not looked at), False means looked and found nothing."""
    labels: dict[int, list[str]] = field(default_factory=dict)  # slot -> voice names printed at the staff
    raw_labels: dict[int, str] = field(default_factory=dict)
    lyrics_under: dict[int, bool | None] = field(default_factory=dict)


HINTS = ("auto", "closed", "open", "piano-vocal", "none")


def staff_refs(root: etree._Element) -> list[StaffRef]:
    out = []
    slot = 0
    for pi, p in enumerate(root.findall("part")):
        sp = root.find(f".//score-part[@id='{p.get('id')}']")
        nm = (sp.findtext("part-name") or "") if sp is not None else ""
        nm = "" if GENERIC_NAME.match(nm) else nm
        evs = []
        for m in p.findall("measure"):
            evs.extend(read_measure(m))
        for st in range(1, part_staves(p) + 1):
            mine = [e for e in evs if e.staff == st and e.midi is not None]
            voices = {e.voice for e in mine}
            chords = sum(1 for e in mine if e.chord)
            poly = len(voices) >= 2 or (mine and chords / len(mine) > 0.25)
            pitches = [e.midi for e in mine]
            single = len(voices) <= 1 and chords == 0 and (not pitches or max(pitches) - min(pitches) <= 24)  # a silent staff is a rest line
            out.append(StaffRef(pi, st, slot, clef_class(p, st), nm, bool(poly), single, _voice_like(p, st)))
            slot += 1
    return out


def _voice_like(part: etree._Element, staff: int) -> bool:
    """A choir staff of a closed score: in most bars two lines sound together, and at almost no moment more than two notes.
    A keyboard staff (chords of three or four notes, one line of broken chords) fails one of the two."""
    bars = two = 0
    onsets = crowded = 0
    for m in part.findall("measure"):
        evs = [e for e in read_measure(m) if e.staff == staff and e.midi is not None]
        if not evs:
            continue
        bars += 1
        if len(_streams(evs)) >= 2 or any(e.chord for e in evs):
            two += 1
        by: dict[int, int] = {}
        for e in evs:
            by[e.onset] = by.get(e.onset, 0) + 1
        # notes sounding at each onset (a held note of the other stream counts)
        for t in by:
            onsets += 1
            if sum(1 for e in evs if e.onset <= t < e.onset + max(e.dur, 1)) > 2:
                crowded += 1
    return bars >= 2 and two / bars >= 0.6 and crowded / max(onsets, 1) <= 0.05


def decide(root: etree.Element, evidence: Evidence | None = None, hint: str = "auto") -> Layout:
    """Choose the choir layout of a recognised score (any page's tree: only the part/staff structure is used)."""
    if hint not in HINTS:
        raise ValueError(f"unknown layout hint {hint!r}; known: {HINTS}")
    ev = evidence or Evidence()
    staves = staff_refs(root)
    n = len(staves)
    lay = Layout("generic", staves=staves)
    if hint == "none":
        lay.notes.append("voices were not split, as you chose")
        return lay

    parts = root.findall("part")

    def kb_part(pi: int) -> bool:
        mine = [s for s in staves if s.part == pi]
        if any(is_keyboard_label(s.name) or is_keyboard_label(ev.raw_labels.get(s.slot, "")) for s in mine):
            return True
        # a part with several staves is the keyboard unless a staff of it has lyrics or printed voice names
        if part_staves(parts[pi]) <= 1:
            return False
        clefs_mine = [s.clef for s in mine]
        if ("F" not in clefs_mine or set(clefs_mine) == {"F"}) and all(s.single_line for s in mine):
            return False
        if any(ev.labels.get(s.slot) for s in mine):
            return False
        # a staff that sounds three or more notes together is not a choir staff: words "found" under it (OCR noise under a piano
        # system: music symbols read as text) do not make a chordal part vocal
        if not all(s.voice_like or s.single_line for s in mine):
            return True
        if any(ev.lyrics_under.get(s.slot) for s in mine):
            return False
        # nothing on the page says "voices", but the notes do: a lone G + F pair of two-voice staves that never sound more
        # than two notes together is a closed-score choir page whose words the reader did not find (not a piano part)
        lone = len(parts) == 1 and hint == "auto" and [s.clef for s in mine] == ["G", "F"] and all(s.voice_like for s in mine)
        return not lone

    keyboard = [s for s in staves if kb_part(s.part)]
    # a two-staff part that carries printed voice names or lyrics is a choir staff pair the engine joined
    choir = [s for s in staves if s not in keyboard]
    lyr = lambda s: ev.lyrics_under.get(s.slot)
    labelled = [s for s in choir if ev.labels.get(s.slot)]

    if hint == "piano-vocal":
        lay.kind = "single"
        return _name_generic(lay, choir, keyboard, ev, "hint")

    # ---- printed names win
    if labelled and len(labelled) == len(choir):
        total = sum(len(ev.labels[s.slot]) for s in choir)
        counts = [len(ev.labels[s.slot]) for s in choir]
        # some staves print two names (S A on one staff), others one (T, B): two voices on the first, one voice on each other
        # (each one-name staff must be a part of its own, so it can be kept whole)
        if set(counts) == {1, 2} and hint not in ("open", "closed") and \
                all(part_staves(parts[s.part]) == 1 for s, c in zip(choir, counts) if c == 1):
            return _mixed(lay, choir, keyboard, [ev.labels[s.slot] for s in choir])
        if all(len(ev.labels[s.slot]) == 2 for s in choir) or (total > len(choir) and hint != "open"):
            return _closed(lay, choir, keyboard, [ev.labels[s.slot] for s in choir], "page")
        if all(len(ev.labels[s.slot]) == 1 for s in choir) and hint != "closed":
            lay.kind = "open"
            lay.voices = [VoiceSpec(ev.labels[s.slot][0], s.slot, "whole") for s in choir]
            lay.accompaniment_slots = [s.slot for s in keyboard]
            lay.names_from = "page"
            return lay

    # ---- hint, then structure
    clefs = [s.clef for s in choir]
    if hint == "closed" or (hint == "auto" and _looks_closed(choir, keyboard, clefs, lyr, ev)):
        if len(choir) >= 2 and len(choir) % 2 == 0 or hint == "closed":
            if len(choir) == 4 and clefs == ["G", "F", "G", "F"] and hint == "auto":
                # SATB closed + a second G/F pair that is not keyboard-labelled: the pair without lyrics is the piano
                if not lyr(choir[2]) and not lyr(choir[3]):
                    keyboard = keyboard + choir[2:]
                    choir = choir[:2]
            names = [ev.labels.get(s.slot) or [] for s in choir]
            if not any(names) and not any(lyr(s) for s in choir) and all(lyr(s) is False for s in choir):
                lay.notes.append("no words or voice names were found, but both staves are made of two voices: assumed a choir in "
                                 "closed score (S A / T B); choose 'Piano + voice' in the layout menu if it is a keyboard part")
            return _closed(lay, choir, keyboard, names, "page" if any(names) else "inferred")
    if hint == "open" or (hint == "auto" and _looks_open(choir, clefs)):
        lay.kind = "open"
        names = _open_names(clefs)
        lay.voices = [VoiceSpec(names[i], s.slot, "whole") for i, s in enumerate(choir)]
        lay.accompaniment_slots = [s.slot for s in keyboard]
        lay.names_from = "inferred"
        return lay
    # ---- anything else (e.g. voice + piano, a single staff): parts stay as the engine gave them
    lay.kind = "generic"
    if hint == "auto" and len(choir) == 2 and clefs[0] in ("G", "G8") and clefs[1] == "F" and lyr(choir[0]) is False \
            and not ev.labels:
        lay.notes.append("two staves (treble and bass) with no words or voice names: not taken to be a choir. "
                         "If it is, choose \"Choir on two staves\" under Options and scan again")
    return _name_generic(lay, choir, keyboard, ev, "inferred")


def _looks_closed(choir, keyboard, clefs, lyr, ev) -> bool:
    if len(choir) == 2 and clefs[0] in ("G", "G8", "C") and clefs[1] in ("F", "C"):
        if any(lyr(s) for s in choir) or any(ev.labels.get(s.slot) for s in choir):
            return True
        # evidence not collected (lyrics off, no OCR): both staves carry two voices -> a choir pair
        if all(lyr(s) is None for s in choir) and all(s.polyphonic for s in choir):
            return True
        # the reader looked and found no words, but both staves are made of two voices and nothing else on the page
        # (no printed names, one braced part): the structure of a closed-score choir page
        return choir[0].part == choir[1].part and all(s.voice_like for s in choir) and not any(ev.labels.get(s.slot) for s in choir)
    if len(choir) == 4 and clefs == ["G", "F", "G", "F"]:
        return bool(lyr(choir[0]) or lyr(choir[1])) or all(s.polyphonic for s in choir[:2])
    return False


def _looks_open(choir, clefs) -> bool:
    return len(choir) >= 4 and clefs[0] in ("G", "G8", "C") and clefs[-1] == "F" and \
        all(c in ("G", "G8", "C", "F") for c in clefs) and clefs != ["G", "F", "G", "F"]


def _open_names(clefs: list[str]) -> list[str]:
    if len(clefs) == 4:
        if clefs == ["G8", "G8", "F", "F"]:
            return ["Tenor 1", "Tenor 2", "Bass 1", "Bass 2"]
        return list(VOICE_NAMES)
    out = [f"Voice {i + 1}" for i in range(len(clefs))]
    out[0] = "Soprano"
    for i, c in enumerate(clefs):
        if c == "G8":
            out[i] = "Tenor"
    if clefs[-1] == "F":
        out[-1] = "Bass"
    return out


def _closed(lay: Layout, choir, keyboard, names, names_from) -> Layout:
    lay.kind = "closed"
    seq = []
    for i, s in enumerate(choir):
        given = names[i] if i < len(names) else []
        if len(given) == 2:
            pair = given
        else:
            pair = VOICE_NAMES[2 * i:2 * i + 2] if 2 * i + 1 < len(VOICE_NAMES) else \
                [f"Voice {2 * i + 1}", f"Voice {2 * i + 2}"]
            if len(given) == 1 and names_from == "page":
                pair = [given[0], pair[1]] if given[0] == pair[0] else pair
        seq.append((s, pair))
    for s, pair in seq:
        lay.voices.append(VoiceSpec(pair[0], s.slot, "upper"))
        lay.voices.append(VoiceSpec(pair[1], s.slot, "lower"))
    lay.accompaniment_slots = [s.slot for s in keyboard]
    lay.names_from = names_from
    return lay


def _mixed(lay: Layout, choir, keyboard, names) -> Layout:
    """Staves with two printed names are split into two voices; staves with one name are one voice each."""
    lay.kind = "closed"
    for s, given in zip(choir, names):
        if len(given) == 2:
            lay.voices.append(VoiceSpec(given[0], s.slot, "upper"))
            lay.voices.append(VoiceSpec(given[1], s.slot, "lower"))
        else:
            lay.voices.append(VoiceSpec(given[0], s.slot, "whole"))
    lay.accompaniment_slots = [s.slot for s in keyboard]
    lay.names_from = "page"
    return lay


def _name_generic(lay: Layout, choir, keyboard, ev: Evidence, how: str) -> Layout:
    lay.accompaniment_slots = [s.slot for s in keyboard]
    names = []
    for s in choir:
        if ev.labels.get(s.slot):
            names.append(ev.labels[s.slot][0])
        elif s.name:
            names.append(s.name)
        elif ev.raw_labels.get(s.slot, "").strip(" ."):
            names.append(ev.raw_labels[s.slot].strip(" ."))
        elif ev.lyrics_under.get(s.slot):
            names.append("Voice")
        else:
            names.append("Treble staff" if s.clef.startswith("G") else "Bass staff" if s.clef == "F" else "Staff")
    lay.voices = [VoiceSpec(n, s.slot, "whole") for n, s in zip(names, choir)]
    lay.names_from = how
    return lay


# ----------------------------------------------------------------------------- applying a layout


@dataclass
class Plan:
    """Result of ``apply``: the new tree and, for each new part, its staff slots and kind."""
    root: etree._Element
    slots: list[list[int]]  # image staff slots that belong to each part
    kinds: list[str]  # "voice" | "keyboard"
    names: list[str]
    report: SplitReport

    def voice_parts(self):
        return [i for i, k in enumerate(self.kinds) if k == "voice"]


def _dedupe(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    for n in names:
        seen[n] = seen.get(n, 0) + 1
    count: dict[str, int] = {}
    out = []
    for n in names:
        if seen[n] > 1:
            count[n] = count.get(n, 0) + 1
            out.append(f"{n} {count[n]}")
        else:
            out.append(n)
    return out


def apply(root: etree._Element, layout: Layout, evidence: Evidence | None = None) -> Plan:
    """Return a new tree with one part per voice (closed staves split) plus the accompaniment parts."""
    ev = evidence or Evidence()
    src_parts = root.findall("part")
    staves = layout.staves or staff_refs(root)
    slot_ref = {s.slot: s for s in staves}
    rep = SplitReport()

    new = etree.Element("score-partwise", version=root.get("version", "4.0"))
    for tag in ("work", "movement-number", "movement-title", "identification"):
        e = root.find(tag)
        if e is not None:
            new.append(copy.deepcopy(e))
    plist = etree.SubElement(new, "part-list")
    out_parts: list[etree._Element] = []
    slots: list[list[int]] = []
    kinds: list[str] = []
    names: list[str] = []

    def add_part(el: etree._Element, name: str, slot_list: list[int], kind: str):
        pid = f"P{len(out_parts) + 1}"
        el.set("id", pid)
        out_parts.append(el)
        slots.append(slot_list)
        kinds.append(kind)
        names.append(name)

    if layout.kind == "closed":
        # keep score order: voices come in staff order (upper then lower); accompaniment parts follow
        for slot in sorted({v.slot for v in layout.voices}):
            ref = slot_ref[slot]
            specs = [v for v in layout.voices if v.slot == slot]
            if specs[0].role == "whole":  # a staff that carries one voice among split ones: its part stays as the engine gave it
                add_part(copy.deepcopy(src_parts[ref.part]), specs[0].name, [slot], "voice")
                continue
            up, lo = _split_staff(src_parts[ref.part], ref.staff, rep, f"slot{slot}")
            for spec, measures in zip(specs, (up, lo)):
                add_part(_assemble(src_parts[ref.part], ref.staff, measures, rep), spec.name, [slot], "voice")
        done_parts = set()
        for slot in layout.accompaniment_slots:
            ref = slot_ref[slot]
            if ref.part in done_parts:
                continue
            done_parts.add(ref.part)
            add_part(copy.deepcopy(src_parts[ref.part]), _kb_name(ref, ev),
                     [s.slot for s in staves if s.part == ref.part], "keyboard")
    else:
        # parts stay as the engine gave them; names come from the layout
        voice_by_slot = {v.slot: v for v in layout.voices}
        for pi, p in enumerate(src_parts):
            mine = [s for s in staves if s.part == pi]
            slot_list = [s.slot for s in mine]
            if all(s.slot in layout.accompaniment_slots for s in mine):
                add_part(copy.deepcopy(p), _kb_name(mine[0], ev), slot_list, "keyboard")
            elif len(mine) > 1 and not any(s.slot in layout.accompaniment_slots for s in mine):
                # the engine joined several voice staves into one part: one part per staff, so each voice has its own track
                for s in mine:
                    v = voice_by_slot.get(s.slot)
                    add_part(extract_staff(p, s.staff), v.name if v and v.name else f"Voice {s.slot + 1}", [s.slot], "voice")
            else:
                v = voice_by_slot.get(mine[0].slot)
                nm = v.name if v and v.name else _engine_name(root, p)
                add_part(copy.deepcopy(p), nm, slot_list, "voice")
    names = _dedupe([n or f"Part {i + 1}" for i, n in enumerate(names)])
    for i, (p, n) in enumerate(zip(out_parts, names)):
        sp = etree.SubElement(plist, "score-part", id=p.get("id"))
        etree.SubElement(sp, "part-name").text = n
        new.append(p)
    return Plan(new, slots, kinds, names, rep)


def extract_staff(part: etree._Element, staff: int) -> etree._Element:
    """A single-staff copy of one staff of a multi-staff part: its notes (voices, chords, ties) with the original onsets,
    its own clef, no <staves>.  Other staves' notes and the cursor moves that belonged to them are dropped."""
    out = etree.Element("part")
    for m in part.findall("measure"):
        nm = etree.SubElement(out, "measure", {k: v for k, v in m.attrib.items()})
        a = m.find("attributes")
        if a is not None:
            a2 = copy.deepcopy(a)
            for tag in ("staves", "staff-details"):
                for x in a2.findall(tag):
                    a2.remove(x)
            for c in a2.findall("clef"):
                if int(c.get("number", "1")) != staff:
                    a2.remove(c)
                elif "number" in c.attrib:
                    del c.attrib["number"]
            if len(a2):
                nm.append(a2)
        evs = [e for e in read_measure(m) if e.staff == staff]
        # keep each voice as one run in time order; `forward` fills gaps, `backup` returns to the measure start
        groups: dict[tuple, list[Ev]] = {}
        for e in evs:
            groups.setdefault((e.voice, e.line), []).append(e)
        cur = 0
        for key in sorted(groups, key=lambda k: min(e.onset for e in groups[k])):
            g = sorted(groups[key], key=lambda e: e.onset)
            if cur:
                etree.SubElement(etree.SubElement(nm, "backup"), "duration").text = str(cur)
                cur = 0
            for e in g:
                if e.onset > cur and not e.chord:
                    etree.SubElement(etree.SubElement(nm, "forward"), "duration").text = str(e.onset - cur)
                    cur = e.onset
                el = copy.deepcopy(e.el)
                for x in el.findall("staff"):
                    el.remove(x)
                nm.append(el)
                if not e.chord:
                    cur += e.dur
    return out


def _kb_name(ref: StaffRef, ev: Evidence) -> str:
    raw = ev.raw_labels.get(ref.slot, "")
    if is_keyboard_label(ref.name):
        return ref.name
    if is_keyboard_label(raw):
        return raw.strip(" .")
    return "Piano"


def _engine_name(root, p) -> str:
    sp = root.find(f".//score-part[@id='{p.get('id')}']")
    nm = (sp.findtext("part-name") or "") if sp is not None else ""
    return "" if GENERIC_NAME.match(nm) else nm


def _split_staff(part: etree._Element, staff: int, rep: SplitReport, tag: str):
    """-> (upper_measures, lower_measures): per measure, (notes, length_divisions, divisions, attrs)."""
    up_m, lo_m = [], []
    divisions = None
    cur_rep = SplitReport()
    for mi, m in enumerate(part.findall("measure")):
        a = m.find("attributes")
        if a is not None and a.findtext("divisions"):
            divisions = int(a.findtext("divisions"))
        if divisions is None:
            raise ValueError(f"part {part.get('id')}: no <divisions> before measure {m.get('number')}")
        evs = [e for e in read_measure(m) if e.staff == staff]
        u, l = split_measure(evs, cur_rep, int(m.get("number", mi + 1)))
        length = _measure_length(m, divisions)
        up_m.append((u, length, divisions, m))
        lo_m.append((l, length, divisions, m))
    for k in ("measures", "two_streams", "chord_split", "unison_filled", "merged_streams", "stem_decided",
              "pitch_decided", "clipped_overlaps"):
        setattr(rep, k, getattr(rep, k) + getattr(cur_rep, k))
    rep.unison_measures.extend(cur_rep.unison_measures)
    rep.per_staff[tag] = cur_rep.as_dict()
    return up_m, lo_m


def _measure_length(m: etree._Element, divisions: int) -> int:
    """Divisions per bar: from the time signature in force, else the longest filled extent."""
    cur = longest = 0
    last = 0
    for el in m:
        if el.tag == "note" and el.find("grace") is None:
            if el.find("chord") is None:
                cur += int(el.findtext("duration") or 0)
        elif el.tag == "backup":
            cur -= int(el.findtext("duration") or 0)
        elif el.tag == "forward":
            cur += int(el.findtext("duration") or 0)
        longest = max(longest, cur)
    return longest


def _assemble(src_part: etree._Element, staff: int, measures, rep: SplitReport) -> etree._Element:
    """Build a single-voice part from per-measure notes. Key/time/clef come from the source staff."""
    divs = {m[2] for m in measures}
    D = 1
    for d in divs:
        D = _lcm(D, d)
    part = etree.Element("part")
    clef = None
    for c in src_part.iter("clef"):
        if int(c.get("number", "1")) == staff:
            clef = c
            break
    for k, (notes, length, d, m) in enumerate(measures):
        el = etree.SubElement(part, "measure", number=m.get("number", str(k + 1)))
        if m.get("implicit") == "yes":
            el.set("implicit", "yes")
        a_src = m.find("attributes")
        a = etree.SubElement(el, "attributes")
        if k == 0:
            etree.SubElement(a, "divisions").text = str(D)
        if a_src is not None:
            kk = a_src.find("key")
            if kk is not None:
                a.append(copy.deepcopy(kk))
            tt = a_src.find("time")
            if tt is not None:
                a.append(copy.deepcopy(tt))
        if k == 0 and clef is not None:
            c2 = copy.deepcopy(clef)
            if "number" in c2.attrib:
                del c2.attrib["number"]
            a.append(c2)
        if not len(a):
            el.remove(a)
        scale = D // d
        for ne in build_voice_measure(notes, length, scale, rep):
            el.append(ne)
    return part
