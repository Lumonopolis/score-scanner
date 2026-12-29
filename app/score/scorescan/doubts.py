"""Where on the score the checks have doubts, in the numbering the player uses (bar 1 = first bar of the joined score).

The confidence note speaks about the whole page; a singer needs to know *which bars* to compare with their own copy.
Every check that can name a bar contributes here:

  length    the notes of the bar do not add up to the time signature (``musicxml.measure_length_problems``)
  lyrics    a syllable found no note in this bar (the lyric reader's overflow)
  repaired  the voices of the bar did not add up and ``rhythm.repair_bars`` adjusted them
  cross     the second engine read this bar differently (reserved: the cross-check compares page totals today, so
            nothing produces it yet; ``add_cross`` is where a bar-level comparison plugs in)

Separately ``omitted`` lists the bars under which lyric lines were left out on purpose (the lyric gate hid them), so the
player can mark them and say so.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import musicxml as mx

REASON = {
    "length": "its notes do not add up to the length of the bar",
    "lyrics": "a word has no note to sit on",
    "repaired": "the parts did not line up and were adjusted",
    "cross": "a second reading of the page disagreed",
    "readers": "the two readers of the page (sheet-music-scanner and copista) disagreed here; the reader's reading is shown",
    "photo": "the reader's bars on this photo do not add up here, or its clefs disagree between the lines of the page",
    "vote": "two readings of the page disagreed here and neither fits the key, the time signature and the other voices",
}
ORDER = ["length", "lyrics", "repaired", "readers", "photo", "vote", "cross"]
OMITTED_SAY = "Words here were left out on purpose: they could not be read reliably. Use your copy for the words."


def say(kinds: list[str]) -> str:
    """The plain-words message for a bar flagged for ``kinds``."""
    why = [REASON[k] for k in ORDER if k in kinds]
    return f"A note in this bar may be misread ({'; '.join(why)}). Compare it with your copy."


@dataclass
class Doubts:
    bars: dict[int, list[str]] = field(default_factory=dict)  # bar number -> kinds
    omitted: dict[int, int] = field(default_factory=dict)  # first bar -> number of bars the hidden line spans
    parts: dict[int, set | None] = field(default_factory=dict)  # bar -> the parts (index in the score) the doubt is about; None: any part

    def add(self, bar: int, kind: str, part: int | None = None) -> None:
        """``part``: the index of the part the check could name (a voice that does not add up); None when it cannot say."""
        if bar >= 1 and kind not in self.bars.setdefault(bar, []):
            self.bars[bar].append(kind)
        if bar >= 1:
            if part is None:
                self.parts[bar] = None
            elif bar not in self.parts:
                self.parts[bar] = {part}
            elif self.parts[bar] is not None:
                self.parts[bar].add(part)

    def as_dict(self) -> dict:
        def one(b, ks):
            d = {"bar": b, "kinds": [k for k in ORDER if k in ks], "say": say(ks)}
            if self.parts.get(b) is not None:  # the singer of another part has nothing to check here
                d["parts"] = sorted(self.parts[b])
            return d
        return {"bars": [one(b, ks) for b, ks in sorted(self.bars.items())],
                "omitted": [{"bar": b, "bars": n, "say": OMITTED_SAY} for b, n in sorted(self.omitted.items())]}

    def add_cross(self, bars: list[int]) -> None:
        for b in bars:
            self.add(b, "cross")


def collect(page_roots: list, lyric_reports: list, repairs: list, joined, page_indexes: list[int], vote_bars: dict | None = None,
            reader_bars: dict | None = None, reader_doubt: dict | None = None) -> Doubts:
    """``page_roots``: the page trees as joined (their measures, in order); ``lyric_reports``: ``[{"page", "report"}]``;
    ``repairs``: per page a ``rhythm.RepairReport`` or None; ``page_indexes``: the page number of each root."""
    d = Doubts()
    offset: dict[int, int] = {}
    number_to_pos: dict[int, dict[str, int]] = {}
    pos = 0
    for idx, root in zip(page_indexes, page_roots):
        ms = root.find("part").findall("measure") if root.find("part") is not None else []
        offset[idx] = pos
        number_to_pos[idx] = {m.get("number"): k + 1 for k, m in enumerate(ms)}
        pos += len(ms)
    if joined is not None:
        order = [p.get("id") for p in joined.findall("part")]
        for pid, number, _got, _want in mx.measure_length_problems(joined)["details"]:
            if str(number).isdigit():
                d.add(int(number), "length", order.index(pid) if pid in order else None)
    for r in lyric_reports or []:
        rep, pg = r["report"], r["page"]
        if rep["status"] != "ok" or pg not in offset:
            continue
        for number in rep.get("measures_overflow") or []:
            k = number_to_pos[pg].get(str(number))
            if k:
                d.add(offset[pg] + k, "lyrics")
        for h in list(rep.get("hidden_reasons") or []) + list(rep.get("incomplete_systems") or []):
            if h.get("first_measure") is None:
                continue
            first = offset[pg] + h["first_measure"] + 1
            d.omitted[first] = max(d.omitted.get(first, 0), h["n_measures"])
    for idx, nums in (vote_bars or {}).items():  # bars where the engine vote found neither reading fit (``vote.py``)
        for number in nums:
            k = number_to_pos.get(idx, {}).get(str(number))
            if k:
                d.add(offset[idx] + k, "vote")
    for idx, nums in (reader_bars or {}).items():  # bars where the reader's reading differs from copista's (``reader.py``)
        for number in nums:
            k = number_to_pos.get(idx, {}).get(str(number))
            if k:
                d.add(offset[idx] + k, "readers")
    for idx, nums in (reader_doubt or {}).items():  # a photo the reader is not sure of (``reader.photo_page``)
        for number in nums:
            k = number_to_pos.get(idx, {}).get(str(number))
            if k:
                d.add(offset[idx] + k, "photo")
    for idx, rp in zip(page_indexes, repairs):
        if rp is None or idx not in offset:
            continue
        for rec in list(rp.repaired) + list(rp.unrepaired):
            k = number_to_pos[idx].get(str(rec.get("measure")))
            if k:
                d.add(offset[idx] + k, "repaired")
    return d
