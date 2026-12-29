"""Honest confidence note: signals that recognition probably went wrong, in plain words.

No signal here proves an error and none proves correctness. The note lists what was checked and what disagreed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import choir, musicxml as mx


@dataclass
class Confidence:
    level: str = "unknown"  # good | caution | low
    messages: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    notes: bool = False  # level "good" but spots worth a look were named (tinted bars, words left out)

    CAVEAT = ("Passing these checks does not prove the notes are right: a wrong pitch, or a wrong rhythm that still "
              "fills the bar, is not noticed.")

    def headline(self) -> str:
        good = "Mostly fine, with a few spots to look at." if self.notes else "The checks found nothing wrong."
        return {"good": good, "caution": "Compare this with your copy before you rely on it.",
                "low": "This reading is shaky. Treat it as a rough draft and check it against your copy."}.get(self.level, good)

    def as_dict(self) -> dict:
        """The note as the browser player shows it (plain text, no markup)."""
        return {"level": self.level, "head": self.headline(), "messages": list(self.messages), "checks": list(self.checks),
                "caveat": self.CAVEAT}

    def as_markdown(self) -> str:
        body = "\n".join(f"- {m}" for m in self.messages)
        chk = "\n".join(f"- {c}" for c in self.checks)
        return (f"**{self.headline()}**\n\n{body}\n\n<details><summary>What was checked</summary>\n\n{chk}\n\n"
                f"{self.CAVEAT}</details>")


def assess(pages: list, cross: dict | None = None, lyric_reports: list | None = None,
           joined_root=None, failed_pages: list | None = None, lyrics_requested: bool = True,
           lay=None, split_reports: list | None = None, doubts=None) -> Confidence:
    """pages: PageResult-like objects with .stats and .xml; cross: {page_index: stats of second engine}."""
    c = Confidence()
    score = 0  # penalty points
    ok = [p for p in pages if getattr(p, "xml", None)]
    for p in failed_pages or []:
        c.messages.append(f"Page {p.index} could not be read and is missing from the result: {p.error}")
        score += 3
    c.checks.append("every page gave a readable score with notes")
    if cross:
        c.checks.append("a second program read the same pages and the bar counts were compared")
        for p in ok:
            s2 = cross.get(p.index)
            if s2 is None:
                continue
            m1, m2 = p.stats["measures"], s2["measures"]
            if m1 != m2:
                c.messages.append(f"Page {p.index}: two readings of the page found different numbers of bars "
                                  f"({m1} and {m2}).")
                score += 3
            # engines package the same staves differently (copista: one part with two staves, homr: two parts), so the
            # staff total is compared, not the part count
            st1, st2 = sum(p.stats["staves_per_part"]), sum(s2["staves_per_part"])
            if st1 != st2:
                c.messages.append(f"Page {p.index}: two readings of the page found different numbers of staves "
                                  f"({st1} and {st2}).")
                score += 2
            n1, n2 = p.stats["notes"], s2["notes"]
            if max(n1, n2) and abs(n1 - n2) / max(n1, n2) > 0.10:
                c.messages.append(f"Page {p.index}: two readings of the page found quite different numbers of notes ({n1} and {n2}).")
                score += 1
    elif ok:
        c.checks.append("(no second reading of the page was made to compare with)")
    if joined_root is not None:
        prob = mx.measure_length_problems(joined_root)
        c.checks.append("the notes of each bar were added up and compared with the time signature")
        if prob["fraction_wrong"] > 0.05:
            c.messages.append(f"{prob['measures_wrong']} of {prob['measures_checked']} bars do not add up to the time "
                              "signature, which usually means a missed or extra note, dot or rest. They are tinted on the score.")
            score += 3 if prob["fraction_wrong"] > 0.2 else 2
        st = mx.stats(joined_root)
        if len(set(st["measures_per_part"])) > 1:
            c.messages.append(f"The parts have different numbers of bars {st['measures_per_part']}.")
            score += 2
    has_lyrics = joined_root is not None and joined_root.find(".//lyric") is not None
    instrumental = (lay is not None and lay.kind == "generic" and len(lay.staves) == 1
                    and not any(v.name == "Voice" or choir.parse_label(v.name) for v in lay.voices)
                    and not has_lyrics and not any(r["report"].get("lines_read") for r in lyric_reports or []))
    overflow_total, overflow_pages = 0, []
    for r in lyric_reports or []:
        pg = r["page"]
        rep = r["report"]
        if rep["status"] == "skipped":
            if instrumental:
                c.checks.append(f"page {pg}: {rep['reason']}")
            else:
                c.messages.append(f"Page {pg}: the words could not be matched to the notes, so none were added.")
                c.checks.append(f"page {pg}: words not added ({rep['reason']})")
            if rep["image_measures"] and rep["image_measures"] != rep["xml_measures"]:
                if instrumental:
                    c.messages.append(f"Page {pg}: the picture and the score have different numbers of bars "
                                      f"({rep['image_measures']} and {rep['xml_measures']}).")
                score += 1
        else:
            c.checks.append(f"page {pg}: the bar lines in the picture were counted against the bars that were read")
            inc = rep.get("incomplete_systems") or []
            if inc:
                c.checks.append(f"page {pg}: {len(inc)} system(s) had a missed staff in page layout; words matched on the remaining complete systems")
            if rep["overflow"]:
                overflow_total += rep["overflow"]
                overflow_pages.append((pg, rep["measures_overflow"]))
            if not instrumental and rep["syllables_attached"] == 0:
                c.messages.append(f"Page {pg}: no words were found under the voice staff (an instrumental page, or "
                                  "print too faint to read).")
    if overflow_total:
        bars = sorted(b for b, ks in (doubts.bars.items() if doubts else []) if "lyrics" in ks)
        where = (f"in bar{'s' if len(bars) != 1 else ''} " + ", ".join(map(str, bars)) + " (tinted on the score)" if bars else
                 "on page " + ", ".join(f"{pg} (page bar {', '.join(map(str, m))})" for pg, m in overflow_pages))
        c.messages.append(f"{overflow_total} {'syllable' if overflow_total == 1 else 'syllables'} had no note to sit on, {where}; a note there may be misread.")
    shown = sum(r["report"].get("lines_shown", 0) for r in lyric_reports or [] if r["report"]["status"] == "ok")
    hid = sum(r["report"].get("lines_hidden", 0) for r in lyric_reports or [] if r["report"]["status"] == "ok")
    if hid > 0:
        c.messages.append("Some printed lines of words were left out on purpose because they could not be read reliably; "
                          "the score marks where. Take those words from your copy.")
    if lay is not None:
        c.checks.append(f"choir layout: {lay.summary()}")
        for note in lay.notes:
            c.messages.append(note[0].upper() + note[1:] + ".")
        if lay.kind == "closed":
            c.messages.append("Read as a choir score with " + ", ".join(v.name for v in lay.voices) +
                              (" (the names are printed on the page)." if lay.names_from == "page" else
                               " (the names are a guess from the layout: none were printed or readable)."))
            uni = sum(r["unison_filled"] for r in split_reports or [])
            tot = sum(r["measures"] for r in split_reports or [])
            if tot and uni:
                c.messages.append(f"In {uni} of {tot} staff bars only one voice was written, so both voices of the staff were given "
                                  "the same notes (a real unison, or a voice that was missed).")
                # measured on 72 clean hymn pages: 61 pages had unison bars (up to 30 %) and the fraction did not predict
                # wrong notes, so a small share is only reported; it counts as a warning from 30 % of bars upward
                score += 2 if uni / tot >= 0.3 else 0
            if sum(r["merged_streams"] for r in split_reports or []):
                c.messages.append("Some bars had three or more voices on one staff; they were merged into two.")
                score += 1
        per = {}
        for r in lyric_reports or []:
            for pid, n in (r["report"].get("per_part") or {}).items():
                per[pid] = per.get(pid, 0) + n
        if lyrics_requested and lay.kind in ("closed", "open") and per and joined_root is not None:
            empty = [p.get("id") for p in joined_root.findall("part")
                     if p.get("id") not in per and any(r["report"]["status"] == "ok" for r in lyric_reports)
                     and not p.findall(".//lyric") and p.find(".//note/pitch") is not None]
            if empty:
                names = {sp.get("id"): (sp.findtext("part-name") or sp.get("id")) for sp in joined_root.findall("part-list/score-part")}
                c.messages.append("No words were added to: " + ", ".join(names.get(e, e) for e in empty) + ".")
    if lyrics_requested and joined_root is not None and not has_lyrics and not instrumental:
        c.messages.append("No words were read from the page; add them in your editor if the piece is sung.")
    named = bool(overflow_total or hid > 0 or (doubts and (doubts.bars or doubts.omitted)))
    c.level = "good" if score == 0 else "caution" if score <= 3 else "low"
    c.notes = c.level == "good" and named
    if not c.messages:
        c.messages.append("The checks below found nothing wrong.")
    return c
