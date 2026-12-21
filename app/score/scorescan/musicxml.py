"""MusicXML helpers on lxml: read (.musicxml/.mxl), validate, statistics, page joining, measure-duration checks."""
from __future__ import annotations

import copy
import zipfile
from pathlib import Path

from lxml import etree


class MusicXMLError(RuntimeError):
    pass


def read_bytes(path: Path) -> bytes:
    """Return score XML bytes from a .musicxml/.xml file or a compressed .mxl."""
    path = Path(path)
    data = path.read_bytes()
    if data[:2] == b"PK":
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            rootfile = None
            if "META-INF/container.xml" in names:
                rf = etree.fromstring(z.read("META-INF/container.xml")).find(".//{*}rootfile")
                if rf is not None:
                    rootfile = rf.get("full-path")
            if rootfile is None:
                cands = [n for n in names if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF")]
                if not cands:
                    raise MusicXMLError(f"{path}: no score inside mxl archive: {names}")
                rootfile = cands[0]
            return z.read(rootfile)
    return data


def parse(xml: bytes) -> etree._Element:
    try:
        root = etree.fromstring(xml)
    except etree.XMLSyntaxError as e:
        raise MusicXMLError(f"not well-formed XML: {e}") from e
    if etree.QName(root).localname != "score-partwise":
        raise MusicXMLError(f"root element is {etree.QName(root).localname!r}, expected score-partwise")
    if not root.findall("part"):
        raise MusicXMLError("no <part> elements")
    return root


def tostring(root) -> bytes:
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", pretty_print=True)


def stats(root) -> dict:
    """Counts used for confidence checks and reports."""
    parts = root.findall("part")
    notes = root.findall(".//note")
    pitched = [n for n in notes if n.find("pitch") is not None]
    if not pitched:
        raise MusicXMLError("score contains no pitched notes")
    return {
        "parts": len(parts),
        "staves_per_part": [max([int(s.text) for s in p.findall(".//attributes/staves")] + [1]) for p in parts],
        "measures": max(len(p.findall("measure")) for p in parts),
        "measures_per_part": [len(p.findall("measure")) for p in parts],
        "notes": len(pitched),
        "lyrics": len(root.findall(".//lyric")),
    }


def measure_length_problems(root) -> dict:
    """Fraction of measures whose notated duration disagrees with the time signature.

    The first and last measure of a part may be shorter (pickup / completing measure) and are only
    counted when they are *longer* than the bar.
    """
    bad = total = 0
    details = []
    for p in root.findall("part"):
        divisions, beats, beat_type = None, None, None
        measures = p.findall("measure")
        for mi, m in enumerate(measures):
            a = m.find("attributes")
            if a is not None:
                if a.findtext("divisions"):
                    divisions = int(a.findtext("divisions"))
                t = a.find("time")
                if t is not None and t.findtext("beats") and t.findtext("beat-type"):
                    try:
                        beats, beat_type = int(t.findtext("beats").split("+")[0]) if "+" not in t.findtext("beats") \
                            else sum(int(x) for x in t.findtext("beats").split("+")), int(t.findtext("beat-type"))
                    except ValueError:
                        beats = None
            if not (divisions and beats and beat_type):
                continue
            expected = divisions * 4 * beats / beat_type
            cur = longest = 0
            for el in m:
                tag = el.tag
                if tag == "note":
                    if el.find("grace") is not None or el.find("chord") is not None:
                        continue
                    cur += int(el.findtext("duration") or 0)
                elif tag == "backup":
                    cur -= int(el.findtext("duration") or 0)
                elif tag == "forward":
                    cur += int(el.findtext("duration") or 0)
                longest = max(longest, cur)
            if m.get("implicit") == "yes" and longest <= expected + 1e-6:
                continue  # a pickup / complement bar recognised by scorescan.rhythm
            total += 1
            edge = mi == 0 or mi == len(measures) - 1
            wrong = longest > expected + 1e-6 or (longest < expected - 1e-6 and not edge)
            if wrong:
                bad += 1
                details.append((p.get("id"), m.get("number"), longest / divisions, expected / divisions))
    return {"measures_checked": total, "measures_wrong": bad, "fraction_wrong": (bad / total) if total else 0.0,
            "details": details}


def join_pages(roots: list) -> etree._Element:
    """Append the pages' measures part by part (page 1 supplies header and part list).

    Pages must have the same number of parts: silently padding would hide a recognition failure, so a
    mismatch raises MusicXMLError naming the page.
    """
    if not roots:
        raise MusicXMLError("no pages to join")
    base = copy.deepcopy(roots[0])
    n = len(base.findall("part"))
    for i, r in enumerate(roots[1:], start=2):
        if len(r.findall("part")) != n:
            raise MusicXMLError(f"page {i} has {len(r.findall('part'))} parts, page 1 has {n}; cannot join")
        for bp, rp in zip(base.findall("part"), r.findall("part")):
            for m in rp.findall("measure"):
                bp.append(copy.deepcopy(m))
    for p in base.findall("part"):
        for k, m in enumerate(p.findall("measure"), start=1):
            m.set("number", str(k))
    return base
