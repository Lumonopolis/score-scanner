"""A stand-in for the OMR engine, for tests of the app without one: for a page of the hymn scans in tests/data/satb it returns what an
engine reads from a closed-score page (two staves, voices 1 and 2 on each), built from the stored four-voice reading
(tests/data/engrave).  Everything after the engine (layout, voice split, rhythm repair, lyrics, doubts, bar-to-page mapping, player) is real.

``damage``: {bar: part index} makes the stub drop the last note of that voice's bar, so the checks find a bar that does not add up."""
from __future__ import annotations

import copy
import gzip
import sys
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scorescan import omr  # noqa: E402

ENGRAVE = ROOT / "tests" / "data" / "engrave"


def _voice_stem(n, voice: str, stem: str) -> None:
    v = etree.Element("voice"); v.text = voice
    n.find("duration").addnext(v)
    if n.find("rest") is None:
        st = etree.Element("stem"); st.text = stem
        (n.find("type") if n.find("type") is not None else v).addnext(st)


def closed_score(four_voice_xml: bytes, damage: dict[int, int] | None = None) -> bytes:
    root = etree.fromstring(four_voice_xml)
    parts = root.findall("part")
    assert len(parts) == 4, "the stub needs a four-voice score"
    out = copy.deepcopy(root)
    for old in out.findall("part") + out.findall("part-list"):
        out.remove(old)
    plist = etree.SubElement(out, "part-list")
    for i in (1, 2):
        sp = etree.SubElement(plist, "score-part", id=f"P{i}")
        etree.SubElement(sp, "part-name").text = ""
    for pi, (hi, lo) in enumerate(((0, 1), (2, 3)), start=1):
        part = etree.SubElement(out, "part", id=f"P{pi}")
        for mi, (mh, ml) in enumerate(zip(parts[hi].findall("measure"), parts[lo].findall("measure"))):
            m = copy.deepcopy(mh)
            for n in m.findall("note"):
                for t in n.findall("voice") + n.findall("stem"):
                    n.remove(t)
                _voice_stem(n, "1", "up")
            lo_notes = ml.findall("note")
            total = sum(int(n.findtext("duration")) for n in mh.findall("note") if n.find("chord") is None)
            bk = etree.SubElement(m, "backup"); etree.SubElement(bk, "duration").text = str(total)
            for n in lo_notes:
                n = copy.deepcopy(n)
                for t in n.findall("voice") + n.findall("stem"):
                    n.remove(t)
                _voice_stem(n, "2", "down")
                m.append(n)
            for (bar, vi) in (damage or {}).items():
                if bar == mi + 1 and vi in (hi, lo):
                    # drop the last note of the voice named: the bar no longer adds up for that voice
                    notes = [x for x in m.findall("note") if x.findtext("voice") == ("1" if vi == hi else "2")]
                    if len(notes) > 1:
                        m.remove(notes[-1])
            part.append(m)
    return etree.tostring(out, xml_declaration=True, encoding="UTF-8")


class StubBackend(omr.Backend):
    name = "stub"
    license = "test"
    DAMAGE: dict[int, int] = {}
    STEM = "bcb1922-018-hail-jesu-christ"   # the scan the stub pretends to read (every page of an upload gets this reading)

    def available(self):
        return True, "ok"

    def recognize(self, image: Path) -> bytes:
        stem = self.STEM
        f = ENGRAVE / f"{stem}.musicxml.gz"
        if Path(image).stem == "first_system" or not f.exists():   # the crop of the first system: the pipeline then reads the whole page
            raise omr.OMRError(f"stub engine: no stored reading for {Path(image).stem}")
        return closed_score(gzip.decompress(f.read_bytes()), self.DAMAGE)


def install(damage: dict[int, int] | None = None, stem: str | None = None) -> None:
    """Make the stub the app's default engine ("copista")."""
    StubBackend.DAMAGE = dict(damage or {})
    if stem:
        StubBackend.STEM = stem
    omr.register_backend("copista", StubBackend)
