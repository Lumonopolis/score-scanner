"""The reader as the main engine per staff: geometry correspondence (systems, ossia, cue staves, keyboard), eligibility, tint on disagreement,
C1/C2 by the app's glyph classifier, the choice between the raw photo and the straightened page; known answers on drawn pages, and the real reader
on drawn pages when its environment is there."""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from scorescan import musicxml as mx, reader, sms, vote

SP = 12


@pytest.fixture(autouse=True)
def _image_source_is_the_first_merge(monkeypatch):
    """Every ``merge_page`` call of every test here that is not a PDF one is also made on a verbatim copy of the first hosted version's reader (``tests/reader_dev.py``): the
    Merge (``as_dict``, the XML, the tint lists) must be equal.  ``source="image"`` (the default) is that merge, unchanged."""
    import copy
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    import reader_dev

    real = reader.merge_page

    def spy(xml_c, read, gray, glyphs=None, skip=frozenset(), photo=False, source="image"):
        if source != "image":
            return real(xml_c, read, gray, glyphs, skip, photo, source)
        want = reader_dev.merge_page(xml_c, copy.deepcopy(read), gray, copy.deepcopy(glyphs), skip, photo)
        got = real(xml_c, read, gray, glyphs, skip, photo, source)
        if photo and got.rebuilt and got.rebuilt.get("fragmented"):
            return got   # the one place a phone photo differs from it: copista's reading is fragmented and the reader's page is taken (tests below)
        if photo and got.guard and want.guard:   # both decline the page: the reason's count may differ (the bars a line break cuts are forgiven now), the outcome may not
            assert (got.xml, got.rebuilt, got.doubt_all, got.unfit) == (want.xml, want.rebuilt, want.doubt_all, want.unfit)
            return got
        assert got.as_dict() == want.as_dict()
        assert (got.xml, got.doubtful, got.doubt_all, got.unfit, got.votes) == (want.xml, want.doubtful, want.doubt_all, want.unfit, want.votes)
        return got

    monkeypatch.setattr(reader, "merge_page", spy)


def page(systems, w=2000, h=1500, space=SP):
    """A white page with staves drawn as five black lines; ``systems``: list of lists of (top y, space); a thin vertical line joins the staves of a system
    (the system line).  Returns the grey image and, per staff in reading order, its reader-style box."""
    g = np.full((h, w), 255, np.uint8)
    boxes = []
    for sysm in systems:
        for top, sp in sysm:
            for k in range(5):
                cv2.line(g, (100, top + int(k * sp)), (1900, top + int(k * sp)), 0, 2)
            boxes.append({"x0": 100.0, "x1": 1900.0, "ys": [top + k * sp for k in range(5)], "space": float(sp)})
        if len(sysm) > 1:
            cv2.line(g, (100, sysm[0][0]), (100, sysm[-1][0] + int(4 * sysm[-1][1])), 0, 3)
    return g, boxes


def read_of(boxes, tokens, failed=0):
    return {"lines": [{"checked": t, "written": t, "sure": [1.0] * len(t), "box": b} for t, b in zip(tokens, boxes)], "failed": failed}


BAR = "clef-G2 key-0 time-4/4 note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline note-L3_2 note-S3_4 note-L4_4 barline".split()


def test_geometry_gives_system_and_staff_index():
    g, boxes = page([[(100, SP), (260, SP), (420, SP)], [(700, SP), (860, SP), (1020, SP)]])
    a = sms.assign_lines(read_of(boxes, [BAR] * 6), g, 3)
    assert a.slots == [0, 1, 2, 0, 1, 2] and a.systems == [0, 0, 0, 1, 1, 1] and not a.reasons


def test_the_order_of_the_list_is_not_what_decides():
    # the reader's list is shuffled: slots still follow the page
    g, boxes = page([[(100, SP), (260, SP)], [(500, SP), (660, SP)]])
    r = read_of(boxes, [BAR] * 4)
    r["lines"] = [r["lines"][i] for i in (3, 0, 2, 1)]
    a = sms.assign_lines(r, g, 2)
    assert a.slots == [1, 0, 0, 1]


def test_an_ossia_staff_makes_its_system_unusable_and_nothing_slides():
    # system 2 has an ossia (small staff) above its two staves: three staves where the score has two; its lines are left out, system 1 and 3 are used
    g, boxes = page([[(100, SP), (260, SP)], [(480, 8), (560, SP), (720, SP)], [(1000, SP), (1160, SP)]])
    a = sms.assign_lines(read_of(boxes, [BAR] * 7), g, 2)
    assert a.slots == [0, 1, None, None, None, 0, 1]
    assert any("system 2 has 3 staves" in why for _j, why in a.reasons)


def test_a_cue_staff_found_by_the_reader_inside_a_system_is_left_out_with_its_system():
    g, boxes = page([[(100, SP), (250, 8), (320, SP)]])  # voice, cue staff, voice
    a = sms.assign_lines(read_of(boxes, [BAR] * 3), g, 2)
    assert a.slots == [None, None, None]


def test_keyboard_grand_staff_joined_to_voices_has_its_own_slots():
    # soprano, alto and a piano pair in one system: the score has 4 staves per system; slots 0..3 by geometry
    g, boxes = page([[(100, SP), (240, SP), (380, SP), (520, SP)], [(800, SP), (940, SP), (1080, SP), (1220, SP)]])
    a = sms.assign_lines(read_of(boxes, [BAR] * 8), g, 4)
    assert a.slots == [0, 1, 2, 3] * 2


def test_a_staff_the_reader_missed_leaves_a_gap_in_its_system_not_a_shift():
    g, boxes = page([[(100, SP), (260, SP), (420, SP)], [(700, SP), (860, SP), (1020, SP)]])
    r = read_of(boxes, [BAR] * 6)
    del r["lines"][4]  # the second staff of system 2 not found: that system has two staves where the score has three -> left out whole
    a = sms.assign_lines(r, g, 3)
    assert a.slots == [0, 1, 2, None, None]


def test_single_staff_systems_without_system_lines_chunk_as_the_lyric_step_does():
    g, boxes = page([[(100 + 150 * k, SP)] for k in range(6)])  # six staves alone (a photographed part)
    a = sms.assign_lines(read_of(boxes, [BAR] * 6), g, 3)
    assert a.slots == [0, 1, 2, 0, 1, 2]


# ----------------------------------------------------------------------------- merging with copista's tree


def copista_xml(lines):
    return sms.lines_to_musicxml(lines, len(lines))  # one slot per line: what copista's tree looks like for a one-system page


def two_system_page():
    g, boxes = page([[(100, SP), (260, SP)], [(600, SP), (760, SP)]])
    return g, boxes


def test_reader_bars_replace_copistas_where_they_differ_and_the_bar_is_tinted():
    g, boxes = two_system_page()
    s_line = BAR + "note-L5_4 note-S4_4 note-L4_4 note-S3_4 barline".split()
    wrong = [t if t != "note-S4_4" else "note-L4_4" for t in s_line]  # copista misreads the one note of bar 3 that sits on S4
    c = sms.lines_to_musicxml([wrong, s_line], 2)
    # one page of one system per slot: slot 0 holds `wrong`, slot 1 holds `s_line`; the reader reads both right
    r = read_of(boxes[:2], [s_line, s_line])
    m = reader.merge_page(c, r, g)
    assert m.eligible == [0, 1] and m.replaced == 1 and m.agree == 5
    assert m.doubtful == [(0, "3")]
    got = vote.read_tracks(mx.parse(m.xml))[0]
    want = vote.read_tracks(mx.parse(sms.lines_to_musicxml([s_line], 1)))[0]
    assert [b.key() for b in got.bars] == [b.key() for b in want.bars]


def test_agreeing_readers_change_nothing_and_tint_nothing():
    g, boxes = two_system_page()
    c = sms.lines_to_musicxml([BAR, BAR], 2)
    m = reader.merge_page(c, read_of(boxes[:2], [BAR, BAR]), g)
    assert m.xml is None and not m.doubtful and m.agree == 4


def two_voice_xml():
    root = mx.parse(sms.lines_to_musicxml([BAR, BAR], 2))
    # second voice with notes in bar 1 of slot 1 (copista saw two voices on that staff)
    m = root.findall("part")[1].find("measure")
    from lxml import etree
    for _ in range(2):
        n = etree.SubElement(m, "note")
        p = etree.SubElement(n, "pitch")
        etree.SubElement(p, "step").text = "C"
        etree.SubElement(p, "octave").text = "4"
        etree.SubElement(n, "duration").text = str(2 * sms.DIVISIONS)
        etree.SubElement(n, "voice").text = "2"
    b = etree.Element("backup")
    etree.SubElement(b, "duration").text = str(4 * sms.DIVISIONS)
    first = [e for e in m if e.tag == "note"][4]
    m.insert(list(m).index(first), b)
    return mx.tostring(root)


def test_two_voice_staves_stay_with_copista():
    g, boxes = two_system_page()
    m = reader.merge_page(two_voice_xml(), read_of(boxes[:2], [BAR, BAR]), g)
    assert 1 not in m.eligible and any(s["slot"] == 1 and "two voices" in s["reason"] for s in m.skipped)


def test_a_clef_the_two_engines_disagree_on_keeps_copista():
    g, boxes = two_system_page()
    other = ["clef-F4"] + BAR[1:]
    m = reader.merge_page(sms.lines_to_musicxml([BAR, BAR], 2), read_of(boxes[:2], [other, BAR]), g)
    assert m.eligible == [1] and any("clef differs" in s["reason"] for s in m.skipped)


def test_unsupported_clef_is_never_read_by_the_reader():
    g, boxes = two_system_page()
    c1 = ["clef-C1"] + BAR[1:]
    m = reader.merge_page(sms.lines_to_musicxml([c1, BAR], 2), read_of(boxes[:2], [c1, BAR]), g)
    assert 0 not in m.eligible


def test_lines_that_fit_no_system_leave_copista_unchanged_and_say_why():
    g, boxes = two_system_page()
    r = read_of(boxes[:2], [BAR, BAR])
    r["lines"][0]["box"]["ys"] = [0, 5, 10, 90, 100]  # not a staff
    m = reader.merge_page(sms.lines_to_musicxml([BAR, BAR], 2), r, g)
    assert any("no regular five-line staff" in s["reason"] for s in m.skipped)


# ----------------------------------------------------------------------------- C1 / C2


def test_confident_c_clefs_need_correlation_margin_and_the_known_confusion():
    g = {0: ("C1", 0.8, 0.3), 1: ("C2", 0.55, 0.3), 2: ("C2", 0.8, 0.05), 3: ("C1", 0.9, 0.4), 4: ("G2", 0.9, 0.4), 5: ("C2", 0.9, 0.4)}
    read = {0: "G2", 1: "C3", 2: "C3", 3: "F4", 4: "G2", 5: "C3"}
    assert sms.confident_c_clefs(g, read) == {0: "C1", 5: "C2"}  # 1: too weak, 2: margin too small, 3: reader says F4 (not its confusion for C1), 4: not a C clef


def test_c1_positions_are_read_under_the_glyph_clef():
    # the reader wrote clef-G2 over a staff that is C1 (soprano clef: middle C on the bottom line); positions are right: L1 = C4, S1 = D4, L2 = E4
    toks = "clef-G2 key-0 time-4/4 note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline".split()
    fixed = sms.set_slot_clefs([toks], [0], {0: "C1"})[0]
    names = [t.split("-")[1].split("_")[0] for t in sms.positions_to_pitches(fixed) if t.startswith("note")]
    assert names == ["C4", "D4", "E4", "F4"]
    names_wrong = [t.split("-")[1].split("_")[0] for t in sms.positions_to_pitches(toks) if t.startswith("note")]
    assert names_wrong == ["E4", "F4", "G4", "A4"]


def test_c1_staff_is_merged_when_the_glyph_is_confident_and_copista_has_the_clef_wrong():
    g, boxes = two_system_page()
    toks_read = "clef-G2 key-0 time-4/4 note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline".split()  # as the reader writes a C1 staff
    toks_true = ["clef-C1"] + toks_read[1:]
    c = sms.lines_to_musicxml([toks_true, toks_true], 2)
    copista_wrong = sms.lines_to_musicxml([["clef-G2"] + toks_read[1:], toks_true], 2)  # copista: right notes under a wrong label for slot 0
    glyphs = {0: ("C1", 0.85, 0.3), 1: ("C1", 0.85, 0.3)}
    m = reader.merge_page(copista_wrong, read_of(boxes[:2], [toks_read, toks_read]), g, glyphs)
    assert m.c_clefs == {0: "C1", 1: "C1"} and set(m.eligible) == {0, 1}
    tr = vote.read_tracks(mx.parse(m.xml))
    assert tr[0].clef[:2] == ("C", 1)  # label corrected with the notes
    want = vote.read_tracks(mx.parse(c))
    assert [b.key() for b in tr[0].bars] == [b.key() for b in want[0].bars]
    no_glyph = reader.merge_page(copista_wrong, read_of(boxes[:2], [toks_read, toks_read]), g, {0: ("C1", 0.5, 0.3)})
    assert no_glyph.c_clefs == {}


# ----------------------------------------------------------------------------- raw photo or straightened page


def test_better_read_prefers_the_picture_with_more_bars_that_add_up():
    a = {"lines": [{"checked": BAR, "sure": [0.9]}], "failed": 1}
    b = {"lines": [{"checked": BAR + BAR[4:], "sure": [0.8]}], "failed": 0}
    assert sms.better_read(a, b) == 1 and sms.better_read(b, a) == 0
    assert sms.better_read(None, a) == 1 and sms.better_read(a, None) == 0
    same = {"lines": [{"checked": BAR, "sure": [0.95]}], "failed": 1}
    assert sms.better_read(a, same) == 1  # equal bars: the more confident reading


# ----------------------------------------------------------------------------- the real reader on drawn pages


def _ready():
    py = os.environ.get("SMS_PYTHON")
    if not py or not Path(py).exists():
        return False, "SMS_PYTHON is not set"
    try:
        import cairosvg, verovio  # noqa: F401
    except ImportError as e:
        return False, str(e)
    return True, ""


needs_reader = pytest.mark.skipif(not _ready()[0], reason=_ready()[1])


def _draw_png(xml: bytes, path: Path, height=3000) -> Path:
    import cairosvg
    import verovio

    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": 2100, "pageHeight": height, "scale": 50, "header": "none", "footer": "none", "adjustPageHeight": True})
    assert tk.loadData(xml.decode())
    cairosvg.svg2png(bytestring=tk.renderToSVG(1).encode(), write_to=str(path), output_width=2480, background_color="white")
    return path


@needs_reader
@pytest.mark.parametrize("clef,glyph", [("C1", "C1"), ("C2", "C2")])
def test_real_reader_c1_c2_positions_with_the_glyph_clef(clef, glyph, tmp_path):
    bars = ["note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline", "note-L3_2 note-S3_4 note-L4_4 barline", "note-S4_8 note-L5_8 note-S4_4 rest-2 barline"]
    truth = f"clef-{clef} key-0 time-4/4 " + " ".join(bars)
    xml = sms.lines_to_musicxml([truth.split()], 1)
    data = sms.SmsBackend().read_lines(_draw_png(xml, tmp_path / "s.png"))
    lines = [l["checked"] for l in data["lines"]]
    fixed = sms.set_slot_clefs(lines, [0], {0: glyph})
    got = vote.read_tracks(mx.parse(sms.lines_to_musicxml(fixed, 1)))[0]
    want = vote.read_tracks(mx.parse(xml))[0]
    assert [b.key() for b in got.bars] == [b.key() for b in want.bars]


@needs_reader
def test_real_reader_staff_geometry_matches_the_drawn_page_with_a_cue_staff(tmp_path):
    """Two systems of voice + piano pair drawn by Verovio; the staves found by the reader are given the slots 0, 1, 2 by geometry."""
    xml = (Path(__file__).parent / "data" / "satb_two_system.musicxml") if False else None  # drawn below, no fixture needed
    from lxml import etree

    root = etree.Element("score-partwise", version="3.1")
    pl = etree.SubElement(root, "part-list")
    for pid in ("P1", "P2"):
        etree.SubElement(etree.SubElement(pl, "score-part", id=pid), "part-name").text = pid
    for pid, staves in (("P1", 1), ("P2", 2)):
        part = etree.SubElement(root, "part", id=pid)
        for mi in range(8):
            m = etree.SubElement(part, "measure", number=str(mi + 1))
            if mi == 0:
                at = etree.SubElement(m, "attributes")
                etree.SubElement(at, "divisions").text = "1"
                etree.SubElement(etree.SubElement(at, "key"), "fifths").text = "0"
                t = etree.SubElement(at, "time")
                etree.SubElement(t, "beats").text = "4"
                etree.SubElement(t, "beat-type").text = "4"
                if staves == 2:
                    etree.SubElement(at, "staves").text = "2"
                    for n, (s, l) in enumerate((("G", "2"), ("F", "4")), start=1):
                        c = etree.SubElement(at, "clef", number=str(n))
                        etree.SubElement(c, "sign").text = s
                        etree.SubElement(c, "line").text = l
                else:
                    c = etree.SubElement(at, "clef")
                    etree.SubElement(c, "sign").text = "G"
                    etree.SubElement(c, "line").text = "2"
            for st in range(1, staves + 1):
                if st == 2:
                    b = etree.SubElement(m, "backup")
                    etree.SubElement(b, "duration").text = "4"
                for step in "CDEF":
                    n = etree.SubElement(m, "note")
                    p = etree.SubElement(n, "pitch")
                    etree.SubElement(p, "step").text = step
                    etree.SubElement(p, "octave").text = "5" if st == 1 else "3"
                    etree.SubElement(n, "duration").text = "1"
                    etree.SubElement(n, "voice").text = str(st)
                    etree.SubElement(n, "type").text = "quarter"
                    if staves == 2:
                        etree.SubElement(n, "staff").text = str(st)
            if mi in (3,):
                pr = etree.SubElement(m, "print")
                pr.set("new-system", "yes")
    png = _draw_png(etree.tostring(root, xml_declaration=True, encoding="UTF-8"), tmp_path / "k.png")
    data = sms.SmsBackend().read_lines(png)
    gray = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    a = sms.assign_lines(data, gray, 3)
    assert a.slots == [0, 1, 2] * (len(data["lines"]) // 3) and len(data["lines"]) % 3 == 0 and len(data["lines"]) >= 3, (a.slots, a.reasons)


# ----------------------------------------------------------------------------- hosted: in process, inside the GPU call, CPU when refused


def _fake_read(scanner, image):
    return {"lines": [{"checked": BAR, "written": BAR, "sure": [1.0], "box": {"x0": 0, "x1": 10, "ys": [0, 1, 2, 3, 4], "space": 1}}], "image": [1, 1],
            "device": scanner, "failed": 0, "mended": 0, "timings": {"read": 0.1, "staves": 1, "per_staff": 0.1}}


def test_inprocess_reader_runs_inside_the_gpu_decorator_and_falls_back_to_cpu_when_refused(monkeypatch):
    from scorescan import omr, sms_worker

    monkeypatch.setenv("SCORESCAN_ENGINE_INPROCESS", "1")
    monkeypatch.delenv("SMS_PYTHON", raising=False)
    monkeypatch.setattr(sms_worker, "read_image", _fake_read)
    monkeypatch.setattr(sms.SmsBackend, "scanner", classmethod(lambda cls, device=None: "gpu-model"))
    monkeypatch.setattr(sms.SmsBackend, "_cpu", classmethod(lambda cls: "cpu-model"))
    monkeypatch.setattr(sms.SmsBackend, "_decorated_fn", None)
    monkeypatch.setattr(sms.SmsBackend, "available", lambda self: (True, "ok"))
    seen = []

    def deco(f):
        def wrapped(images):
            seen.append(len(images))
            return f(images)
        return wrapped

    monkeypatch.setattr(sms.SmsBackend, "inprocess_decorator", staticmethod(deco))
    out = sms.SmsBackend().read_images(["a.png", "b.png"])
    assert seen == [2] and [o["device"] for o in out] == ["gpu-model"] * 2 and "gpu_work" in out[0]["timings"]

    def refusing(f):
        def wrapped(images):
            raise RuntimeError("ZeroGPU quota exceeded")
        return wrapped

    monkeypatch.setattr(sms.SmsBackend, "_decorated_fn", None)
    monkeypatch.setattr(sms.SmsBackend, "inprocess_decorator", staticmethod(refusing))
    monkeypatch.setenv("SCORESCAN_FORCE_GPU_REFUSAL", "1")  # the refusal test hook of omr.CopistaServerBackend.is_gpu_refusal
    out = sms.SmsBackend().read_images(["a.png"])
    assert out[0]["device"] == "cpu-model" and "gpu_fallback" in out[0]["timings"]

    def broken(f):
        def wrapped(images):
            raise ValueError("a real bug")
        return wrapped

    monkeypatch.delenv("SCORESCAN_FORCE_GPU_REFUSAL")
    monkeypatch.setattr(sms.SmsBackend, "_decorated_fn", None)
    monkeypatch.setattr(sms.SmsBackend, "inprocess_decorator", staticmethod(broken))
    with pytest.raises(ValueError):
        sms.SmsBackend().read_images(["a.png"])


def test_a_refused_photo_is_read_by_the_reader_or_the_retake_request_stands():
    from scorescan import photo, pipeline

    err = photo.PhotoRejected("the picture is blurred", "Please retake the photo.")

    class Job:
        def __init__(self, read):
            self.read = read

        def get(self):
            return {(1, "raw"): self.read}

    good = read_of([{"x0": 0, "x1": 1, "ys": [0, 1, 2, 3, 4], "space": 1}], [BAR])
    xml = pipeline._reader_alone(Job(good), 1, err)
    assert vote.read_tracks(mx.parse(xml))[0].bars
    nothing = {"lines": [], "failed": 0}
    with pytest.raises(photo.PhotoRejected):
        pipeline._reader_alone(Job(nothing), 1, err)
    with pytest.raises(photo.PhotoRejected):
        pipeline._reader_alone(None, 1, err)
    assert photo.PhotoRejected("x", "y", cut=True).cut and not err.cut


def test_a_page_copista_lost_most_of_is_the_readers_alone_with_the_structure_geometry_shows():
    # ten lines of music (a photographed part): copista found two bars on each, the reader six; the lines are one part of 60 bars, not ten parts
    g, boxes = page([[(100 + 130 * k, SP)] for k in range(10)])
    six = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(6))
    two = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(2))
    c = sms.lines_to_musicxml([two.split()] * 10, 10)
    m = reader.merge_page(c, read_of(boxes, [six.split()] * 10), g)
    assert m.rebuilt and m.rebuilt["slots_per_system"] == 1
    tr = vote.read_tracks(mx.parse(m.xml))
    assert len(tr) == 1 and len(tr[0].bars) == 60


def test_lines_whose_system_grouping_gives_unequal_bars_are_not_taken_as_one_system():
    # a dark edge strip joins eight staves into one "system" of the picture: their bar counts differ, so they are one line of music
    g, boxes = page([[(100 + 130 * k, SP) for k in range(8)]])
    lines = []
    for k in range(8):
        lines.append(("clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(3 + k % 3))).split())
    xml, info = reader.alone_xml(read_of(boxes, lines), g)
    assert info["slots_per_system"] == 1


def test_g2_against_g2_8vb_is_a_disagreement_on_the_clef_and_keeps_copista():
    g, boxes = two_system_page()
    eight = ["clef-G2_8vb"] + BAR[1:]
    m = reader.merge_page(sms.lines_to_musicxml([eight, BAR], 2), read_of(boxes[:2], [BAR, BAR]), g)
    assert m.eligible == [1] and any("octave sign differs" in s["reason"] for s in m.skipped)


def test_a_clef_the_reader_changes_in_a_later_system_keeps_copista_for_that_staff():
    # the reader reads the first system's clef right and mistakes the clef of the second system (a staff drawn with a smaller clef there)
    g, boxes = page([[(100, SP)], [(500, SP)]])
    second = ["clef-F4"] + BAR[1:]
    c = sms.lines_to_musicxml([BAR, BAR], 1)   # copista: one staff, G2 throughout
    m = reader.merge_page(c, read_of(boxes, [BAR, second]), g)
    assert m.eligible == [] and any("clefs of the staff differ" in s["reason"] for s in m.skipped)


def test_copistas_unfit_reading_of_a_photo_makes_the_page_the_readers_alone():
    # copista's bars do not add up (it read noise); the reader's all do: the page is the reader's, structure from geometry
    g, boxes = page([[(100 + 130 * k, SP)] for k in range(4)])
    good = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(3))
    noise = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_8 barline" for _ in range(3))
    c = sms.lines_to_musicxml([noise.split()] * 2, 2)   # copista: two staves per system, bars that do not fill
    m = reader.merge_page(c, read_of(boxes, [good.split()] * 4), g)
    assert m.rebuilt and len(vote.read_tracks(mx.parse(m.xml))[0].bars) == 12


def test_extra_reader_bars_on_a_fully_eligible_page_are_not_thrown_away():
    g, boxes = page([[(100, SP)]])
    five = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(5))
    four = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(4))
    m = reader.merge_page(sms.lines_to_musicxml([four.split()], 1), read_of(boxes, [five.split()]), g)
    assert m.rebuilt and len(vote.read_tracks(mx.parse(m.xml))[0].bars) == 5


def test_unfit_copista_does_not_hand_a_closed_score_page_to_the_reader():
    # copista's bars add up 75 % of the time, one of its staves holds two voices, and the picture shows system lines: the reader (one voice per staff) must not take the page
    g, boxes = page([[(100, SP), (260, SP)], [(600, SP), (760, SP)]])
    good = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(2))
    short = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 barline" for _ in range(1)) + " note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline"
    c = mx.parse(sms.lines_to_musicxml([short.split(), good.split()], 2))
    # make slot 1 two voices in bar 1
    from lxml import etree
    m = c.findall("part")[1].find("measure")
    for _ in range(2):
        n = etree.SubElement(m, "note")
        p = etree.SubElement(n, "pitch")
        etree.SubElement(p, "step").text = "C"
        etree.SubElement(p, "octave").text = "4"
        etree.SubElement(n, "duration").text = str(2 * sms.DIVISIONS)
        etree.SubElement(n, "voice").text = "2"
    m.insert(list(m).index([e for e in m if e.tag == "note"][4]), etree.fromstring(f"<backup><duration>{4 * sms.DIVISIONS}</duration></backup>"))
    r = reader.merge_page(mx.tostring(c), read_of(boxes, [good.split()] * 4), g)
    assert r.rebuilt is None


def test_no_system_line_anywhere_while_copista_believes_in_systems_makes_the_page_the_readers():
    g, boxes = page([[(100 + 130 * k, SP)] for k in range(6)])  # six lines of a part, no system lines
    good = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(3))
    short = "clef-G2 key-0 time-4/4 note-L1_4 note-S1_4 barline note-L1_4 barline"  # bars that do not fill
    m = reader.merge_page(sms.lines_to_musicxml([short.split(), good.split()], 2), read_of(boxes, [good.split()] * 6), g)
    assert m.rebuilt and m.rebuilt["slots_per_system"] == 1


def test_the_raw_photo_is_read_unless_the_straightened_page_is_clearly_better():
    from scorescan import pipeline

    def rd(n):
        return {"lines": [{"checked": BAR * n, "sure": [1.0]}], "failed": 0}

    assert [k for k, _ in pipeline._pick_candidates({(1, "raw"): rd(3), (1, "prepared"): rd(5)}, 1)][0] == "raw"
    assert [k for k, _ in pipeline._pick_candidates({(1, "raw"): rd(1), (1, "prepared"): rd(8)}, 1)][0] == "prepared"
    assert [k for k, _ in pipeline._pick_candidates({(1, "prepared"): rd(2)}, 1)] == ["prepared"]


# ----------------------------------------------------------------------------- the phone photo: the reader's page alone, the doubt guard, the octave rule

GOOD_LINE = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline" for _ in range(3))


def photo_case(lines, boxes_n=None, copista=None):
    g, boxes = page([[(100 + 130 * k, SP)] for k in range(boxes_n or len(lines))])
    c = copista or sms.lines_to_musicxml([GOOD_LINE.split()] * 2, 2)   # copista's tree is deliberately not the picture's (two parallel staves)
    return c, read_of(boxes, [l.split() for l in lines]), g


def test_a_photo_the_finder_reads_as_single_staves_is_the_readers_alone_whatever_copista_saw():
    c, r, g = photo_case([GOOD_LINE] * 4)
    m = reader.merge_page(c, r, g, photo=True)
    assert m.rebuilt and m.guard is None and m.unfit == [] and m.doubtful == []
    tr = vote.read_tracks(mx.parse(m.xml))
    assert len(tr) == 1 and len(tr[0].bars) == 12            # one voice, the 4 lines joined: 12 bars, from the reader's systems and bars, copista's two staves unused


def test_the_reader_alone_page_does_not_depend_on_copistas_tree_not_even_two_voice_staves():
    two = two_voice_xml()
    c, r, g = photo_case([GOOD_LINE] * 3, copista=two)
    m = reader.merge_page(c, r, g, photo=True)
    assert m.rebuilt and len(vote.read_tracks(mx.parse(m.xml))[0].bars) == 9


def test_without_the_photo_flag_nothing_changes_for_a_page_copista_read_well():
    g, boxes = two_system_page()
    s_line = BAR + "note-L5_4 note-S4_4 note-L4_4 note-S3_4 barline".split()
    c = sms.lines_to_musicxml([s_line, s_line], 2)
    m = reader.merge_page(c, read_of(boxes[:2], [s_line, s_line]), g)
    assert m.rebuilt is None and m.guard is None


def test_guard_bars_that_do_not_add_up_decline_the_page_and_every_bar_is_tinted():
    bad = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_8 barline" for _ in range(3))   # bars of three quarters and an eighth in 4/4
    c, r, g = photo_case([GOOD_LINE, bad, bad, bad])
    r["failed"] = 9   # the reader's own measure check failed on those bars
    m = reader.merge_page(c, r, g, photo=True)
    assert m.rebuilt is None and "do not add up" in m.guard
    assert m.doubt_all and all(isinstance(n, str) for n in m.doubt_all)
    assert any("not trusted on its own" in s["reason"] for s in m.skipped)


def test_guard_clefs_that_disagree_across_the_systems_decline_the_page():
    other = GOOD_LINE.replace("clef-G2", "clef-C4")
    c, r, g = photo_case([GOOD_LINE, other, GOOD_LINE, GOOD_LINE])
    m = reader.merge_page(c, r, g, photo=True)
    assert "clefs disagree" in m.guard and "C4" in m.guard and "G2" in m.guard     # the guard speaks; whatever the current path then makes of the page is tinted throughout
    assert m.doubt_all and m.unfit == []


def test_guard_an_unknown_clef_keeps_the_current_path():
    odd = GOOD_LINE.replace("clef-G2", "clef-C1")
    c, r, g = photo_case([odd] * 3)
    m = reader.merge_page(c, r, g, photo=True)
    assert m.rebuilt is None and "C1" in m.guard


def test_guard_keyboard_systems_joined_by_the_finder_keep_the_current_path():
    g, boxes = page([[(100, SP), (240, SP)], [(500, SP), (640, SP)]])     # grand staves: systems of two
    c = sms.lines_to_musicxml([GOOD_LINE.split()] * 2, 2)
    m = reader.merge_page(c, read_of(boxes, [GOOD_LINE.split()] * 4), g, photo=True)
    assert "systems of 2" in m.guard and m.doubt_all


def test_guard_bars_of_chords_are_two_voices_on_a_staff():
    chords = "clef-G2 key-0 time-4/4 " + " ".join("chord-L1_4,L3_4 chord-S1_4,S3_4 chord-L2_4,L4_4 chord-S2_4,S4_4 barline" for _ in range(3))
    c, r, g = photo_case([chords] * 3)
    m = reader.merge_page(c, r, g, photo=True)
    assert m.rebuilt is None and "chords" in m.guard


def test_a_few_bars_that_do_not_add_up_in_a_sound_page_are_tinted_not_declined():
    bad_bar = "note-L1_4 note-S1_8 barline"
    line = "clef-G2 key-0 time-4/4 " + " ".join(["note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline"] * 9) + " " + bad_bar
    c, r, g = photo_case([line, GOOD_LINE])
    r["failed"] = 1
    m = reader.merge_page(c, r, g, photo=True)
    assert m.rebuilt and m.guard is None and m.unfit == ["10"]


def test_the_page_the_reader_wrote_keeps_its_own_octave_clef_through_the_octave_rule():
    from scorescan import clef as clef_mod
    line = GOOD_LINE.replace("clef-G2", "clef-G2_8vb")
    c, r, g = photo_case([line] * 4)
    m = reader.merge_page(c, r, g, photo=True)
    root = mx.parse(m.xml)
    lay = type("L", (), {"staves": [type("S", (), {"slot": 0, "part": 0, "staff": 1})()], "accompaniment_slots": set(), "kind": "open",
                         "voices": [type("V", (), {"slot": 0, "role": "whole", "name": "Alto"})()]})()
    pitches = clef_mod.staff_pitches(root.findall("part")[0], 1)
    assert clef_mod.fix_page(root, lay, None, reader_clefs=True).fixes == [] and clef_mod.staff_pitches(root.findall("part")[0], 1) == pitches
    assert clef_mod.staff_clef(root.findall("part")[0], 1) == ("G", -1)


def test_doubts_carry_the_photo_kind():
    from scorescan import doubts
    root = mx.parse(sms.lines_to_musicxml([GOOD_LINE.split()], 1))
    d = doubts.collect([root], [], [None], root, [1], None, None, {1: ["2"]})
    assert d.bars == {2: ["photo"]} and "photo" in doubts.ORDER and "add up" in doubts.say(["photo"])


def test_a_clef_change_that_the_next_line_carries_on_is_a_change_not_a_disagreement():
    # line 2 changes to F4 after its first bar; lines 3 and 4 start with F4: the chain of clefs holds
    bar = "note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline"
    l1 = "clef-G2 key-0 time-4/4 " + " ".join([bar] * 3)
    l2 = "clef-G2 key-0 " + bar + " clef-F4 " + " ".join([bar] * 2)
    l3 = "clef-F4 key-0 " + " ".join([bar] * 3)
    c, r, g = photo_case([l1, l2, l3, l3])
    m = reader.merge_page(c, r, g, photo=True)
    assert m.rebuilt and m.guard is None and m.unfit == []
    assert {c_ for c_ in reader.staff_clefs(mx.parse(m.xml), 0, 1)} >= {("G", 2, 0), ("F", 4, 0)}


def test_a_first_line_whose_clef_and_key_do_not_continue_the_page_is_tinted_and_the_page_stays_the_readers():
    # the top line is a neighbouring system the frame cut: C4 and one sharp where every other line says G2 and no accidentals
    junk = GOOD_LINE.replace("clef-G2", "clef-C4").replace("key-0", "key-1#")
    c, r, g = photo_case([junk, GOOD_LINE, GOOD_LINE, GOOD_LINE])
    m = reader.merge_page(c, r, g, photo=True)
    assert m.rebuilt and m.guard is None and m.rebuilt["outlier_line"] == 0
    assert m.unfit == ["1", "2", "3"] and len(vote.read_tracks(mx.parse(m.xml))[0].bars) == 12


def test_an_inner_line_that_breaks_the_chain_of_clefs_declines_the_page():
    other = GOOD_LINE.replace("clef-G2", "clef-F4")
    c, r, g = photo_case([GOOD_LINE, GOOD_LINE, other, GOOD_LINE, GOOD_LINE])
    m = reader.merge_page(c, r, g, photo=True)
    assert "disagree" in m.guard and "line 3" in m.guard


def test_a_refused_photo_the_reader_cannot_vouch_for_is_shown_with_every_bar_tinted(tmp_path):
    from scorescan import photo, pipeline

    err = photo.PhotoRejected("the page is too curved", "Please retake the photo.")
    g, boxes = page([[(100 + 130 * k, SP)] for k in range(3)])
    cv2.imwrite(str(tmp_path / "raw.png"), g)
    other = GOOD_LINE.replace("clef-G2", "clef-F4")

    class Job:
        def __init__(self, read):
            self.read = read

        def get(self):
            return {(1, "raw"): self.read}

    sound, doubt = read_of(boxes, [GOOD_LINE.split()] * 3), {}
    xml = pipeline._reader_alone(Job(sound), 1, err, tmp_path / "raw.png", doubt)
    assert len(vote.read_tracks(mx.parse(xml))[0].bars) == 9 and doubt == {1: []}          # trusted: nothing tinted
    broken, doubt = read_of(boxes, [GOOD_LINE.split(), other.split(), GOOD_LINE.split()]), {}
    xml = pipeline._reader_alone(Job(broken), 1, err, tmp_path / "raw.png", doubt)         # the clef chain breaks inside the page: shown, every bar tinted
    assert len(doubt[1]) == 9 and len(vote.read_tracks(mx.parse(xml))[0].bars) == 9


# ----------------------------------------------------------------------------- a reading copista got right is never replaced (score-scan-regress)


def open_score_page(n=3, systems=3):
    """Copista read ``n`` parts of 4 bars per system over ``systems`` systems (a part of ``4 * systems`` bars); the picture of the same page, the reader's lines read right."""
    rows = [[(100 + 800 * j + 130 * k, SP) for k in range(n)] for j in range(systems)]
    g, boxes = page(rows, h=800 * systems + 300)
    line = ("clef-G2 key-0 time-4/4 " + " ".join(["note-L2_4 note-S2_4 note-L3_4 note-S3_4 barline"] * 4)).split()
    long = ("clef-G2 key-0 time-4/4 " + " ".join(["note-L2_4 note-S2_4 note-L3_4 note-S3_4 barline"] * 4 * systems)).split()
    return g, boxes, line, sms.lines_to_musicxml([long] * n, n)


@pytest.mark.parametrize("photo", [False, True])
def test_a_complete_copista_reading_is_never_the_readers_page(photo):
    """The worst real page: 5 vocal staves, 3 systems, 14 bars, copista right; the reader's lines (reading and grouping whatever they are) must not replace it."""
    g, boxes, line, c = open_score_page(5, 3)
    wrong_clef = [l if j % 5 else [t.replace("clef-G2", "clef-C4") for t in l] for j, l in enumerate([line] * 15)]   # the reader's clefs differ on several staves
    for lines in ([line] * 15, wrong_clef):
        m = reader.merge_page(c, read_of(boxes, lines), g, photo=photo)
        assert m.rebuilt is None and m.guard is None
        assert m.xml is None or len(vote.read_tracks(mx.parse(m.xml))) == 5                  # the same five parts, never one part of 39 bars
        assert any("stays copista's" in s["reason"] for s in m.skipped)


def test_a_complete_copista_reading_of_a_photo_the_reader_page_would_decline_stays_copistas_and_untinted():
    g, boxes, line, c = open_score_page(3, 3)
    m = reader.merge_page(c, read_of(boxes, [line] * 9, failed=20), g, photo=True)
    assert m.guard is None and m.rebuilt is None and m.doubt_all == []


def test_the_photo_guard_declining_the_readers_page_gives_exactly_copistas_reading_tinted():
    bad = "clef-G2 key-0 time-4/4 " + " ".join("note-L1_4 note-S1_8 barline" for _ in range(3))
    c, r, g = photo_case([GOOD_LINE, bad, bad, bad])
    r["failed"] = 9
    m = reader.merge_page(c, r, g, photo=True)
    assert m.guard and m.xml is None and m.rebuilt is None and m.replaced == 0 and not m.eligible       # not one bar or one structure of the reader's
    assert m.doubt_all == [b.number for b in vote.read_tracks(mx.parse(c))[0].bars]               # every bar of copista's tree


def test_the_reader_replacing_no_bar_gives_the_same_page_as_copista_alone():
    """Invariant: reader auto == reader off whenever the reader replaces no bar."""
    g, boxes, line, c = open_score_page(4, 2)
    off = vote.read_tracks(mx.parse(c))
    for lines in ([line] * 8, [line[:-5]] * 8, [line] * 7):                      # agreeing, a bar short, a staff missing
        m = reader.merge_page(c, read_of(boxes, lines), g, photo=True)
        if m.replaced == 0:
            got = vote.read_tracks(mx.parse(m.xml or c))
            assert [[b.key() for b in t.bars] for t in got] == [[b.key() for b in t.bars] for t in off]


def test_copistas_reading_that_fails_its_checks_can_still_be_the_readers_alone():
    c = sms.lines_to_musicxml([("clef-G2 key-0 time-4/4 " + " ".join(["note-L1_4 barline"] * 3)).split()] * 2, 2)       # bars that do not add up
    g, boxes = page([[(100 + 130 * k, SP)] for k in range(4)])
    m = reader.merge_page(c, read_of(boxes, [GOOD_LINE.split()] * 4), g, photo=True)
    assert m.rebuilt and m.guard is None


def test_a_part_read_as_parallel_staves_is_not_a_complete_reading_whatever_its_bars_add_up_to():
    """Photographed single line of music: copista's 3 staves (lines of one part, equal bars) against a picture whose systems are not 3 staves each."""
    g, boxes = page([[(100 + 130 * k, SP)] for k in range(3)])
    c = sms.lines_to_musicxml([GOOD_LINE.split()] * 3, 3)
    assert reader.copista_complete(c, [GOOD_LINE.split()] * 3, g, read_of(boxes, [GOOD_LINE.split()] * 3)) is None


def test_the_worst_page_without_a_drawn_system_line_is_complete_when_the_reader_sees_clearly_fewer_bars():
    """5 staves per system, 3 systems, no system line found by the finder: copista has 5 x 12 bars, the reader read 15 lines of 3 bars."""
    g, boxes, line, c = open_score_page(5, 3)
    g[:] = 255
    for b in boxes:   # staff lines only: no system line, brace or barline through the gaps
        for y in b["ys"]:
            cv2.line(g, (100, int(y)), (1900, int(y)), 0, 2)
    short = line[:3 + 3 * 5]
    lines = [short] * 15
    assert sms.count_bars(short) == 3
    assert reader.copista_complete(c, lines, g, read_of(boxes, lines))
    assert reader.merge_page(c, read_of(boxes, lines), g, photo=True).rebuilt is None


def test_camera_signs_separate_photos_from_scans(tmp_path):
    import json
    from scorescan import pipeline
    def sig(**kw):
        (tmp_path / "photo.json").write_text(json.dumps(kw))
        return pipeline._camera_signs(tmp_path)
    assert not pipeline._camera_signs(tmp_path)                                                       # no photo step record
    assert not sig(applied=True, page_found=False, light_corrected=False, rotation_deg=0.0, dewarped=True)   # a scan whose staves were only un-bent
    assert sig(applied=True, page_found=True, clipped_sides=[], light_corrected=True, rotation_deg=1.7, dewarped=True)
    assert sig(applied=True, page_found=True, clipped_sides=["top", "bottom"], light_corrected=True, uneven=0.01, contrast=0.8, rotation_deg=0.0)   # the paper ends in the frame on two sides
    assert not sig(applied=True, page_found=True, clipped_sides=["left", "top", "bottom"], light_corrected=True, uneven=0.01, contrast=0.8, rotation_deg=0.0)   # a margin's grey strip
    assert sig(applied=True, page_found=False, light_corrected=True, uneven=0.06, contrast=0.8, rotation_deg=0.0)
    assert sig(applied=True, page_found=False, light_corrected=True, uneven=0.01, contrast=0.4, rotation_deg=0.0)
    assert sig(applied=True, page_found=False, light_corrected=False, rotation_deg=-0.4)
    assert not sig(applied=False, page_found=True, light_corrected=True, rotation_deg=2.0)
    assert sig(applied=True, pages=[{"page_found": False, "uneven": 0.01, "contrast": 0.8}, {"page_found": True, "clipped_sides": [], "uneven": 0.01, "contrast": 0.8}])


def test_a_book_scan_with_a_grey_margin_is_print_not_a_photo():
    """The bundled samples are renders of an Internet Archive book scan; a grey strip down one margin made the page finder see a page edge, so the
    pages took the photo path, and a closed-score page the reader may not take alone came back with every bar tinted.  No camera sign: print, whose
    paper the photo step still evens out."""
    import cv2
    from scorescan import photo
    for name in ("bcb1922-018-hail-jesu-christ", "bcb1922-015-all-my-heart"):
        img = cv2.imread(str(Path(__file__).parent / "data" / "satb" / f"{name}.jpg"))
        _, rep = photo.prepare(img)
        assert rep.page_found and len(rep.clipped_sides) >= 3, (name, rep.clipped_sides)   # the finder's "page": the frame, less a margin strip
        assert photo.camera_signs(rep.asdict()) == [] and photo.margin_edge_only(rep.asdict()), (name, rep.uneven, rep.contrast)
