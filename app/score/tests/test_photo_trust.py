"""Phone photos: the reader's page when copista's reading of the photo is fragmented.  Known answers from the replay fixtures of the Sheetly photo31 pages
(``tests/data/sheetly_photo``: the reader's stored reading of the raw photo, copista's reading of the same upload) on a page drawn from the reader's own staff boxes, with the system
lines the real picture shows (the photos themselves are not in git), and from small drawn pages for each rule."""
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scorescan import musicxml as mx, reader, sms, vote

FIX = Path(__file__).parent / "data" / "sheetly_photo"
SP = 12


def fixture(slug):
    d = json.loads(gzip.decompress((FIX / f"photo__{slug}.reads.json.gz").read_bytes()))
    xml_c = gzip.decompress((FIX / f"photo__{slug}.copista.musicxml.gz").read_bytes())
    return d["raw"], xml_c


def drawn(read, group_sizes, w=None, h=None, desk=False):
    """The page of a stored reading: the reader's staff boxes drawn as five lines, a system line through every system of ``group_sizes`` staves (the picture shows them), optionally a
    dark band left of the page (the desk a photo shows beside the tilted page)."""
    boxes = [l["box"] for l in read["lines"]]
    w = w or int(max(b["x1"] for b in boxes) + 200)
    h = h or int(max(b["ys"][4] for b in boxes) + 200)
    g = np.full((h, w), 255, np.uint8)
    read["image"] = [w, h]   # the picture the reader "read" is the one drawn
    for b in boxes:
        for y in b["ys"]:
            cv2.line(g, (int(b["x0"]), int(y)), (int(b["x1"]), int(y)), 0, 2)
    k = 0
    for n in group_sizes:
        top, bot = boxes[k]["ys"][0], boxes[k + n - 1]["ys"][4]
        cv2.line(g, (int(boxes[k]["x0"]), int(top)), (int(boxes[k]["x0"]), int(bot)), 0, 3)
        k += n
    if desk:
        g[:, : int(min(b["x0"] for b in boxes) - 0.2 * SP * 5)] = 60   # a dark band that reaches the first columns the finder looks at
    return g


def parts(xml):
    return vote.read_tracks(mx.parse(xml))


def test_fiddle_strathspey_is_one_part_of_about_27_bars():
    read, xml_c = fixture("fiddle-strathspey")
    assert [len(t.bars) for t in parts(xml_c)] == [1] * 6                       # copista: six parts of one bar
    m = reader.merge_page(xml_c, read, drawn(read, [1] * 6), photo=True)
    assert m.rebuilt and m.guard is None
    tr = parts(m.xml)
    assert len(tr) == 1 and 26 <= len(tr[0].bars) <= 28
    assert m.rebuilt["fragmented"] == "copista read 6 staves per system, the picture shows 1"


def test_palestrina_agnus_is_five_parts_with_clefs_in_slot_order():
    read, xml_c = fixture("palestrina-agnus")
    assert len(parts(xml_c)) == 15
    m = reader.merge_page(xml_c, read, drawn(read, [5, 5, 5]), photo=True)
    assert m.rebuilt and m.guard is None
    tr = parts(m.xml)
    assert len(tr) == 5 and {len(t.bars) for t in tr} == {10}
    assert [t.clef for t in tr] == [("G", 2, 0), ("G", 2, 0), ("G", 2, -1), ("G", 2, -1), ("F", 4, 0)]   # slot by slot, never across the lines of different voices


def test_haydn_is_four_parts_whose_clefs_come_from_the_systems_copista_agrees_on():
    read, xml_c = fixture("haydn-op74n1-1")
    assert len(parts(xml_c)) == 8
    m = reader.merge_page(xml_c, read, drawn(read, [4, 4, 4]), photo=True)
    assert m.rebuilt and m.guard is None
    tr = parts(m.xml)
    assert len(tr) == 4
    # the reader wrote no clef for the second violin and C3 for the cello; copista's staves 1 & 5 and 3 & 7 agree on G2 and F4
    assert [t.clef for t in tr] == [("G", 2, 0), ("G", 2, 0), ("C", 3, 0), ("F", 4, 0)]
    assert m.rebuilt["clefs_of_copista"] == {"0": "G2", "1": "G2", "2": "C3", "3": "F4"}
    assert m.unfit, "the lines whose clef is inferred are tinted"


def test_luca_gloria_clefs_disagreeing_across_systems_are_copistas_where_its_systems_agree():
    read, xml_c = fixture("luca-gloria")
    m = reader.merge_page(xml_c, read, drawn(read, [3, 3, 3, 3]), photo=True)
    assert m.rebuilt and m.guard is None
    assert [t.clef for t in parts(m.xml)] == [("G", 2, 0), ("G", 2, -1), ("G", 2, -1)]


def test_a_dark_desk_beside_the_page_does_not_join_every_staff_into_one_system():
    read, _ = fixture("palestrina-agnus")
    g = drawn(read, [5, 5, 5], desk=True)
    assert [len(x) for x in reader.photo_groups(read, g)] == [5, 5, 5]
    # the finder of the layout, which looks wider, sees one system of fifteen staves here: the failure this replaces
    assert sms.system_sizes(read, g) == [15]


def test_boxes_are_scaled_when_the_picture_is_the_photo_at_another_size():
    read, _ = fixture("palestrina-agnus")
    g = drawn(read, [5, 5, 5])
    big = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    assert [len(x) for x in reader.photo_groups(read, big)] == [5, 5, 5]


def test_no_system_line_means_single_staves_a_part():
    read, _ = fixture("fiddle-strathspey")
    assert [len(x) for x in reader.photo_groups(read, drawn(read, [1] * 6))] == [1] * 6


def test_copistas_consistent_multi_staff_reading_is_left_alone():
    """Bach, four voices read as four staves, the picture shows systems of four: copista's reading is consistent with the picture, the reader's page is not built (the old path)."""
    read, xml_c = fixture("bach-bwv66.6")
    m = reader.merge_page(xml_c, read, drawn(read, [4, 4], desk=True), photo=True)
    assert m.rebuilt is None and m.xml is None and "systems of 4" in m.guard


def test_per_slot_clef_chain_never_compares_lines_of_different_staves():
    G, C = ["clef-G2", "note-L1_4"], ["clef-C3", "note-L1_4"]
    lines = [G, C, G, C, G, C]
    assert reader.clef_chain(lines)["guard"]                                   # across all lines: the clefs "disagree"
    assert reader.clef_chain(lines, [0, 1, 0, 1, 0, 1]) == {"guard": None, "outlier": None, "outliers": [], "slots": []}
    r = reader.clef_chain([G, C, G, ["clef-F4", "note-L1_4"]], [0, 1, 0, 1])
    assert r["guard"] and "staff 2" in r["guard"] and r["slots"] == [1]


def test_a_line_without_a_clef_takes_the_staffs_clef_from_before_or_after():
    G, C, N = ["clef-G2", "n"], ["clef-C3", "n"], ["n"]
    out, filled = reader.fill_clefs([N, G, N, C], [0, 0, 0, 0])
    assert out[0][0] == "clef-G2" and out[2][0] == "clef-G2" and filled == [0, 2]  # the first line takes the next line's clef, the third the clef in force
    out, filled = reader.fill_clefs([N, N], [0, 1])                             # no clef anywhere on the staff: not guessed
    assert filled == [] and out == [N, N]


def test_copista_slot_clefs_need_two_systems_that_agree():
    from scorescan.sms import lines_to_musicxml as w

    G = "clef-G2 key-0 time-4/4 note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline".split()
    F = "clef-F4 key-0 time-4/4 note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline".split()
    xml = w([G, F, G, F], 4)   # n = 2 slots... written as 4 staves per system = one system: one track each
    assert reader.copista_slot_clefs(xml, 4) == {}                              # one system: no agreement to speak of
    xml = w([G, F, G, F], 2)
    assert reader.copista_slot_clefs(xml, 2) == {}                              # 2 parts, 2 slots: a consistent reading, not fragmented
    xml = w([G, F, G, F, G, F], 1)
    assert reader.copista_slot_clefs(xml, 1) == {}                              # slots of one staff whose clefs alternate: no common clef
    xml = w([G, G, G], 1)
    assert reader.copista_slot_clefs(xml, 1) == {}                              # 1 part of 3 bars = 1 track: not two staves
    two = w([G, G], None)                                                       # two staves read as two parts
    assert reader.copista_slot_clefs(two, 1) == {0: "G2"}


def test_a_pickup_and_the_bar_a_line_break_cuts_are_not_bars_that_fail():
    full = "note-L1_4 note-S1_4 note-L2_4 note-S2_4 barline"
    pickup = "note-L1_4 barline"            # a quarter before the first full bar of the line
    cut = "note-L1_4 note-S1_4 barline"       # half a bar: the rest of it opens the next line
    l1 = ("clef-G2 key-0 time-4/4 " + pickup + " " + full + " " + full + " " + cut).split()
    l2 = (pickup + " " + full + " " + full + " " + cut).split()
    xml = sms.lines_to_musicxml([l1, l2, l1, l2], 1)
    strict, total = reader.unfit_bars(xml)
    edges = reader.line_edge_bars([l1, l2, l1, l2], [0] * 4, {})
    forgiven, _ = reader.unfit_bars(xml, edges)
    assert len(strict) >= 6 and forgiven == [] and total == 16
