"""Staff finding on faint scans and barline reconciliation (synthetic pages with known staves and barlines)."""
import cv2
import numpy as np

from scorescan import confidence, layout


def page(lines_per_staff=(5, 5), drop=None, extra_row=None, w=1000, line_val=170):
    img = np.full((600, w), 255, np.uint8)
    tops = [100, 300]
    for si, top in enumerate(tops):
        for k in range(5):
            if drop == (si, k):
                continue
            cv2.line(img, (60, top + 12 * k), (w - 60, top + 12 * k), line_val, 1)
    if extra_row is not None:
        cv2.line(img, (60, extra_row), (w - 60, extra_row), line_val, 1)
    return img


def test_faint_staves_found_with_local_threshold():
    st = layout.analyze(page(line_val=200)).staves
    assert len(st) == 2 and st[0].lines[0] in (99, 100, 101)


def test_missing_inner_line_is_filled():
    st = layout.find_staves(layout._binarize_local(page(drop=(0, 2))))
    assert len(st) == 2
    assert [abs(a - b) for a, b in zip(st[0].lines, [100, 112, 124, 136, 148])] == [0] * 5 or max(
        abs(a - b) for a, b in zip(st[0].lines, [100, 112, 124, 136, 148])) <= 1


def test_stray_row_next_to_a_line_is_merged():
    # a second ink row two pixels from the fourth line (fermata / text touching the staff) must not break the group
    st = layout.find_staves(layout._binarize(page(extra_row=100 + 36 + 2)))
    assert len(st) == 2


def test_add_missing_barlines_uses_measure_count_prior():
    img = np.zeros((300, 800), np.uint8)
    top, sp = 100, 12
    staves = [layout.Staff([top + sp * k for k in range(5)], 50, 750),
              layout.Staff([200 + sp * k for k in range(5)], 50, 750)]
    for st in staves:
        for y in st.lines:
            img[y, 50:751] = 255
    for x in (250, 450):                       # barlines on both staves
        for st in staves:
            img[st.top:st.bottom + 1, x - 1:x + 1] = 255
    # a notehead tight against the barline at 450 on the second staff makes the strict test reject it
    img[staves[1].lines[1] - 5:staves[1].lines[1] + 6, 453:467] = 255
    strict = layout.barlines_each(img, staves, staves)
    assert 450 not in [round(x) for x in strict]
    fixed = layout.add_missing_barlines(img, [staves], [strict], [0, 1], 1)
    assert any(abs(x - 449.5) < 2 for x in fixed[0])
    # no deficit asked: nothing added
    assert layout.add_missing_barlines(img, [staves], [strict], [0, 1], 0)[0] == strict


def _roots():
    from test_musicxml_confidence import root_of, page as pg
    from test_tracks import build_xml
    return build_xml, root_of, pg


def test_small_unison_share_is_reported_not_scored():
    build_xml, root_of, pg = _roots()
    root = root_of(build_xml([("S", "C", 5)], measures=6, piano=False))
    lay = type("L", (), {"kind": "closed", "notes": [], "names_from": "layout", "voices": [type("V", (), {"name": "Soprano"})()],
                         "summary": lambda self: "closed"})()
    c = confidence.assess([pg(1, 6)], None, [], root, lyrics_requested=False, lay=lay,
                          split_reports=[{"unison_filled": 2, "measures": 12, "merged_streams": 0}])
    assert any("only one voice was written" in m for m in c.messages)
    assert c.level == "good"
    c = confidence.assess([pg(1, 6)], None, [], root, lyrics_requested=False, lay=lay,
                          split_reports=[{"unison_filled": 6, "measures": 12, "merged_streams": 0}])
    assert c.level == "caution"
