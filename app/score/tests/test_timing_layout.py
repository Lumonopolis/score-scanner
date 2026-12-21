"""Stage timing recorder and the layout helpers behind the first-system crop."""
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from scorescan import layout, timing  # noqa: E402

PAGES = ROOT / "tests" / "data" / "satb"


def test_stage_sums_calls_and_marks():
    with timing.record() as rec:
        with timing.stage("a"):
            time.sleep(0.02)
        with timing.stage("a"):
            time.sleep(0.02)
        with timing.stage("b"):
            pass
        timing.mark("first")
        timing.mark("first")  # only the first mark counts
    d = rec.as_dict()
    assert d["calls"] == {"a": 2, "b": 1}
    assert 0.04 <= d["stages"]["a"] < 0.5 and "first" in d["marks"]
    assert timing.current() is None
    with timing.stage("ignored"):  # no recorder: no error, nothing recorded
        pass


def test_worker_thread_adds_to_callers_recorder():
    with timing.record() as rec:
        def work():
            with timing.use(rec):
                with timing.stage("thread_stage"):
                    time.sleep(0.01)
        t = threading.Thread(target=work)
        t.start()
        t.join()
    assert rec.calls["thread_stage"] == 1


@pytest.mark.parametrize("name,groups,crop_staves", [
    ("bcb1922-015-all-my-heart.jpg", [2, 2, 2, 2], 2),
    ("bcb1922-018-hail-jesu-christ.jpg", [2, 2, 2, 2], 2),
    ("bcb1922-020-morning-star.jpg", [2, 2, 2, 2], 2),
    ("bcb1922-048-o-come-and-mourn.jpg", [2, 2, 2], 2),
])
def test_systems_found_from_the_image_alone(name, groups, crop_staves):
    """Hymnal closed-score pages: lyrics sit between the staves of a system, so gaps cannot tell systems apart; the system
    line / barlines drawn through the gap can."""
    page = layout.analyze(cv2.imread(str(PAGES / name), cv2.IMREAD_GRAYSCALE))
    assert [len(g) for g in layout.joined_groups(page)] == groups
    crop = layout.first_system_crop(page)
    assert crop is not None
    img, n = crop
    assert n == crop_staves
    sp = layout.staff_space(page)
    first = layout.joined_groups(page)[0]
    # the crop starts above the first staff, reaches below the last staff of the system (lyric strip) and stops before
    # the second system's staves begin
    h = img.shape[0]
    assert h > (first[-1].bottom - first[0].top) + 3 * sp
    second_top = layout.joined_groups(page)[1][0].top
    y0 = max(0, int(first[0].top - 6 * sp))
    assert y0 + h <= second_top + 1


def test_no_crop_when_systems_cannot_be_told_apart():
    """A page of staves with no system line and no barlines through the gaps: no first-system crop (rather than half a system)."""
    g = np.full((900, 1000), 255, np.uint8)
    for top in (100, 300, 500, 700):
        for k in range(5):
            cv2.line(g, (60, top + 10 * k), (940, top + 10 * k), 0, 1)
    page = layout.analyze(g)
    assert [len(x) for x in layout.joined_groups(page)] == [1, 1, 1, 1]
    assert layout.first_system_crop(page) is None


def test_analyze_is_memoised():
    g = cv2.imread(str(PAGES / "bcb1922-018-hail-jesu-christ.jpg"), cv2.IMREAD_GRAYSCALE)
    a = layout.analyze(g)
    t = time.perf_counter()
    b = layout.analyze(g.copy())
    assert b is a and time.perf_counter() - t < 0.2
