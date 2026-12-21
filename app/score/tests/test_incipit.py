"""Unit tests for detached left-margin mensural incipit stub detection and whitening."""
import cv2
import numpy as np

from scorescan import layout


def _draw_score(*, with_stubs: bool) -> np.ndarray:
    h, w = 1600, 1200
    img = np.full((h, w), 255, dtype=np.uint8)
    sp = 12
    sys1_tops = [180, 320, 460]
    sys2_tops = [780, 920, 1060]
    s1_x0, s2_x0, x1 = 360, 100, 1120
    stub_x0, stub_x1 = 210, 330

    for top in sys1_tops:
        for k in range(5):
            y = top + k * sp
            cv2.line(img, (s1_x0, y), (x1, y), 0, 2)
            if with_stubs:
                cv2.line(img, (stub_x0, y), (stub_x1, y), 0, 2)
        if with_stubs:
            cv2.rectangle(img, (stub_x0 + 18, top - 4), (stub_x0 + 26, top + 4 * sp + 4), 0, -1)
    cv2.line(img, (s1_x0 - 8, sys1_tops[0]), (s1_x0 - 8, sys1_tops[-1] + 4 * sp), 0, 4)

    for top in sys2_tops:
        for k in range(5):
            y = top + k * sp
            cv2.line(img, (s2_x0, y), (x1, y), 0, 2)
    cv2.line(img, (s2_x0 - 8, sys2_tops[0]), (s2_x0 - 8, sys2_tops[-1] + 4 * sp), 0, 4)
    return img


def test_detect_and_mask_incipit_stub_whitening():
    img = _draw_score(with_stubs=True)
    cleaned, box = layout.mask_incipit_stub(img)
    assert box is not None
    x0, y0, x1, y1 = box
    assert x0 <= 210 and x1 < 352 and x1 >= 325
    assert cleaned[180:508, 210:330].min() == 255
    assert cleaned[180:508, 352].min() == 0   # main system bracket preserved
    assert cleaned[180, 500] == 0             # main staff lines preserved
    assert layout.detect_incipit_stub(layout.analyze(cleaned)) is None


def test_normal_indented_first_system_is_not_masked():
    img = _draw_score(with_stubs=False)
    cleaned, box = layout.mask_incipit_stub(img)
    assert box is None
    assert np.array_equal(cleaned, img)
