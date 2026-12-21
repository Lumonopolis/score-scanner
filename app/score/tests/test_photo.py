"""Known-answer tests for the photo step (scorescan.photo): a synthetic page whose geometry is known is photographed
virtually (perspective, curl, shadow, low light) and the step must give back flat, horizontal, evenly spaced staves."""
import math

import cv2
import numpy as np
import pytest

from scorescan import omr, photo

SP = 18          # staff space of the synthetic page
N_STAVES = 7


def make_page(w=1700, h=2300, sp=SP, nstaves=N_STAVES, seed=1):
    """White page, nstaves five-line staves (1.5 px lines), barlines and note blobs; returns (page, true line rows)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 250, np.uint8)
    rows = []
    top = int(0.09 * h)
    pitch = (h - 2 * top) // nstaves
    for i in range(nstaves):
        y0 = top + i * pitch
        ys = [y0 + j * sp for j in range(5)]
        rows.append(ys)
        for y in ys:
            cv2.line(img, (int(0.08 * w), y), (int(0.92 * w), y), 20, 2)
        for x in np.linspace(0.08 * w, 0.92 * w, 7):
            cv2.line(img, (int(x), ys[0]), (int(x), ys[4]), 20, 2)
        for x in rng.uniform(0.12 * w, 0.88 * w, 24):
            y = int(rng.choice(ys) + rng.integers(-1, 2) * sp / 2)
            cv2.ellipse(img, (int(x), y), (int(sp * 0.7), int(sp * 0.5)), -20, 0, 360, 10, -1)
            cv2.line(img, (int(x + sp * 0.65), y), (int(x + sp * 0.65), y - 3 * sp), 10, 2)
    return img, rows


def photograph(page, quad_frac, canvas=(2000, 2700), bg=95, curl=0.0, shadow=0.0, noise=0.0, gain=1.0, blur=0.0, seed=2):
    """Place the page on a desk with a perspective ``quad_frac`` (corner positions as fractions of the canvas)."""
    rng = np.random.default_rng(seed)
    cw, ch = canvas
    h, w = page.shape
    src = page
    if curl:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dy = curl * h * np.sin(2 * math.pi * xx / (1.3 * w) + 0.7) * (0.4 + 0.6 * yy / h)
        src = cv2.remap(page, xx, yy + dy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    quad = (np.array(quad_frac, np.float32) * np.array([cw, ch], np.float32))
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), quad)
    warped = cv2.warpPerspective(src, M, (cw, ch), flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR, borderValue=bg)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (cw, ch))
    img = np.where(mask > 128, warped, bg).astype(np.float32)
    if shadow:
        yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
        img *= 1 - shadow / (1 + np.exp(np.clip((xx - 0.55 * cw + 0.3 * yy) / 8.0, -50, 50)))
    img *= gain
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise:
        img += rng.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8), M


def true_rows(rows):
    return np.array([y for st in rows for y in st], float)


def check_flat(out, rep, nstaves=N_STAVES, sp=SP):
    assert rep.applied
    assert rep.staves == nstaves, rep
    assert rep.straightness > 0.8, rep
    assert rep.line_rms_90 < 0.05, rep
    assert abs(rep.staff_space_in * rep.scale - sp) < 0.12 * sp or abs(photo.TARGET_SPACE - sp) < 3  # staff space in range


def line_positions(out):
    """(sp, per-line rms in staff spaces, std of angles) measured independently on the output (same tracer on a clean copy)."""
    g = cv2.resize(out, None, fx=1600 / max(out.shape), fy=1600 / max(out.shape), interpolation=cv2.INTER_AREA)
    st, sp = photo.trace_staves(g)
    lines = [l for s in st for l in s]
    rms90, spread, _ = photo.line_straightness(lines, g.shape[1], sp)
    return len(st), sp * max(out.shape) / 1600.0, rms90, spread


def test_clean_page_is_returned_untouched():
    page, _ = make_page()
    out, rep = photo.prepare(page)
    assert not rep.applied
    assert np.array_equal(out, page)
    assert rep.staves == N_STAVES and rep.straightness > 0.9


@pytest.mark.parametrize("name,kw", [
    ("perspective", dict(quad_frac=[[0.12, 0.08], [0.9, 0.05], [0.95, 0.92], [0.06, 0.95]])),
    ("curl", dict(quad_frac=[[0.1, 0.07], [0.9, 0.07], [0.9, 0.93], [0.1, 0.93]], curl=0.02)),
    ("shadow", dict(quad_frac=[[0.1, 0.07], [0.9, 0.08], [0.9, 0.93], [0.1, 0.92]], shadow=0.6, bg=50)),
    ("lowlight", dict(quad_frac=[[0.1, 0.07], [0.9, 0.08], [0.9, 0.93], [0.1, 0.92]], gain=0.22, noise=5.0)),
    ("tilt", dict(quad_frac=[[0.2, 0.1], [0.82, 0.1], [0.97, 0.93], [0.03, 0.93]])),
])
def test_photo_is_flattened_and_straightened(name, kw):
    page, rows = make_page()
    img, _ = photograph(page, **kw)
    out, rep = photo.prepare(img)
    check_flat(out, rep)
    n, sp, rms90, spread = line_positions(out)
    assert n == N_STAVES
    assert rms90 < 0.06, (name, rms90)            # lines straight to 0.06 staff spaces
    assert spread < 0.25, (name, spread)          # and parallel to 0.25 degrees
    assert abs(sp - photo.TARGET_SPACE) < 0.1 * photo.TARGET_SPACE or photo.SPACE_BAND[0] <= sp <= photo.SPACE_BAND[1]


def test_straightness_improves_with_curl():
    page, _ = make_page()
    img, _ = photograph(page, [[0.1, 0.07], [0.9, 0.07], [0.9, 0.93], [0.1, 0.93]], curl=0.03)
    out, rep = photo.prepare(img)
    assert rep.straightness_before < 0.5 < rep.straightness
    assert rep.dewarped


def test_page_quad_found_within_two_percent():
    page, _ = make_page()
    frac = [[0.12, 0.08], [0.9, 0.05], [0.95, 0.92], [0.06, 0.95]]
    img, _ = photograph(page, frac)
    q = photo.find_page_quad(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    assert q is not None
    truth = np.array(frac) * np.array([img.shape[1], img.shape[0]])
    assert np.abs(q - truth).max() < 0.02 * max(img.shape)


def test_page_aspect_from_camera_model():
    """A 1700x2300 page seen at 30 degrees: the rectangle's aspect is recovered, not the quad's squashed edge ratio."""
    page, _ = make_page()
    h, w = page.shape
    f, z0 = 2400.0, 2800.0
    a = math.radians(30)
    pts = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], float)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    p = pts @ Rx.T
    img_pts = np.stack([f * p[:, 0] / (p[:, 2] + z0) + 1000, f * p[:, 1] / (p[:, 2] + z0) + 1300], axis=1)
    img_pts[:, 0] += np.array([30, -20, 10, 0]) * 0   # (no yaw: the degenerate case of the camera model)
    rw, rh = photo._rect_size(img_pts, (2600, 2000))
    assert abs(rw / rh - w / h) / (w / h) < 0.04
    edge_ratio = 0.5 * (np.linalg.norm(img_pts[1] - img_pts[0]) + np.linalg.norm(img_pts[2] - img_pts[3])) / (
        0.5 * (np.linalg.norm(img_pts[3] - img_pts[0]) + np.linalg.norm(img_pts[2] - img_pts[1])))
    assert abs(edge_ratio - w / h) / (w / h) > 0.1     # the naive estimate would be wrong


def test_rotated_page_is_made_upright():
    page, _ = make_page()
    M = cv2.getRotationMatrix2D((page.shape[1] / 2, page.shape[0] / 2), 7.0, 1.0)
    rot = cv2.warpAffine(page, M, (page.shape[1], page.shape[0]), borderValue=250)
    out, rep = photo.prepare(rot)
    assert abs(abs(rep.rotation_deg) - 7.0) < 0.5
    n, sp, rms90, spread = line_positions(out)
    assert spread < 0.1


def test_small_photo_is_scaled_to_engine_size():
    page, _ = make_page(w=850, h=1150, sp=9)
    img, _ = photograph(page, [[0.1, 0.07], [0.9, 0.07], [0.9, 0.93], [0.1, 0.93]], canvas=(1000, 1350))
    out, rep = photo.prepare(img)
    n, sp, *_ = line_positions(out)
    assert abs(sp - photo.TARGET_SPACE) < 0.12 * photo.TARGET_SPACE, sp


def test_blurred_photo_asks_for_retake():
    page, _ = make_page()
    img, _ = photograph(page, [[0.1, 0.07], [0.9, 0.07], [0.9, 0.93], [0.1, 0.93]], blur=9.0)
    with pytest.raises(photo.PhotoRejected) as e:
        photo.prepare(img)
    assert "retake" in str(e.value).lower()
    assert isinstance(e.value, omr.OMRError)


def test_cut_off_staves_ask_for_retake():
    page, _ = make_page()
    img, _ = photograph(page, [[0.1, 0.07], [0.9, 0.07], [0.9, 0.93], [0.1, 0.93]])
    cut = img[:, int(0.48 * img.shape[1]):]           # the frame starts in the middle of the music
    with pytest.raises(photo.PhotoRejected) as e:
        photo.prepare(cut)
    assert "cut off" in str(e.value) and "retake" in str(e.value).lower()
    cut = img[: int(0.6 * img.shape[0]) - 11]          # bottom cut through a staff
    # a cut between two staves is fine; through a staff the lines run into the edge
    ys = photo.trace_staves(cv2.resize(cut, None, fx=0.6, fy=0.6))[0]
    assert ys  # still readable as a page of whole staves above the cut


def test_blank_or_music_free_picture_asks_for_retake():
    img = np.full((1800, 1300), 200, np.uint8)
    img = cv2.GaussianBlur(np.clip(img + np.random.default_rng(0).normal(0, 6, img.shape), 0, 255).astype(np.uint8), (0, 0), 1.0)
    with pytest.raises(photo.PhotoRejected):
        photo.prepare(img)


def test_too_dark_photo_is_refused_or_read():
    page, _ = make_page()
    img, _ = photograph(page, [[0.1, 0.07], [0.9, 0.07], [0.9, 0.93], [0.1, 0.93]], gain=0.04, noise=3.0)
    try:
        out, rep = photo.prepare(img)
    except photo.PhotoRejected as e:
        assert "retake" in str(e).lower()
    else:  # if it is read at all it must be a straight page
        assert rep.straightness > 0.8


def test_time_budget_two_threads():
    cv2.setNumThreads(2)
    page, _ = make_page(w=2400, h=3300, sp=26)
    img, _ = photograph(page, [[0.12, 0.08], [0.9, 0.05], [0.95, 0.92], [0.06, 0.95]], canvas=(3000, 4000), curl=0.01)
    photo.prepare(img)                                   # warm-up
    out, rep = photo.prepare(img)
    assert rep.seconds < 1.5 * 2.0, rep.seconds           # budget 1.5 s on a dedicated 2-thread VM; slack for shared CI


def test_prepare_pages_pdf_untouched_and_photo_rewritten(tmp_path):
    page, _ = make_page()
    img, _ = photograph(page, [[0.12, 0.08], [0.9, 0.05], [0.95, 0.92], [0.06, 0.95]])
    jpg = tmp_path / "shot.jpg"
    cv2.imwrite(str(jpg), img)
    pages = omr.load_pages(jpg, tmp_path / "work")
    before = cv2.imread(str(pages[0]), 0)
    out_pages = photo.prepare_pages(jpg, pages, tmp_path / "work")
    after = cv2.imread(str(out_pages[0]), 0)
    assert after.shape != before.shape or not np.array_equal(after, before)
    assert (tmp_path / "work" / "photo.json").exists()
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF")
    assert photo.prepare_pages(pdf, [tmp_path / "a.png", tmp_path / "b.png"], tmp_path) == [tmp_path / "a.png", tmp_path / "b.png"]


def test_a_refused_upload_keeps_its_retake_request(tmp_path):
    """The pipeline reads a refused photo raw (or shows the retake request) by catching ``PhotoRejected``: the refusal must reach it whole,
    for one photo and, with the page named, for one of several."""
    page, _ = make_page()
    good, _ = photograph(page, [[0.12, 0.08], [0.9, 0.05], [0.95, 0.92], [0.06, 0.95]])
    blurred, _ = photograph(page, [[0.1, 0.07], [0.9, 0.07], [0.9, 0.93], [0.1, 0.93]], blur=9.0)
    shots = [tmp_path / "good.jpg", tmp_path / "blurred.jpg"]
    cv2.imwrite(str(shots[0]), good)
    cv2.imwrite(str(shots[1]), blurred)
    with pytest.raises(photo.PhotoRejected) as one:
        photo.prepare_pages(shots[1], omr.load_pages(shots[1], tmp_path / "one"), tmp_path / "one")
    assert "retake" in one.value.advice.lower() and str(one.value).startswith("This photo cannot be read reliably: ")
    with pytest.raises(photo.PhotoRejected) as two:
        photo.prepare_pages(shots, omr.load_pages(shots, tmp_path / "two"), tmp_path / "two")
    assert two.value.reason.startswith("page 2 (blurred.jpg): ") and two.value.advice == one.value.advice and two.value.cut == one.value.cut


def test_straightness_score_scale():
    assert photo.straightness_score(0.0) == 1.0
    assert photo.straightness_score(0.125) == pytest.approx(0.5)
    assert photo.straightness_score(0.4) == 0.0


def test_flat_page_needs_no_camera_sign_and_straight_lines():
    from scorescan import photo
    R = photo.PhotoReport
    assert photo.flat_page(R(applied=True, straightness_before=0.87))                            # a render or a scan of print
    assert not photo.flat_page(R(applied=True, straightness_before=0.23))                        # a phone photo held square: lines bowed by the lens
    assert not photo.flat_page(R(applied=True, straightness_before=0.0))                         # lines not traced: the photo step decides as before
    assert not photo.flat_page(R(applied=True, page_found=True, straightness_before=0.9))
    assert not photo.flat_page(R(applied=True, light_corrected=True, straightness_before=0.9))
    assert not photo.flat_page(R(applied=True, rotation_deg=0.6, straightness_before=0.9))


def test_a_margin_taken_for_the_paper_edge_is_print():
    """A page "edge" the paper runs past on three sides is a book scan's grey margin strip: no camera sign, and a picture the photo step changed only
    for it is print (``margin_edge_only``).  The paper's edge in the frame on two sides, uneven light or a turn stay camera signs."""
    from scorescan import photo
    scan = dict(applied=True, page_found=True, clipped_sides=["left", "top", "bottom"], light_corrected=True, uneven=0.01, contrast=0.8, rotation_deg=0.0)
    assert photo.camera_signs(scan) == [] and photo.margin_edge_only(scan)
    assert photo.camera_signs({**scan, "clipped_sides": ["top", "bottom"]}) == ["page edge"]
    assert photo.camera_signs({**scan, "uneven": 0.06}) == ["light"] and not photo.margin_edge_only({**scan, "uneven": 0.06})
    assert photo.camera_signs({**scan, "contrast": 0.4}) == ["light"]
    assert photo.camera_signs({**scan, "rotation_deg": -0.4}) == ["turn"]
    assert not photo.margin_edge_only(dict(applied=True, page_found=False, light_corrected=False, rotation_deg=0.0, straightness_before=0.2))   # bent lines only
