"""Phone photos of a printed page -> a flat, evenly lit, upright page image at the size the engine reads best.

Classical pipeline (OpenCV + numpy, about 1 s on 2 threads for a 12 MP photo):

1. *Page*: the page is the bright region of the photo (Otsu on lightness, colour distance from the border as a second
   candidate); its convex hull is reduced to a quadrilateral, and the quadrilateral is mapped to a rectangle whose
   aspect ratio comes from the pinhole camera model (Zhang & He 2007), so a 30 degree tilt comes out undistorted.
   A photo with no visible page edge (page fills the frame) skips this step.
2. *Light*: the paper colour is estimated (grey dilation + median + blur at a small scale) and divided out: shadows,
   gradients, vignetting and colour casts go; the page is stretched to black ink on white paper.
3. *Skew*: the dominant text/staff direction (projection-profile search, +-90 degrees) rotates the page upright.
4. *Staff lines*: the staff lines themselves are traced across the page. Each line is made horizontal again (curl and
   residual perspective), the displacement is interpolated between lines and applied with one remap. The lines
   before and after give a **straightness score** (see :class:`PhotoReport`).
5. *Size*: the page is rescaled so the staff space is ``TARGET_SPACE`` pixels (the size the engine and the layout
   analysis were tuned on: 300 dpi prints have 18-20 px).

Nothing is changed that is already fine: a flat, evenly lit, straight, right-sized image is returned unchanged.

When the photo cannot be read (blurred, staves cut off by the frame, no staff lines, far too dark) :class:`PhotoRejected`
is raised with a plain request to retake the picture. A bad photo never silently becomes a wrong score.

Alternatives checked: UVDoc / DocTr++ / DocRes need PyTorch and add 3-10 s per page on 2 CPU threads;
the classical pipeline reaches the straightness the engine needs inside the 1.5 s budget, so it is the default.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

from . import omr

TARGET_SPACE = 18.0       # staff space in px after the photo step (300 dpi prints: 18-20)
SPACE_BAND = (14.0, 26.0)  # a page whose staff space is inside this band keeps its size
EST_SIDE = 1600           # long side of the working image used for measurements
REJECT_STRAIGHTNESS = 0.15  # below this, staves are still too wavy to read after correction
MIN_SEPARATION = 0.30       # line/gap contrast of the staff profile (blur gate)
MIN_CONTRAST = 0.12         # dynamic range of the normalised page (darkness gate)


class PhotoRejected(omr.OMRError):
    """The photo is too poor to read; the message is a plain request to retake it."""

    def __init__(self, reason: str, advice: str, cut: bool = False):
        self.reason, self.advice = reason, advice
        self.cut = cut  # the picture misses part of the page (staves cut by the frame): no reader can read what is not in the picture
        super().__init__(f"This photo cannot be read reliably: {reason}. {advice}")


@dataclass
class PhotoReport:
    """What the photo step found and did (all lengths in staff spaces unless noted)."""
    applied: bool = False          # the image was changed
    page_found: bool = False       # a page quadrilateral was found and flattened
    quad: list | None = None       # page corners in input pixels (tl, tr, br, bl)
    rotation_deg: float = 0.0      # rotation applied after the perspective step
    light_corrected: bool = False
    dewarped: bool = False
    staves: int = 0                # five-line staves traced
    lines: int = 0                 # staff lines traced
    staff_space_in: float = 0.0    # px, in the working image before rescaling
    scale: float = 1.0
    straightness: float = 0.0      # 0..1 after correction: 1 - rms90/0.25 (rms90 = 90th percentile of the per-line rms
    #                                deviation from a straight line, in staff spaces)
    straightness_before: float = 0.0
    line_rms_90: float = 0.0
    parallel_spread_deg: float = 0.0  # std of the line angles after correction
    separation: float = 0.0        # staff-line / gap contrast (1 sharp, 0 blurred away)
    contrast: float = 0.0
    uneven: float = 0.0            # relative std of the paper brightness (the light check)
    size_in: tuple = (0, 0)
    size_out: tuple = (0, 0)
    seconds: float = 0.0
    # sides where the frame may cut the page: all four when no page edge was seen, except that music running to the right
    # edge is not taken as a cut then (a scan cropped to the printed area looks the same)
    clipped_sides: list = field(default_factory=lambda: ['left', 'top', 'bottom'])
    notes: list = field(default_factory=list)

    def asdict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------------- page quad

def _order_quad(pts: np.ndarray) -> np.ndarray:
    """tl, tr, br, bl for a roughly upright quadrilateral (angular order around the centroid, start at top-left)."""
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    p = pts[np.argsort(ang)]          # clockwise in image coordinates, starting from the left (-pi)
    s = p.sum(axis=1)
    i = int(np.argmin(s))             # top-left = smallest x+y
    return np.roll(p, -i, axis=0).astype(np.float64)


def _quad_from_mask(mask: np.ndarray) -> np.ndarray | None:
    h, w = mask.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, w // 40) | 1,) * 2)
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 0.15 * h * w:
        return None
    hull = cv2.convexHull(cnt)
    per = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.01, 0.12, 24):
        ap = cv2.approxPolyDP(hull, eps * per, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float64)
            break
        if len(ap) < 4:
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float64)
    qa = cv2.contourArea(quad.astype(np.float32))
    ha = cv2.contourArea(hull)
    if qa <= 0 or ha / qa < 0.88 or qa < 0.15 * h * w:
        return None
    if not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
        return None
    return _order_quad(quad)


def find_page_quad(bgr: np.ndarray) -> np.ndarray | None:
    """Corners (tl, tr, br, bl) of the page in pixels of ``bgr``, or None when no page edge is visible (page fills the
    frame, or the page is not distinguishable from the background)."""
    h, w = bgr.shape[:2]
    s = 480.0 / max(h, w)
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
    sh, sw = small.shape[:2]
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    cands = []
    # (1) bright region
    t1, m1 = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cands.append(m1)
    cands.append(((L > 0.55 * t1) * 255).astype(np.uint8))      # a shadowed half of the page is darker than Otsu's split
    # (2) colour distance from the border (background model = median Lab of a thin frame)
    b = max(3, int(0.03 * min(sh, sw)))
    ring = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    d = np.linalg.norm((lab.astype(np.float32) - bg) * np.array([0.6, 1.0, 1.0], np.float32), axis=2)
    d8 = np.clip(d * 3, 0, 255).astype(np.uint8)
    t2, m2 = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cands.append(m2)
    cands.append(((d8 > 0.3 * t2) * 255).astype(np.uint8))
    # (3) k-means on Lab: the lightest cluster
    pts = lab.reshape(-1, 3).astype(np.float32)[::7]
    cv2.setRNGSeed(0)   # k-means++ draws from the thread's generator: without a seed, a page's quad depended on what the process read before
    try:
        _, lbl, cen = cv2.kmeans(pts, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0), 1, cv2.KMEANS_PP_CENTERS)
        full = np.argmin(np.linalg.norm(lab.reshape(-1, 1, 3).astype(np.float32) - cen[None], axis=2), axis=1)
        cands.append(((full == int(np.argmax(cen[:, 0]))).reshape(sh, sw) * 255).astype(np.uint8))
    except cv2.error:
        pass
    # ink (small dark strokes) of the whole picture: a candidate page must contain essentially all of it
    gsm = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # strokes are found relative to their surroundings, so ink in a shadow counts as much as ink in the light
    loc = cv2.GaussianBlur(cv2.dilate(gsm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, sw // 25) | 1,) * 2)), (0, 0), max(2.0, sw / 60.0))
    gsm = np.clip(gsm.astype(np.float32) / np.maximum(loc, 8).astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    bh = cv2.morphologyEx(gsm, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, sw // 60) | 1,) * 2)).astype(np.float32)
    ink = bh > max(25.0, float(bh.mean() + 3 * bh.std()))
    tot = float(ink.sum())
    best, best_area = None, 2.0
    for m in cands:
        q = _quad_from_mask(m)
        if q is None:
            continue
        a = cv2.contourArea(q.astype(np.float32)) / (sh * sw)
        if a >= 0.97:
            continue
        qm = np.zeros((sh, sw), np.uint8)
        cv2.fillConvexPoly(qm, q.astype(np.int32), 1)
        qm = cv2.dilate(qm, np.ones((5, 5), np.uint8))
        inside = float(ink[qm > 0].sum()) / max(tot, 1.0)
        if inside >= 0.995 and a < best_area:
            best, best_area = q, a
    if best is None:
        return None
    return best / s


def _rect_size(quad: np.ndarray, shape) -> tuple[float, float]:
    with np.errstate(all="ignore"):
        return _rect_size_impl(quad, shape)


def _rect_size_impl(quad: np.ndarray, shape) -> tuple[float, float]:
    """Width and height of the page rectangle, from the pinhole model (square pixels, principal point at the image
    centre): Zhang & He, "Whiteboard scanning and image enhancement" (2007). Falls back to the mean edge lengths."""
    tl, tr, br, bl = quad
    w0 = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
    h0 = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
    ih, iw = shape[:2]
    u0, v0 = iw / 2.0, ih / 2.0
    try:
        m1, m2, m3, m4 = (np.array([p[0], p[1], 1.0]) for p in (tl, tr, bl, br))
        k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
        k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
        n2, n3 = k2 * m2 - m1, k3 * m3 - m1
        f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 ** 2)
               + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 ** 2)) / (n2[2] * n3[2])
        if f2 > 0 and np.isfinite(f2):
            f = np.sqrt(f2)
            Ai = np.linalg.inv(np.array([[f, 0, u0], [0, f, v0], [0, 0, 1.0]]))
            r2 = (n2 @ Ai.T @ Ai @ n2) / (n3 @ Ai.T @ Ai @ n3)
            if r2 > 0 and np.isfinite(r2):
                ratio = float(np.sqrt(r2))           # w / h
                # a camera estimate far from the plain edge ratio means the quad is not a pinhole view of a
                # rectangle (or a corner is wrong): trust the edges
                if 0.45 < ratio < 2.2 and abs(ratio * h0 / w0 - 1.0) < 0.25:
                    return float(w0), float(w0 / ratio)
    except (ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError):
        pass
    # degenerate for the camera model (e.g. a pure pitch: top and bottom edges parallel in the picture): use a typical
    # phone camera (focal length 0.8 x the long side) and read the aspect off the homography of the unit square
    try:
        f = 0.8 * max(iw, ih)
        K = np.array([[f, 0, u0], [0, f, v0], [0, 0, 1.0]])
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), quad.astype(np.float32))
        Ki = np.linalg.inv(K)
        ratio = float(np.linalg.norm(Ki @ H[:, 0]) / np.linalg.norm(Ki @ H[:, 1]))     # w / h
        if 0.45 < ratio < 2.2 and abs(ratio * h0 / w0 - 1.0) < 0.25:
            return float(w0), float(w0 / ratio)
    except np.linalg.LinAlgError:
        pass
    return float(w0), float(h0)


# --------------------------------------------------------------------------------------------- light

def paper_background(gray: np.ndarray) -> np.ndarray:
    """Estimated paper brightness (float32, same shape): ink removed by grey dilation, then median + blur at ~700 px."""
    h, w = gray.shape
    s = min(1.0, 700.0 / max(h, w))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    # grey closing = dilation then erosion: strokes narrower than the kernel vanish, but an edge (the border of a shadow)
    # stays where it is, so a hard shadow does not leave a halo
    k = max(7, int(round(small.shape[1] / 70.0))) | 1
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.medianBlur(bg, 7)
    bg = cv2.GaussianBlur(bg, (0, 0), 1.5)
    return cv2.resize(bg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def flatten_light(gray: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Divide out the paper brightness and stretch: returns (uint8 image, uneven = relative std of the paper brightness,
    contrast = 1 - p0.5 / p99 of the result)."""
    bg = paper_background(gray)
    inner = bg[bg.shape[0] // 10: -bg.shape[0] // 10 or None, bg.shape[1] // 10: -bg.shape[1] // 10 or None]
    uneven = float(inner.std() / max(inner.mean(), 1.0))
    out = gray.astype(np.float32) / np.maximum(bg, 8.0)
    out = np.clip(out, 0, 1.2)
    lo = float(np.percentile(out[::3, ::3], 0.3))
    hi = float(np.percentile(out[::3, ::3], 60.0))
    hi = max(hi, lo + 1e-3)
    out = np.clip((out - lo) / (hi - lo), 0, 1)
    return (out * 255 + 0.5).astype(np.uint8), uneven, float(1.0 - lo)


# --------------------------------------------------------------------------------------------- skew

def _mask_for_angle(g: np.ndarray) -> np.ndarray:
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(g, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 10)
    return th


def estimate_angle(g: np.ndarray) -> float:
    """Rotation (degrees, counter-clockwise positive as cv2.getRotationMatrix2D) that makes the text/staff lines
    horizontal. Projection-profile search: coarse over +-90, fine around the best."""
    h, w = g.shape
    s = 640.0 / max(h, w)
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    m = _mask_for_angle(small)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    side = int(np.hypot(*m.shape)) + 2
    pad = np.zeros((side, side), np.uint8)
    y0, x0 = (side - m.shape[0]) // 2, (side - m.shape[1]) // 2
    pad[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
    c = (side / 2.0, side / 2.0)

    def score(a):
        r = cv2.warpAffine(pad, cv2.getRotationMatrix2D(c, a, 1.0), (side, side), flags=cv2.INTER_NEAREST)
        p = r.sum(axis=1, dtype=np.float64) / 255.0
        return float(np.sum(np.diff(p) ** 2))

    coarse = np.arange(-45, 45.1, 1.0)
    sc = np.array([score(a) for a in coarse])
    a0 = float(coarse[int(np.argmax(sc))])
    fine = np.arange(a0 - 1.6, a0 + 1.61, 0.1)
    a1 = float(fine[int(np.argmax([score(a) for a in fine]))])
    if a1 > 45:
        a1 -= 90 if a1 > 90 else 0
    return a1


# --------------------------------------------------------------------------------------------- staff lines

@dataclass
class Line:
    x: np.ndarray       # columns with a measurement
    y: np.ndarray       # measured centre row (float)
    mean_y: float = 0.0


def _strip_peaks(prof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Line candidates of one strip's row profile: positions (sub-pixel) and strengths of the peaks that stand out of
    the local baseline."""
    p = cv2.GaussianBlur(prof.reshape(-1, 1).astype(np.float32), (1, 0), sigmaX=0, sigmaY=1.0).ravel()
    base = cv2.blur(p.reshape(-1, 1), (1, 41)).ravel()
    d = p - base
    ref = float(np.percentile(d, 99))
    mad = float(np.median(np.abs(d - np.median(d))))
    if ref <= 1.0:
        return np.zeros(0), np.zeros(0)
    idx = np.nonzero((d[1:-1] > d[:-2]) & (d[1:-1] >= d[2:]) & (d[1:-1] > max(0.08 * ref, 1.0 * 1.4826 * mad)))[0] + 1
    ys, st = [], []
    for i in idx:
        a, b, c = p[i - 1], p[i], p[i + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
        ys.append(i + float(np.clip(off, -1, 1)))
        st.append(d[i])
    return np.array(ys), np.array(st)


STRIPS = 64


def trace_staves(g: np.ndarray) -> tuple[list[list[Line]], float]:
    """Staves of the (light-flattened, dark ink) image as five (or four) traced lines each, plus the staff space in px.

    The page is cut into vertical strips; in each strip the row profile of the ink gives the line positions, evenly
    spaced runs of four to five are staves, and a staff is followed from strip to strip by position. This keeps
    working when the lines are tilted, fanned out by residual perspective, or bent by page curl (one strip is narrow
    enough that a line is straight within it)."""
    h, w = g.shape
    # grain: smooth along the line direction only (a horizontal line survives, pixel noise does not)
    ink = cv2.GaussianBlur((255 - g).astype(np.float32), (0, 0), sigmaX=4.0, sigmaY=0.4)
    n = STRIPS
    edges = np.linspace(0, w, n + 1).astype(int)
    per = []
    for i in range(n):
        prof = ink[:, edges[i]:edges[i + 1]].mean(axis=1)
        per.append(_strip_peaks(prof) + (0.5 * (edges[i] + edges[i + 1]),))
    gaps = np.concatenate([np.diff(ys) for ys, _s, _x in per if len(ys) > 1] or [np.zeros(0)])
    gaps = gaps[(gaps > 2.5) & (gaps < 0.05 * h)]
    if len(gaps) < 20:
        return [], 0.0
    hist, ed = np.histogram(np.log(gaps), bins=48)
    k = int(np.argmax(hist))
    mode = float(np.exp(0.5 * (ed[k] + ed[k + 1])))
    sp = float(np.median(gaps[np.abs(gaps - mode) < 0.2 * mode]))
    # staves of every strip: runs of 4-5 consecutive peaks spaced like sp
    per_staves = []
    for ys, _s, xc in per:
        found, i = [], 0
        while i < len(ys):
            run = [i]
            while run[-1] + 1 < len(ys) and abs(ys[run[-1] + 1] - ys[run[-1]] - sp) < 0.28 * sp:
                run.append(run[-1] + 1)
            if len(run) >= 4:
                found.append((xc, ys[run][:5] if len(run) >= 5 else ys[run]))
            i = run[-1] + 1
        per_staves.append(found)
    # follow staves across strips
    tracks: list[list[tuple[float, np.ndarray]]] = []
    for found in per_staves:
        for xc, ys in found:
            best, bd = None, 0.7 * sp
            ym = float(np.mean(ys))
            for tr in tracks:
                lx, lys = tr[-1]
                if xc - lx > 3.5 * (w / n) or len(ys) != len(lys):
                    continue
                exp = float(np.mean(lys))
                if len(tr) >= 2:                      # carry the slope on
                    px, pys = tr[-2]
                    exp += (float(np.mean(lys)) - float(np.mean(pys))) / max(lx - px, 1.0) * (xc - lx)
                d = abs(ym - exp)
                if d < bd:
                    best, bd = tr, d
            if best is None:
                tracks.append([(xc, ys)])
            else:
                best.append((xc, ys))
    staves = []
    for tr in tracks:
        if len(tr) < max(4, int(0.3 * n)):
            continue
        nl = max(len(y) for _x, y in tr)
        if nl < 5:
            nl = 4
        sel = [(x, y) for x, y in tr if len(y) == nl]
        if len(sel) < max(4, int(0.3 * n)):
            continue
        xs = np.array([x for x, _y in sel])
        staves.append([Line(x=xs, y=np.array([y[j] for _x, y in sel])) for j in range(nl)])
    for st in staves:
        for l in st:
            l.mean_y = float(np.mean(l.y))
    staves.sort(key=lambda s: s[0].mean_y)
    # one staff broken into pieces (a gap of several strips: clef, text, a blot): join pieces at the same height
    merged: list[list[Line]] = []
    for st in staves:
        for m in merged:
            a, b = (m, st) if m[0].x[0] <= st[0].x[0] else (st, m)
            gap_strips = (b[0].x[0] - a[0].x[-1]) / (w / n)
            if (len(a) == len(b) and a[0].x[-1] < b[0].x[0]
                    and abs(np.mean([l.y[-1] for l in a]) - np.mean([l.y[0] for l in b])) < (0.7 + 0.2 * gap_strips) * sp):
                for j in range(len(a)):
                    xs = np.concatenate([a[j].x, b[j].x])
                    ys = np.concatenate([a[j].y, b[j].y])
                    m[j] = Line(x=xs, y=ys, mean_y=float(np.mean(ys)))
                break
        else:
            merged.append(st)
    merged.sort(key=lambda s: s[0].mean_y)
    return merged, sp


def _median_filter(a: np.ndarray, k: int) -> np.ndarray:
    k = max(3, k | 1)
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(p, k)
    return np.median(win, axis=1)


def _fill(l: Line, w: int, smooth: bool = True) -> np.ndarray:
    """Dense trace over columns 0..w-1: gaps interpolated, ends held, spikes removed, then smoothed."""
    xs = np.arange(w)
    y = np.interp(xs, l.x, l.y)
    y = _median_filter(y, max(5, w // 60))
    if smooth:
        y = cv2.GaussianBlur(y.reshape(1, -1).astype(np.float32), (0, 0), sigmaX=max(2.0, w / 60.0), borderType=cv2.BORDER_REPLICATE).ravel()
    return y.astype(np.float64)


def line_straightness(lines: list[Line], w: int, sp: float) -> tuple[float, float, float]:
    """(rms90 in staff spaces, std of line angles in degrees, mean abs angle in degrees) over the lines.
    rms is the trimmed (90 %) deviation of the measured centre row from the best straight line."""
    rms, ang = [], []
    for l in lines:
        if len(l.x) < 4:
            continue
        y = l.y
        a, b = np.polyfit(l.x, y, 1)
        r = np.abs(y - (a * l.x + b))
        rms.append(float(np.sqrt(np.mean(r ** 2))) / sp)
        ang.append(float(np.degrees(np.arctan(a))))
    if not rms:
        return float("nan"), float("nan"), float("nan")
    return float(np.percentile(rms, 90)), float(np.std(ang)), float(np.mean(np.abs(ang)))


def straightness_score(rms90: float) -> float:
    return float(np.clip(1.0 - rms90 / 0.25, 0.0, 1.0))


def dewarp_field(staves: list[list[Line]], h: int, w: int) -> np.ndarray:
    """Row offsets o(y, x) (float32 h x w): output row y at column x samples the input row y + o. Each traced line
    becomes horizontal at its mean row; between lines the offset is interpolated linearly, outside held."""
    rows, offs = [], []
    for st in staves:
        for l in st:
            tr = _fill(l, w)
            ym = float(np.mean(l.y))
            rows.append(ym)
            offs.append(tr - ym)
    order = np.argsort(rows)
    R = np.array(rows)[order]
    O = np.array(offs, np.float32)[order]
    # merge near-identical rows (duplicates) by averaging
    keep = np.concatenate([[True], np.diff(R) > 1.0])
    R, O = R[keep], O[keep]
    yy = np.arange(h, dtype=np.float64)
    j = np.clip(np.searchsorted(R, yy) - 1, 0, max(len(R) - 2, 0))
    if len(R) == 1:
        return np.repeat(O[:1], h, axis=0)
    t = np.clip((yy - R[j]) / np.maximum(R[j + 1] - R[j], 1e-6), 0, 1).astype(np.float32)
    fld = (1 - t)[:, None] * O[j] + t[:, None] * O[j + 1]
    # beyond the outer staves: continue the trend between the two outer staves for one staff pitch (a curl or a fan
    # grows steadily down the page), then hold; the next pass finds a staff that is now nearly straight
    if len(staves) >= 2:
        cs = sorted(((float(np.mean([l.mean_y for l in st])), np.mean([_fill(l, w) - np.mean(l.y) for l in st], axis=0)) for st in staves), key=lambda c: c[0])
        for (ra, oa), (rb, ob), edge in ((cs[0], cs[1], "top"), (cs[-1], cs[-2], "bottom")):
            pitch = abs(rb - ra)
            if pitch < 1:
                continue
            grad = (oa - ob) / (ra - rb)                       # offset per row
            if edge == "top":
                ys = np.arange(0, int(max(R[0], 0)))
                d = np.clip(ys - R[0], -pitch, 0)
                base = O[0]
            else:
                ys = np.arange(int(R[-1]) + 1, h)
                d = np.clip(ys - R[-1], 0, pitch)
                base = O[-1]
            if len(ys):
                fld[ys] = base[None, :] + d[:, None].astype(np.float32) * grad[None, :].astype(np.float32)
    return fld


def dewarp_iterative(g: np.ndarray, iters: int = 4) -> tuple[np.ndarray | None, float, float, int]:
    """Make the staff lines of ``g`` straight by repeating trace -> field -> remap. Returns (row offsets o(y, x) in the
    pixels of ``g`` that map the straightened image back onto ``g``: out row y samples row y + o; None when no staff
    was found, staff space of the first trace, rms90 of the first trace (staff spaces), staves in the first trace).
    Repeating matters: with a fan of slopes only some staves are found at first, and each pass straightens the
    neighbours of those, so the next pass finds them."""
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cur, Y = g, yy.copy()
    sp0, rms0, n0 = 0.0, float("nan"), 0
    for it in range(iters):
        staves, sp = trace_staves(cur)
        if not staves:
            break
        rms, _, _ = line_straightness([l for s_ in staves for l in s_], w, sp)
        if it == 0:
            sp0, rms0, n0 = sp, rms, len(staves)
        elif len(staves) <= n0 and rms < 0.04:
            break
        if rms < 0.025 and it > 0:
            break
        off = dewarp_field(staves, h, w).astype(np.float32)
        map_y = yy + off
        cur = cv2.remap(cur, xx, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Y = cv2.remap(Y, xx, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        n0 = max(n0, len(staves))
    if sp0 == 0.0:
        return None, 0.0, float("nan"), 0
    return Y - yy, sp0, rms0, n0


def staff_profile_separation(g: np.ndarray, staves: list[list[Line]], sp: float) -> float:
    """Staff-line sharpness: darkness at the line rows vs midway between lines, in the flat image. 1 = crisp lines,
    0 = the lines are smeared into a grey band (blur, motion, out of focus)."""
    vals_line, vals_gap = [], []
    h, w = g.shape
    xs = np.arange(0, w, 3)
    for st in staves:
        if len(st) < 4:
            continue
        tr = [np.interp(xs, l.x, l.y) for l in st]
        for a, b in zip(tr[:-1], tr[1:]):
            for t in (a, b):
                yi = np.clip(np.round(t).astype(int), 0, h - 1)
                vals_line.append(255.0 - g[yi, xs].mean())
            mid = np.clip(np.round((a + b) / 2).astype(int), 0, h - 1)
            vals_gap.append(255.0 - g[mid, xs].mean())
    if not vals_line:
        return 0.0
    dl, dg = float(np.mean(vals_line)), float(np.mean(vals_gap))
    return float(np.clip((dl - dg) / max(dl, 1.0), 0, 1))


# --------------------------------------------------------------------------------------------- main entry

def _to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _warp(img: np.ndarray, M: np.ndarray, size: tuple[int, int], interp=cv2.INTER_CUBIC) -> np.ndarray:
    return cv2.warpPerspective(img, M, size, flags=interp, borderMode=cv2.BORDER_REPLICATE)


def prepare(img: np.ndarray, quality_gate: bool = True, target_space: float = TARGET_SPACE) -> tuple[np.ndarray, PhotoReport]:
    """Flat, evenly lit, upright, right-sized grayscale page from a phone photo (``img`` BGR or gray uint8).

    Raises :class:`PhotoRejected` when ``quality_gate`` and the photo cannot be read."""
    t0 = time.perf_counter()
    rep = PhotoReport()
    ih, iw = img.shape[:2]
    rep.size_in = (iw, ih)
    big = max(ih, iw)

    # ---- 1. page quadrilateral -> rectangle at native resolution (Mr: input px -> page px, page size W0 x H0)
    quad = find_page_quad(img)
    if quad is not None:
        c = quad.mean(axis=0)
        quad = c + (quad - c) * 1.03           # the hull of a thresholded mask sits a hair inside the paper edge
        m = 0.012
        tl, tr, br, bl = quad
        rep.clipped_sides = [side for side, bad in (("left", min(tl[0], bl[0]) < m * iw), ("right", max(tr[0], br[0]) > (1 - m) * iw),
                                                    ("top", min(tl[1], tr[1]) < m * ih), ("bottom", max(bl[1], br[1]) > (1 - m) * ih)) if bad]
        rw, rh = _rect_size(quad, img.shape)
        W0, H0 = int(round(rw)), int(round(rh))
        Mr = cv2.getPerspectiveTransform(quad.astype(np.float32), np.array([[0, 0], [W0, 0], [W0, H0], [0, H0]], np.float32))
        rep.page_found = True
        rep.quad = [[float(x), float(y)] for x, y in quad]
    else:
        W0, H0, Mr = iw, ih, np.eye(3)
    kE = EST_SIDE / max(W0, H0)           # working image E: the page at long side EST_SIDE
    gray_in = _to_gray(img)

    def working(Mr_, W0_, H0_):
        Ms = np.diag([kE, kE, 1.0]) @ Mr_
        return _warp(gray_in, Ms, (int(round(W0_ * kE)), int(round(H0_ * kE))), cv2.INTER_AREA if kE * 1.0 < 1 else cv2.INTER_LINEAR)

    E = working(Mr, W0, H0)

    # ---- 2. light + 3. skew on the working image
    Ef, uneven, contrast = flatten_light(E)
    rep.contrast = contrast
    ang = estimate_angle(Ef)
    if abs(ang) > 0.15:
        # rotation about the page centre, folded into the page homography (cv2 convention: positive = counter-clockwise)
        Rm = np.vstack([cv2.getRotationMatrix2D((W0 / 2.0, H0 / 2.0), ang, 1.0), [0, 0, 1]])
        Mr = Rm @ Mr
        rep.rotation_deg = float(ang)
        E = working(Mr, W0, H0)
        Ef, _, _ = flatten_light(E)
    Hw, Ww = E.shape

    # ---- 4. staff lines on the working image: iterative straightening
    fieldE, sp, rms0, n_first = dewarp_iterative(Ef)
    rep.staves = n_first
    rep.staff_space_in = sp / kE            # px of the page at native resolution
    if fieldE is None:
        rep.notes.append("staff lines not traced on the working image; the page is flattened without line-based dewarp")
    else:
        rep.line_rms_90 = rms0
        rep.straightness_before = straightness_score(rms0)

    # ---- 5. final geometry: native size, or scaled so the staff space is target_space
    kf = 1.0
    if sp > 0 and not (SPACE_BAND[0] <= sp / kE <= SPACE_BAND[1]):
        kf = target_space / (sp / kE)
    kf = min(kf, 3600.0 / max(W0, H0))
    if abs(kf - 1.0) <= 0.02:
        kf = 1.0
    Wf, Hf = int(round(W0 * kf)), int(round(H0 * kf))
    changed_geom = rep.page_found or abs(rep.rotation_deg) > 0.15 or kf != 1.0
    M = np.diag([kf, kf, 1.0]) @ Mr
    R = _warp(gray_in, M, (Wf, Hf), cv2.INTER_AREA if kf < 1 else cv2.INTER_CUBIC)

    rep.uneven = uneven
    rep.light_corrected = uneven > LIGHT_UNEVEN or contrast < LIGHT_LOW_CONTRAST or rep.page_found
    Rf = R
    if rep.light_corrected:
        Rf, _, _ = flatten_light(R)
        changed_geom = True

    out = Rf
    if fieldE is not None and rep.line_rms_90 > 0.03:
        field = cv2.resize(fieldE, (Wf, Hf), interpolation=cv2.INTER_LINEAR) * (kf / kE)
        yy, xx = np.mgrid[0:Hf, 0:Wf].astype(np.float32)
        out = cv2.remap(Rf, xx, yy + field.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rep.dewarped = True
        changed_geom = True
    rep.scale = float(kf)

    # ---- measure the result
    s2 = EST_SIDE / max(out.shape)
    chk = cv2.resize(out, None, fx=s2, fy=s2, interpolation=cv2.INTER_AREA) if s2 < 1 else out
    chk_staves, sp2 = trace_staves(chk)
    if chk_staves:
        rms_after, rep.parallel_spread_deg, _ = line_straightness([l for s in chk_staves for l in s], chk.shape[1], sp2)
        rep.line_rms_90 = rms_after
        rep.straightness = straightness_score(rms_after)
        rep.separation = staff_profile_separation(chk, chk_staves, sp2)
        rep.staves = len(chk_staves)
        rep.lines = sum(len(s) for s in chk_staves)
    rep.size_out = (out.shape[1], out.shape[0])

    if quality_gate:
        if chk_staves:
            _gate(rep, chk, chk_staves, sp2)
        else:
            _gate_untraced(rep, out)
    if not rep.page_found and chk_staves and changed_geom:
        # no page edge was seen: the desk may be in the picture. Keep the music with a margin (names at the left, lyrics below)
        ys = [l.mean_y for st in chk_staves for l in st]
        xs0 = min(l.x[0] for st in chk_staves for l in st)
        xs1 = max(l.x[-1] for st in chk_staves for l in st)
        mx0, mx1, my = 0.22 * (xs1 - xs0), 0.06 * (xs1 - xs0), 8.0 * sp2
        sc = min(s2, 1.0)
        x0, x1 = int(max(0, xs0 - mx0) / sc), int(min(chk.shape[1], xs1 + mx1) / sc)
        y0, y1 = int(max(0, min(ys) - my) / sc), int(min(chk.shape[0], max(ys) + my + 6 * sp2) / sc)
        x1, y1 = min(x1, out.shape[1]), min(y1, out.shape[0])
        if (x1 - x0) * (y1 - y0) < 0.9 * out.shape[0] * out.shape[1]:
            out = out[y0:y1, x0:x1]
            changed_geom = True
            rep.size_out = (out.shape[1], out.shape[0])
            rep.notes.append(f"cropped to the music: x {x0}-{x1}, y {y0}-{y1}")

    if not changed_geom:
        # flat, even, straight, right-sized: hand back the input untouched
        rep.seconds = time.perf_counter() - t0
        return gray_in, rep
    rep.applied = True
    rep.seconds = time.perf_counter() - t0
    return out, rep


def _gate_untraced(rep: PhotoReport, out: np.ndarray) -> None:
    """The line tracer found nothing; the pipeline's own layout analysis (the one the engine path relies on) decides
    whether there is a readable staff at all."""
    from . import layout

    retake = "Please retake the photo"
    if rep.contrast < MIN_CONTRAST:
        raise PhotoRejected("the page is too dark or too faint to see the notes", f"{retake} in better light.")
    try:
        pg = layout.analyze(out)
    except layout.LayoutError:
        raise PhotoRejected("the staff lines are too blurred, too small or too faint to be found",
                            f"{retake}: hold the phone steady, let it focus, fill the frame with the page and use more light.") from None
    rep.staves = len(pg.staves)
    rep.notes.append(f"layout analysis found {len(pg.staves)} staves")


def _gate(rep: PhotoReport, chk: np.ndarray, staves: list[list[Line]], sp: float) -> None:
    retake = "Please retake the photo"
    if not staves:
        raise PhotoRejected("no staff lines could be found on the straightened page",
                            f"{retake} with the whole page in view, in even light and in focus.")
    h, w = chk.shape
    if rep.separation < MIN_SEPARATION:
        raise PhotoRejected("the picture is blurred, so the staff lines run together",
                            f"{retake}: hold the phone steady, let it focus, and use more light.")
    if rep.contrast < MIN_CONTRAST:
        raise PhotoRejected("the page is too dark or too faint to see the notes", f"{retake} in better light.")
    if rep.straightness < REJECT_STRAIGHTNESS:
        raise PhotoRejected("the page is too curved or creased to straighten", f"{retake} with the page held flat.")
    # cut-off staves: a staff line that starts/ends at the picture edge, or a staff touching the top/bottom edge
    margin_x = 0.035 * w   # strip centres sit half a strip inside; page margins are wider than this
    cut_l = sum(1 for s in staves if min(l.x[0] for l in s) < margin_x)
    cut_r = sum(1 for s in staves if max(l.x[-1] for l in s) > w - 1 - margin_x)
    n = len(staves)
    top = min(l.mean_y for s in staves for l in s)
    bot = max(l.mean_y for s in staves for l in s)
    cut_t = top < 0.6 * sp
    cut_b = bot > h - 0.6 * sp
    if rep.page_found:
        # the page edge is the picture edge: music running into it was cut by the frame, not by the paper
        pass
    cl, cr = rep.clipped_sides, rep.clipped_sides
    cut_l = cut_l >= max(2, n // 2) and "left" in cl
    cut_r = cut_r >= max(2, n // 2) and "right" in cr
    cut_t = cut_t and "top" in cl
    cut_b = cut_b and "bottom" in cl
    if cut_l or cut_r or cut_t or cut_b:
        side = "left" if cut_l else "right" if cut_r else "top" if cut_t else "bottom"
        raise PhotoRejected(f"the staves are cut off at the {side} edge of the picture",
                            f"{retake} with the whole page, including its margins, inside the frame.", cut=True)


FLAT_MIN_STRAIGHTNESS = 0.5   # staff lines this straight before any change, with no camera sign: a scan or render (print 0.84-0.95, phone photos 0.14-0.26)


LIGHT_UNEVEN = 0.035       # paper brightness varying more than this (relative std) is evened out
LIGHT_LOW_CONTRAST = 0.5   # and so is a page this grey


def camera_signs(rep: dict) -> list[str]:
    """What shows that a camera took the picture (``rep``: a report as ``PhotoReport.asdict``, or the photo.json summary with ``pages``): the paper's edge
    inside the frame on two sides at least, uneven light, a turn.  A scan or a render of print shows none of them.  A page found with the paper running
    off the frame on three sides is a change of tone in the margin (a book scan's grey strip), not the paper's edge, and the light is judged by its own
    measure: ``light_corrected`` also follows any page found."""
    if rep.get("pages"):
        return sorted({s for p in rep["pages"] for s in camera_signs(p)})
    signs = []
    if rep.get("page_found") and len(rep.get("clipped_sides") or []) < 3:
        signs.append("page edge")
    if (rep.get("uneven") or 0.0) > LIGHT_UNEVEN or 0 < (rep.get("contrast") or 0.0) < LIGHT_LOW_CONTRAST:   # 0: not measured
        signs.append("light")
    if abs(rep.get("rotation_deg") or 0.0) > 0:
        signs.append("turn")
    return signs


def margin_edge_only(rep: dict) -> bool:
    """The photo step changed the picture only for a page edge that is a margin's change of tone (see ``camera_signs``): a scan or render of print,
    whose paper it also evened out.  The picture keeps that work (a grey scan's words read better evened out); the scan is print, not a photo."""
    changed_for = rep.get("page_found") or rep.get("light_corrected") or abs(rep.get("rotation_deg") or 0.0) > 0
    return bool(changed_for) and not camera_signs(rep)


def flat_page(rep: "PhotoReport") -> bool:
    """A picture of print that needs no photo step: no page edge found, no uneven light, no turn, and staff lines already straight.  The photo step's
    dewarp and crop to the music then only risk the page (a quartet page cut to its last system when 3 of 12 staves were found)."""
    return not (rep.page_found or rep.light_corrected or abs(rep.rotation_deg) > 0) and (rep.straightness_before or 0.0) >= FLAT_MIN_STRAIGHTNESS


def prepare_pages(path: Path | list[Path] | tuple[Path, ...], images: list[Path], workdir: Path) -> list[Path]:
    """Pipeline hook: PDFs pass unchanged; uploaded images are prepared in colour and written over their page PNGs."""
    import json
    from PIL import Image, ImageOps

    paths = [Path(p) for p in path] if isinstance(path, (list, tuple)) else [Path(path)]
    if not paths or all(p.suffix.lower() == ".pdf" for p in paths):
        return images
    img_pairs: list[tuple[int, Path, Path]] = []
    idx = 0
    for p in paths:
        if p.suffix.lower() == ".pdf":
            import pymupdf

            with pymupdf.open(p) as doc:
                idx += doc.page_count
        else:
            if idx < len(images):
                img_pairs.append((idx + 1, p, images[idx]))
            idx += 1
    if not img_pairs or idx != len(images):
        return images
    reports = []
    for page_no, p, img_out in img_pairs:
        try:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        except Exception as e:  # noqa: BLE001
            raise omr.OMRError(f"{p.name}: cannot open as image: {e}") from e
        if max(im.size) > omr.MAX_SIDE:
            k = omr.MAX_SIDE / max(im.size)
            im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        try:
            out, rep = prepare(bgr)
        except PhotoRejected as e:
            if len(img_pairs) == 1:
                raise
            raise PhotoRejected(f"page {page_no} ({p.name}): {e.reason}", e.advice, cut=e.cut) from e
        if rep.applied and flat_page(rep):
            rep.notes.append("no page edge, light or turn found and the staff lines are straight: a flat page, left unchanged")
            rep.applied = False
        if rep.applied:
            if not cv2.imwrite(str(img_out), out):
                raise omr.OMRError(f"cannot write {img_out}")
        reports.append(rep.asdict())
    summary = dict(reports[0])
    if len(reports) > 1:
        summary["applied"] = any(r["applied"] for r in reports)
        summary["page_found"] = any(r["page_found"] for r in reports)
        summary["light_corrected"] = any(r["light_corrected"] for r in reports)
        summary["rotation_deg"] = max((r["rotation_deg"] for r in reports), key=abs)
        summary["pages"] = reports
    (Path(workdir) / "photo.json").write_text(json.dumps(summary, indent=1))
    return images
