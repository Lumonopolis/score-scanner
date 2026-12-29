"""Page layout analysis for printed scores: deskew, staff lines, systems, barlines.

Pure OpenCV/numpy; no learned model. All coordinates are in the deskewed image returned by ``analyze``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import collections
import hashlib
import os
import threading

import cv2
import numpy as np


class LayoutError(RuntimeError):
    pass


@dataclass
class Staff:
    lines: list[int]  # 5 y positions
    x0: int
    x1: int

    @property
    def top(self):
        return self.lines[0]

    @property
    def bottom(self):
        return self.lines[-1]

    @property
    def space(self):
        return (self.lines[-1] - self.lines[0]) / 4.0


@dataclass
class Page:
    gray: np.ndarray  # deskewed grayscale
    binary: np.ndarray  # ink = 255
    staves: list[Staff] = field(default_factory=list)
    angle: float = 0.0


def _binarize(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, b = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return b


SKEW_DOWNSCALE = int(os.environ.get('SCORESCAN_SKEW_DOWNSCALE', '1'))  # 2 = Hough on a half-size image: 4x faster, drops skews below ~0.1 deg (default 1: unchanged behaviour)


def estimate_skew(binary: np.ndarray) -> float:
    """Skew angle in degrees from long near-horizontal line segments (staff lines)."""
    h, w = binary.shape
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 25), 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    if SKEW_DOWNSCALE > 1:  # Hough on the staff-line image costs time proportional to its pixels; the angle does not need them
        lines = (cv2.resize(lines, None, fx=1 / SKEW_DOWNSCALE, fy=1 / SKEW_DOWNSCALE, interpolation=cv2.INTER_AREA) > 40).astype(np.uint8) * 255
        w //= SKEW_DOWNSCALE
    segs = cv2.HoughLinesP(lines, 1, np.pi / 1800, threshold=max(80 // SKEW_DOWNSCALE, w // 8), minLineLength=w // 4, maxLineGap=max(1, w // 50))
    if segs is None:
        return 0.0
    ang = []
    for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) < 8:
            ang.append(a)
    return float(np.median(ang)) if ang else 0.0


def deskew(gray: np.ndarray) -> tuple[np.ndarray, float]:
    ang = estimate_skew(_binarize(gray))
    if abs(ang) < 0.05:
        return gray, ang
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255), ang


def _longest_run(mask: np.ndarray, gap: int) -> tuple[int, int]:
    """Start and end of the longest run of True values, bridging gaps of up to ``gap`` False values."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        raise LayoutError("staff has no continuous line segment")
    best, start, prev = (idx[0], idx[0]), idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap:
            if prev - start > best[1] - best[0]:
                best = (start, prev)
            start = i
        prev = i
    if prev - start > best[1] - best[0]:
        best = (start, prev)
    return int(best[0]), int(best[1])


def _complete_four_line_staves(cents: list[float], prof: np.ndarray, w: int) -> list[float]:
    """Add the fifth line of a staff of which only four evenly spaced lines were found.

    A line can drop out of the long-run profile where text or a dynamic mark sits on it (found on a hymnal scan: the
    bass staff of the first system). A group of exactly four evenly spaced lines that cannot be part of a five-line
    group, with the spacing of the page's complete staves, gets the missing line at the position (above or below) where
    the line profile is stronger, provided the profile there reaches 8 % of the page width; otherwise nothing is added
    and the staff stays missing (the layout then fails loudly downstream rather than guessing).
    """
    def five(i):
        if i + 4 >= len(cents):
            return False
        d = np.diff(cents[i:i + 5])
        return d.min() > 0 and d.max() / d.min() < 1.35 and 4 < d.mean() < 80
    covered = set()
    i = 0
    while i + 4 < len(cents):
        if five(i):
            covered.update(range(i, i + 5))
            i += 5
        else:
            i += 1
    spacings = [np.diff(cents[i:i + 5]).mean() for i in range(len(cents) - 4) if five(i)]
    if not spacings:
        return cents
    sp = float(np.median(spacings))
    out = list(cents)
    i = 0
    while i + 3 < len(cents):
        if i in covered or any(j in covered for j in range(i, i + 4)):
            i += 1
            continue
        g = cents[i:i + 4]
        d = np.diff(g)
        if d.min() > 0 and d.max() / d.min() < 1.35 and abs(d.mean() - sp) < 0.2 * sp:
            cands = [g[0] - d.mean(), g[-1] + d.mean()]
            vals = [prof[int(round(c)) - 2:int(round(c)) + 3].max() if 2 <= c < len(prof) - 3 else 0 for c in cands]
            k = int(np.argmax(vals))
            if vals[k] >= 0.08 * w:
                out.append(cands[k])
            i += 4
        else:
            i += 1
    return sorted(out)


def _line_centres(prof: np.ndarray, thr: float) -> list[float]:
    """Centres of the horizontal ink rows above ``thr``; rows closer than a third of a staff space are one line."""
    rows = np.where(prof > thr)[0]
    if len(rows) == 0:
        return []
    cents, start = [], rows[0]
    for a, b in zip(rows, rows[1:]):
        if b - a > 1:
            cents.append((start + a) / 2.0)
            start = b
    cents.append((start + rows[-1]) / 2.0)
    return cents


def _merge_close(cents: list[float], prof: np.ndarray) -> list[float]:
    """A fermata, tie or text stroke touching a staff line leaves a second row a pixel or two away from it; keep the
    stronger one. The staff spacing is taken as the median of the gaps between lines."""
    if len(cents) < 6:
        return cents
    gaps = np.diff(cents)
    sp = float(np.median(gaps[(gaps > 4) & (gaps < 40)])) if ((gaps > 4) & (gaps < 40)).any() else 0.0
    if not sp:
        return cents
    out = [cents[0]]
    for c in cents[1:]:
        if c - out[-1] < 0.33 * sp:
            if prof[int(round(c))] > prof[int(round(out[-1]))]:
                out[-1] = c
        else:
            out.append(c)
    return out


def _fill_inner_gap(cents: list[float]) -> list[float]:
    """A faint scan can lose one inner line of a staff: four lines whose gaps are (1, 1, 2) or (1, 2, 1) or (2, 1, 1)
    spaces get the middle line of the double gap, provided the four lines are a run of their own (a gap of at least
    three spaces on both sides) and the spacing is that of the page's complete staves."""
    five = [np.diff(cents[i:i + 5]) for i in range(len(cents) - 4)]
    five = [d for d in five if d.min() > 0 and d.max() / d.min() < 1.35 and 4 < d.mean() < 80]
    if not five or len(cents) < 4:
        return cents
    sp = float(np.median([d.mean() for d in five]))
    out, i = list(cents), 0
    add = []
    while i + 3 < len(cents):
        g = np.diff(cents[i:i + 4]) / sp
        before = (cents[i] - cents[i - 1]) / sp if i > 0 else 9.0
        after = (cents[i + 4] - cents[i + 3]) / sp if i + 4 < len(cents) else 9.0
        k = [j for j in range(3) if 1.8 <= g[j] <= 2.2]
        if len(k) == 1 and all(0.8 <= g[j] <= 1.2 for j in range(3) if j != k[0]) and before >= 2.5 and after >= 2.5:
            add.append((cents[i + k[0]] + cents[i + k[0] + 1]) / 2)
            i += 4
        else:
            i += 1
    return sorted(out + add)


def _group_staves(lines: np.ndarray, prof: np.ndarray, cents: list[float], w: int) -> list[Staff]:
    cents = _complete_four_line_staves(_fill_inner_gap(_merge_close(cents, prof)), prof, w)
    staves, i = [], 0
    while i + 4 < len(cents):
        g = cents[i:i + 5]
        d = np.diff(g)
        if d.min() > 0 and d.max() / d.min() < 1.35 and 4 < d.mean() < 80:
            ys = [int(round(v)) for v in g]
            tol = max(2, int(round(0.3 * (ys[-1] - ys[0]) / 4)))  # lines may drift a few pixels over the page width
            cov = sum((lines[max(0, y - tol):y + tol + 1] > 0).any(axis=0).astype(int) for y in ys)
            x0, x1 = _longest_run(cov >= 4, gap=max(40, int(8 * (ys[-1] - ys[0]) / 4)))  # notes and slurs interrupt lines
            staves.append(Staff(ys, x0, x1))
            i += 5
        else:
            i += 1
    return staves


def find_staves(binary: np.ndarray) -> list[Staff]:
    """Staves of the page. The line threshold starts at 25 % of the page width; on scans where notes and text break the
    lines (low resolution, dense systems) it is lowered in steps, and the setting that yields the most staves of one
    consistent line spacing wins (a staff-like false positive needs five evenly spaced long strokes, which text and
    stems do not give)."""
    h, w = binary.shape
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(31, w // 30), 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    prof = lines.sum(axis=1) / 255.0
    if not len(_line_centres(prof, 0.25 * w)):
        raise LayoutError("no staff lines found")
    best: list[Staff] = []
    for frac in (0.25, 0.18, 0.12):
        st = _group_staves(lines, prof, _line_centres(prof, frac * w), w)
        if st:
            sp = np.median([s.space for s in st])
            st = [s for s in st if abs(s.space - sp) <= 0.25 * sp]
        if len(st) > len(best):
            best = st
    if not best:
        raise LayoutError("staff lines found but none group into five-line staves")
    return best


def _binarize_local(gray: np.ndarray) -> np.ndarray:
    """Local-mean threshold: keeps the hairline staff lines and barlines of faint scans that a global Otsu threshold drops."""
    return cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, 41, 8)


_ANALYZE_CACHE: "collections.OrderedDict[str, object]" = collections.OrderedDict()
_ANALYZE_LOCK = threading.Lock()


def analyze(gray: np.ndarray) -> Page:
    """Layout of a page image, memoised by the image's content (the pipeline analyses a page for the first-system
    crop, again for the lyric reader and again for the margin names; the work is done once).  ``LayoutError`` is
    cached too, so a page that fails fails fast the second time."""
    key = hashlib.blake2b(np.ascontiguousarray(gray).tobytes(), digest_size=16).hexdigest() + str(gray.shape)
    with _ANALYZE_LOCK:
        hit = _ANALYZE_CACHE.get(key)
        if hit is not None:
            _ANALYZE_CACHE.move_to_end(key)
    if hit is None:
        try:
            hit = _analyze(gray)
        except LayoutError as e:
            hit = e
        with _ANALYZE_LOCK:
            _ANALYZE_CACHE[key] = hit
            while len(_ANALYZE_CACHE) > 4:
                _ANALYZE_CACHE.popitem(last=False)
    if isinstance(hit, LayoutError):
        raise hit
    return hit


def _analyze(gray: np.ndarray) -> Page:
    """Staves are searched on the global-threshold image and on the local-threshold image; the one that yields more
    staves is used for the page (its barlines too)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    g, ang = deskew(gray)
    best = None
    err = None
    for b in (_binarize(g), _binarize_local(g)):
        try:
            st = find_staves(b)
        except LayoutError as e:
            err = err or e
            continue
        if best is None or len(st) > len(best[1]):
            best = (b, st)
    if best is None:
        raise err
    return Page(g, best[0], best[1], ang)


def group_systems(staves: list[Staff], per_system: int) -> list[list[Staff]]:
    """Consecutive chunks of ``per_system`` staves (the staff count per system comes from the recognised score).

    A page whose staff count is not a multiple (a system with a tacet voice staff, or a missed staff) raises
    LayoutError: guessing would attach lyrics to the wrong systems.
    """
    if per_system < 1 or len(staves) % per_system:
        raise LayoutError(f"{len(staves)} staves detected on the page; the score has {per_system} staves per system")
    return [staves[i:i + per_system] for i in range(0, len(staves), per_system)]


def group_page_systems(page: Page, per_system: int) -> tuple[list[list[Staff]], set[int]]:
    """Group ``page.staves`` into systems of ``per_system`` staves, tolerating a missed or tacet staff when
    the page's drawn system lines (``joined_groups``) isolate the complete systems cleanly.

    Returns ``(systems, incomplete)`` where ``incomplete`` holds indices of systems with fewer than ``per_system``
    staves. Raises ``LayoutError`` if no complete system is identified or any drawn group exceeds ``per_system``.
    """
    if per_system < 1:
        raise LayoutError(f"{len(page.staves)} staves detected on the page; the score has {per_system} staves per system")
    if len(page.staves) % per_system == 0:
        return group_systems(page.staves, per_system), set()
    groups = joined_groups(page)
    complete = [i for i, g in enumerate(groups) if len(g) == per_system]
    if not complete or any(len(g) > per_system for g in groups):
        raise LayoutError(f"{len(page.staves)} staves detected on the page; the score has {per_system} staves per system")
    return groups, {i for i, g in enumerate(groups) if len(g) != per_system}


def barlines(binary: np.ndarray, system: list[Staff]) -> list[float]:
    """x positions of measure boundaries in a system: the left edge, each barline, the right edge.

    Uses the last two staves of the system (a piano pair: a barline there is one unbroken vertical stroke
    from the top line of the upper staff to the bottom line of the lower), or the single staff.
    """
    pair = system[-2:] if len(system) >= 2 else system[-1:]
    y0, y1 = pair[0].top, pair[-1].bottom
    sp = pair[0].space
    x0 = min(s.x0 for s in pair)
    x1 = max(s.x1 for s in pair)
    band = binary[y0:y1 + 1, x0:x1 + 1] > 0
    # close tiny gaps from staff-line removal artefacts / scan noise
    cov = band.mean(axis=0)
    # a vertical run test: longest run of ink per column
    need = 0.93 if len(pair) == 2 else 0.97
    cols = np.where(cov >= need)[0]
    if len(cols) == 0:
        raise LayoutError("no barlines found in system")
    groups, start = [], cols[0]
    for a, b in zip(cols, cols[1:]):
        if b - a > max(2, int(0.18 * sp)):
            groups.append((start, a))
            start = b
    groups.append((start, cols[-1]))
    centres = [x0 + (a + b) / 2.0 for a, b in groups]
    # thick or stem-like groups are not barlines: a barline stroke is thin (< 0.6 space)
    keep = [c for c, (a, b) in zip(centres, groups) if (b - a + 1) <= 0.6 * sp]
    # merge double / final barlines (closer than 1.5 spaces)
    left = float(min(s.x0 for s in system))
    right = float(max(s.x1 for s in system))
    out: list[float] = [left]
    for c in keep:
        if c - out[-1] < 1.5 * sp:
            if len(out) > 1:
                out[-1] = c  # double / final barline: keep the outer stroke
        else:
            out.append(c)
    if right - out[-1] > 8 * sp:
        out.append(right)  # a whole measure's width is left: its closing stroke was not isolated
    return out


def barlines_each(binary: np.ndarray, system: list[Staff], staves: list[Staff], notehead_test: bool = True) -> list[float]:
    """Measure boundaries for choir staves whose barlines are not one joined stroke.

    A barline is a thin full-height stroke found strongly (>= 97 % of the staff height inked) on at least one staff
    and at least half inked at the same x on every other staff. A stem is as tall as a staff but it is on one staff
    only, so the second condition removes stems; the relaxed second condition tolerates a faint or broken stroke
    on one staff of a scan.
    """
    strong = [_barline_centres(binary, st, notehead_test) for st in staves]
    sp = staves[0].space
    cands = sorted({c for s in strong for c in s})
    # a stem seen as a stroke on one staff may sit next to a notehead on the other: reject on any staff
    if notehead_test:
        cands = [c for c in cands if not any(_has_notehead(binary, st, c) for st in staves)]
    keep = []
    for c in cands:
        if keep and abs(c - keep[-1]) <= 0.6 * sp:
            continue
        ok = True
        for st, s in zip(staves, strong):
            if any(abs(c - d) <= 0.6 * sp for d in s):
                continue
            if _coverage_near(binary, st, c, 0.5 * sp) < 0.5:
                ok = False
                break
        if ok:
            keep.append(c)
    left = float(min(s.x0 for s in system))
    right = float(max(s.x1 for s in system))
    out: list[float] = [left]
    for c in keep:
        if c - out[-1] < 1.5 * sp:
            if len(out) > 1:
                out[-1] = c  # double / final barline: keep the outer stroke
        else:
            out.append(c)
    if right - out[-1] > 3 * sp:
        out.append(right)  # the system's last barline sits on the staff end; it is not always isolated
    if len(out) < 2:
        raise LayoutError("no barlines found in system")
    return out


def _coverage_near(binary: np.ndarray, st: Staff, x: float, tol: float) -> float:
    x0, x1 = max(0, int(x - tol)), min(binary.shape[1], int(x + tol) + 1)
    band = binary[st.top:st.bottom + 1, x0:x1] > 0
    return float(band.mean(axis=0).max()) if band.size else 0.0


import os
BAR_STRONG = float(os.environ.get('SCORESCAN_BAR_STRONG', '0.97'))   # ink fraction of the staff height for a barline stroke


def _barline_centres(binary: np.ndarray, st: Staff, notehead_test: bool = True) -> list[float]:
    band = binary[st.top:st.bottom + 1, st.x0:st.x1 + 1] > 0
    cov = band.mean(axis=0)
    cols = np.where(cov >= BAR_STRONG)[0]
    if len(cols) == 0:
        return []
    sp = st.space
    groups, start = [], cols[0]
    for a, b in zip(cols, cols[1:]):
        if b - a > max(2, int(0.18 * sp)):
            groups.append((start, a))
            start = b
    groups.append((start, cols[-1]))
    return [st.x0 + (a + b) / 2.0 for a, b in groups
            if (b - a + 1) <= 0.6 * sp and not (notehead_test and _has_notehead(binary, st, st.x0 + (a + b) / 2.0))]


def _has_notehead(binary: np.ndarray, st: Staff, x: float) -> bool:
    """True when ink around column ``x`` is much wider than a barline stroke somewhere between two staff lines.

    A stem is as tall as a staff, and in a homophonic hymn the stems of the soprano and bass notes of a beat stand at
    the same x on both staves, so the "also inked on the other staves" test cannot tell them from a barline. A stem
    ends in a notehead (about 1.2 spaces wide); a barline has the same thin width over its whole height.
    """
    sp = st.space
    xi = int(round(x))
    lo_off, hi_off = int(0.25 * sp), int(0.8 * sp)
    for a, b in zip(st.lines, st.lines[1:]):
        y = int(round((a + b) / 2))
        rows = binary[max(0, y - 3):y + 4]
        for side in (-1, 1):
            x0, x1 = sorted((xi + side * lo_off, xi + side * hi_off))
            win = rows[:, max(0, x0):x1 + 1] > 0
            if win.size and win.mean() > 0.4:
                return True
    return False


def add_missing_barlines(binary: np.ndarray, systems: list[list[Staff]], bars: list[list[float]], slots: list[int],
                         deficit: int) -> list[list[float]]:
    """Add up to ``deficit`` barlines that the notehead test rejected (a note set tight against the barline looks like
    a stem and its head). Used only when the recognised score has more measures than the image layout found, so the
    measure count of the score acts as the prior; candidates are strong strokes on every voice staff, ranked by their
    weakest staff, and never closer than 1.5 spaces to a barline already found. The caller still requires the
    totals to agree before using the result."""
    cands = []
    for si, (system, b) in enumerate(zip(systems, bars)):
        staves = [system[k] for k in slots if k < len(system)] or list(system)
        sp = staves[0].space
        try:
            relaxed = barlines_each(binary, system, staves, notehead_test=False)
        except LayoutError:
            continue
        for c in relaxed[1:-1]:
            if all(abs(c - x) > 1.5 * sp for x in b):
                cands.append((min(_coverage_near(binary, st, c, 0.3 * sp) for st in staves), si, c))
    out = [list(b) for b in bars]
    for _, si, c in sorted(cands, reverse=True)[:deficit]:
        sp = systems[si][0].space
        if all(abs(c - x) > 1.5 * sp for x in out[si]):
            out[si] = sorted(out[si] + [c])
    return out


def merge_courtesy_ends(binary: np.ndarray, systems: list[list[Staff]], bars: list[list[float]], slots: list[int]) -> list[list[float]]:
    """Join a system's last segment to the bar before it when the staff runs on past the last barline with no closing
    stroke (a courtesy key, time or clef change). Only for pages with more bars than the score; the caller checks totals."""
    out = [list(b) for b in bars]
    for si, (system, b) in enumerate(zip(systems, bars)):
        staves = [system[k] for k in slots if k < len(system)] or list(system)
        sp = staves[0].space
        if len(b) >= 3 and b[-1] - b[-2] <= 12 * sp and all(_coverage_near(binary, st, b[-1] - 0.2 * sp, 0.3 * sp) < 0.5 for st in staves):
            out[si] = b[:-2] + [b[-1]]
    return out


def staff_space(page: Page) -> float:
    """Median staff space (pixels between two staff lines) of the page."""
    return float(np.median([st.space for st in page.staves]))


def joined_groups(page: Page) -> list[list[Staff]]:
    """Staves grouped into systems from the image alone (no knowledge of the score): two neighbouring staves belong to
    one system when some pixel column between them is inked in at least 90 % of its rows over the whole page width - a
    system line, a brace or a barline drawn through the gap (a stem is far shorter than the gap; lyrics between the
    staves of a hymnal system do not matter).  Staff extents are not used (they are unreliable on faded scans)."""
    st = sorted(page.staves, key=lambda s: s.top)
    if not st:
        return []
    b = page.binary
    # the dark strip a photographed page edge leaves just outside the music (or a scanner's black border) is as tall as the
    # page and would join every staff into one system: only columns near the staves (6 staff spaces of slack, the staff
    # extents are unreliable) and away from the outer 2 % of the width count
    w, sp = b.shape[1], staff_space(page)
    x0 = max(int(0.02 * w), int(min(s.x0 for s in st) - 6 * sp))
    x1 = min(int(0.98 * w), int(max(s.x1 for s in st) + 6 * sp))
    if x1 - x0 < 8:
        x0, x1 = 0, b.shape[1]
    groups, cur = [], [st[0]]
    for a, c in zip(st, st[1:]):
        band = b[int(a.bottom) + 3:int(c.top) - 2, x0:x1]
        if band.shape[0] > 0:  # a line a resampled photo leaves a pixel or two off the vertical is bridged by a closing
            band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((9, 5), np.uint8))  # also bridges short breaks
        if band.shape[0] > 0 and bool((band > 0).mean(axis=0).max() >= 0.9):
            cur.append(c)
        else:
            groups.append(cur)
            cur = [c]
    groups.append(cur)
    if len(st) >= 3 and all(len(g) == 1 for g in groups):
        groups = _groups_by_gaps(st) or groups
    return groups


def _groups_by_gaps(st: list[Staff]) -> list[list[Staff]] | None:
    """Fallback when no system line was seen (a photo's thin lines can break up): staves whose gaps are clearly of two
    sizes (the gap inside a system, about 1.5 times smaller than the gap between systems) are grouped by the gap size.
    Needs both sizes to be consistent (every gap within 25 % of its group's median) and at least 1.35 apart; else None."""
    gaps = [c.top - a.bottom for a, c in zip(st, st[1:])]
    lo, hi = min(gaps), max(gaps)
    if hi < 1.35 * lo:
        return None
    cut = (lo + hi) / 2.0
    small = sorted(g for g in gaps if g < cut)
    big = sorted(g for g in gaps if g >= cut)
    ms, mb = small[len(small) // 2], big[len(big) // 2]
    if mb < 1.35 * ms or any(abs(g - ms) > 0.25 * ms for g in small) or any(abs(g - mb) > 0.25 * mb for g in big):
        return None
    groups, cur = [], [st[0]]
    for g, c in zip(gaps, st[1:]):
        if g < cut:
            cur.append(c)
        else:
            groups.append(cur)
            cur = [c]
    groups.append(cur)
    return groups


def first_system_crop(page: Page, min_staves: int = 2) -> tuple[np.ndarray, int] | None:
    """The first system of the page (deskewed grey pixels, including the lyric strip under it) and the number of staves
    it holds, or None when the page has no system line information (every staff alone while the page has several): then
    no crop is made, rather than a crop that may hold half a system."""
    groups = joined_groups(page)
    if not groups:
        return None
    first = groups[0]
    if (len(first) < min_staves and len(page.staves) >= min_staves) or len(first) > 4:
        return None  # no system line found, or one that joins the whole page: no reliable first system
    sp = staff_space(page)
    h = page.gray.shape[0]
    y0 = max(0, int(first[0].top - 6 * sp))
    # below the last staff: room for a lyric line (5 staff spaces), but stop before the next system's tallest stems and
    # ledger lines (about 6.5 spaces above its top staff line): a sliver of the next system makes the engine read a phantom one
    y1 = first[-1].bottom + 5 * sp
    if len(groups) > 1:
        y1 = min(y1, groups[1][0].top - 6.5 * sp)
    y1 = int(min(h, max(y1, first[-1].bottom + 3 * sp)))
    if y1 - y0 < 8 * sp:
        return None
    return page.gray[y0:y1, :], len(first)


def detect_incipit_stub(page: Page) -> tuple[int, int, int, int] | None:
    """Detect a detached left-margin mensural incipit stub on System 1 and return ``(x0, y0, x1, y1)`` to whiten.

    Strict geometric signature (0 false positives across 533 real-print choral pages):
    >= 2 equal-size systems (K >= 2), System 1 indented >= 4 % of page width relative to System 2,
    every staff of System 1 showing a short 5-line stub separated from the main system by a clean
    all-staves horizontal-line gap containing a continuous vertical system bracket (>= 75 % height).
    """
    staves = page.staves
    if len(staves) < 4:
        return None
    h, w = page.binary.shape[:2]
    sp = float(np.median([s.space for s in staves]))
    if sp < 4:
        return None
    gaps = [staves[i + 1].top - staves[i].bottom for i in range(len(staves) - 1)]
    systems, best_ratio = None, 1.2
    for k in range(2, min(11, len(staves) // 2 + 1)):
        if len(staves) % k != 0:
            continue
        inner = [gaps[i] for i in range(len(gaps)) if (i + 1) % k != 0]
        outer = [gaps[i] for i in range(len(gaps)) if (i + 1) % k == 0]
        if inner and outer and max(inner) > 0:
            ratio = min(outer) / max(inner)
            if ratio > best_ratio:
                best_ratio = ratio
                systems = [staves[i:i + k] for i in range(0, len(staves), k)]
    if not systems or len(systems) < 2:
        return None

    sys1, sys2 = systems[0], systems[1]
    k = len(sys1)
    hk = max(8, int(round(1.2 * sp)))
    horiz = cv2.morphologyEx(page.binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1)))
    tol = max(2, int(round(0.35 * sp)))

    def staff_x_mask(st: Staff) -> np.ndarray:
        cov = sum((horiz[max(0, y - tol):min(h, y + tol + 1)] > 0).any(axis=0).astype(np.int32) for y in st.lines)
        return cov >= 4

    s2_masks = [staff_x_mask(s) for s in sys2]
    s2_x0s = [int(np.where(m)[0][0]) for m in s2_masks if m.any()]
    s2_x1s = [int(np.where(m)[0][-1]) for m in s2_masks if m.any()]
    if len(s2_x0s) < k:
        return None
    s2_x0 = int(np.median(s2_x0s))
    s2_x1 = int(np.median(s2_x1s))
    if s2_x1 - s2_x0 < 0.5 * w:
        return None

    s1_masks = [staff_x_mask(s) for s in sys1]
    any_s1 = np.zeros(w, dtype=np.int32)
    for m in s1_masks:
        any_s1 += m.astype(np.int32)
    all_cols = np.where(any_s1 >= k)[0]
    if len(all_cols) == 0:
        return None
    first_x = int(all_cols[0])
    if first_x - s2_x0 < 0.04 * w:
        return None

    search_lo = first_x + int(round(3.0 * sp))
    search_hi = min(w - 1, first_x + int(round(0.22 * w)))
    if search_hi <= search_lo:
        return None
    zero_cols = np.where(any_s1[search_lo:search_hi] == 0)[0] + search_lo
    if len(zero_cols) == 0:
        return None

    gaps_x = []
    a = prev = int(zero_cols[0])
    for x in zero_cols[1:]:
        x = int(x)
        if x - prev > 2:
            gaps_x.append((a, prev))
            a = x
        prev = x
    gaps_x.append((a, prev))

    sys_y0, sys_y1 = int(sys1[0].top), int(sys1[-1].bottom)
    for gx0, gx1 in gaps_x:
        gw = gx1 - gx0 + 1
        if gw < max(5, int(round(0.45 * sp))) or gw > int(round(5.0 * sp)):
            continue
        if any(int(m[first_x:gx0].sum()) < int(round(2.5 * sp)) for m in s1_masks):
            continue
        right_cols = np.where(any_s1[gx1 + 1:] >= max(1, k - 1))[0] + (gx1 + 1)
        if len(right_cols) == 0 or int(right_cols[-1]) < s2_x1 - 0.1 * w or (int(right_cols[-1]) - int(right_cols[0])) < 0.45 * w:
            continue
        band = page.binary[sys_y0:sys_y1 + 1, max(0, gx0 - 4):min(w, gx1 + 8)]
        if band.size == 0:
            continue
        col_fill = (band > 0).mean(axis=0)
        if float(col_fill.max()) < 0.75:
            continue
        bracket_x = max(0, gx0 - 4) + int(np.where(col_fill >= 0.75)[0][0])
        x0 = max(0, int(first_x - 0.8 * sp))
        x1 = min(gx1, bracket_x - max(4, int(round(0.35 * sp))))
        y0 = max(0, int(sys_y0 - 2.5 * sp))
        y1 = min(h, int(sys_y1 + 2.5 * sp))
        if x1 > x0 + int(round(2.0 * sp)):
            return (x0, y0, x1, y1)
    return None


def mask_incipit_stub(gray: np.ndarray, page: Page | None = None) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Whiten a detached System 1 mensural incipit stub if present; returns ``(gray_out, box_or_None)``."""
    pg = page if page is not None else analyze(gray)
    box = detect_incipit_stub(pg)
    if box is None:
        return gray, None
    out = pg.gray.copy()
    x0, y0, x1, y1 = box
    out[y0:y1, x0:x1] = 255
    return out, box
