"""Which part of the uploaded page is bar n of the score?  The source a singer compares the engraved bar with.

The player's bar numbers count the measures of the joined score (page 1 first).  The page image has the same bars, drawn
between barlines on systems (``layout``).  This module pairs them:

  * per page, the barlines of every system are found the way the lyric reader finds them (``PageReader.bars``, the same
    plan: which staves are voices, whether the last pair is a keyboard stroke), and the bars of the system are numbered
    through the page, system after system, exactly as the page's measures are numbered in the score;
  * the pairing is **only used when the image has as many bars as the score has measures on that page**.  If not, other
    barline readings are tried (all staves, the joined stroke, no note-head test, the missing-barline rule); if none
    gives the score's count the page is reported as ``unmatched`` and the player shows the whole page for its bars, and
    says so.  A crop of the wrong bar is worse than no crop;
  * for each system one strip of the page (every staff of the system and the lyric line below) is kept as a small JPEG;
    a bar is a box on its strip.  The browser cuts the bar out with CSS, so one strip serves all the bars of a system.

Coordinates are pixels of the strip image *as sent* (scaled so a staff space is at most ``MAX_SPACE_PX`` pixels).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import layout

MAX_SPACE_PX = 16.0     # a staff space on the strips is at most this many pixels (a phone shows a bar a few hundred px wide)
JPEG_QUALITY = 78
PAGE_WIDTH = 1500       # the whole-page fallback is sent this wide


@dataclass
class Strip:
    key: str            # "p1s0": page 1, system 0 (the first system of the page)
    page: int
    jpeg: bytes
    w: int
    h: int
    staves: list        # [[top, bottom], ...] of every staff of the system, in strip pixels
    bar_xs: list        # barline x positions, strip pixels (left edge ... right edge)
    origin: tuple = (0, 0, 1.0)   # (x0, y0, scale): strip pixel = (page pixel - (x0, y0)) * scale; tests and debugging only


@dataclass
class PageMap:
    page: int
    n_measures: int
    status: str                       # "ok" | "unmatched" | "no_layout"
    reason: str = ""
    method: str = ""                  # which barline reading matched
    strips: list = field(default_factory=list)
    counts: list = field(default_factory=list)   # image bars per system
    page_jpeg: bytes | None = None    # only when unmatched
    page_size: tuple = (0, 0)


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("could not encode a page strip")
    return buf.tobytes()


def match(reader, plan, n_measures: int) -> tuple[list | None, str, str]:
    """(bars per system, method, reason).  ``bars`` is None when no reading gives ``n_measures`` bars."""
    systems, page = reader.systems, reader.page
    voice_pi = [i for i, v in enumerate(plan.voice) if v]
    vslots = sorted({plan.slots[i][0] for i in voice_pi}) or list(range(max(len(s) for s in systems)))
    allslots = list(range(max(len(s) for s in systems)))

    def each(slots, heads=True):
        return [layout.barlines_each(page.binary, s, [s[k] for k in slots if k < len(s)] or list(s), notehead_test=heads) for s in systems]

    tried = []

    def attempt(name, fn):
        try:
            bars = fn()
        except layout.LayoutError as e:
            tried.append(f"{name}: {e}")
            return None
        total = sum(len(b) - 1 for b in bars)
        tried.append(f"{name}: {total}")
        return bars if total == n_measures else None

    base = None
    try:
        base = [reader.bars(si, plan.joined_bars, vslots) for si in range(len(systems))]
    except layout.LayoutError as e:
        tried.append(f"voice staves: {e}")
    if base is not None:
        total = sum(len(b) - 1 for b in base)
        tried.append(f"voice staves: {total}")
        if total == n_measures:
            return base, "voice staves", ""
        if 0 < n_measures - total <= 4:   # the note-head test rejected a barline set tight against a note
            got = attempt("voice staves + missing barlines", lambda: layout.add_missing_barlines(page.binary, systems, base, vslots, n_measures - total))
            if got:
                return got, "voice staves + missing barlines", ""
        if 0 < total - n_measures <= 4:   # a courtesy key or time signature after a system's last barline
            got = attempt("voice staves, courtesy signatures joined", lambda: layout.merge_courtesy_ends(page.binary, systems, base, vslots))
            if got:
                return got, "voice staves, courtesy signatures joined", ""
    for name, fn in (("every staff", lambda: each(allslots)),
                     ("voice staves without the note-head test", lambda: each(vslots, False)),
                     ("joined stroke", lambda: [layout.barlines(page.binary, s) for s in systems]),
                     ("every staff without the note-head test", lambda: each(allslots, False))):
        got = attempt(name, fn)
        if got:
            return got, name, ""
    return None, "", f"the page image shows a different number of bars from the score's {n_measures} (" + "; ".join(tried) + ")"


def strips_for(page_index: int, reader, bars: list) -> list[Strip]:
    gray = reader.page.gray
    h, w = gray.shape[:2]
    out = []
    systems = reader.systems
    sp0 = layout.staff_space(reader.page)
    for si, (system, b) in enumerate(zip(systems, bars)):
        sp = system[0].space or sp0
        prev_bottom = systems[si - 1][-1].bottom if si else -1e9
        next_top = systems[si + 1][0].top if si + 1 < len(systems) else 1e9
        y0 = max(system[0].top - 4.5 * sp, prev_bottom + 2.5 * sp, 0)
        y1 = min(system[-1].bottom + 6.5 * sp, next_top - 4.5 * sp, h)
        y1 = max(y1, min(h, system[-1].bottom + 2.5 * sp))
        y0, y1 = int(y0), int(np.ceil(y1))
        x0 = int(max(0, min(s.x0 for s in system) - 0.8 * sp))
        x1 = int(min(w, max(s.x1 for s in system) + 0.8 * sp))
        crop = gray[y0:y1, x0:x1]
        k = min(1.0, MAX_SPACE_PX / sp)
        if k < 1.0:
            crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        out.append(Strip(key=f"p{page_index}s{si}", page=page_index, jpeg=_jpeg(crop), w=crop.shape[1], h=crop.shape[0],
                         staves=[[round((s.top - y0) * k, 1), round((s.bottom - y0) * k, 1)] for s in system],
                         bar_xs=[round((x - x0) * k, 1) for x in b], origin=(x0, y0, k)))
    return out


def map_page(page_index: int, gray: np.ndarray, reader, plan, n_measures: int) -> PageMap:
    """The pairing for one page.  ``reader`` is the page's ``lyrics.PageReader`` (None: the layout could not be read)."""
    if reader is None:
        pm = PageMap(page_index, n_measures, "no_layout", "the staves of this page could not be found")
        return _with_page(pm, gray)
    try:
        bars, method, reason = match(reader, plan, n_measures)
    except layout.LayoutError as e:
        return _with_page(PageMap(page_index, n_measures, "no_layout", str(e)), gray)
    if bars is None:
        return _with_page(PageMap(page_index, n_measures, "unmatched", reason), reader.page.gray)
    return PageMap(page_index, n_measures, "ok", method=method, strips=strips_for(page_index, reader, bars), counts=[len(b) - 1 for b in bars])


def _with_page(pm: PageMap, gray: np.ndarray) -> PageMap:
    h, w = gray.shape[:2]
    k = min(1.0, PAGE_WIDTH / w)
    img = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else gray
    pm.page_jpeg, pm.page_size = _jpeg(img), (img.shape[1], img.shape[0])
    return pm


def bar_boxes(maps: list[PageMap]) -> list[dict]:
    """One entry per bar of the joined score, in the player's numbering (page offsets = measures of the pages before)."""
    out, bar = [], 0
    for pm in maps:
        if pm.status == "ok":
            for st in pm.strips:
                for i in range(len(st.bar_xs) - 1):
                    bar += 1
                    out.append({"bar": bar, "page": pm.page, "key": st.key, "x0": st.bar_xs[i], "x1": st.bar_xs[i + 1]})
        else:
            for _ in range(pm.n_measures):
                bar += 1
                out.append({"bar": bar, "page": pm.page, "key": f"p{pm.page}", "unmatched": True, "reason": pm.reason})
    return out


def as_message(maps: list[PageMap], part_slots: dict[str, list[int]] | None = None, sent: set | None = None) -> dict:
    """The source information for the player.  ``sent``: image keys the browser already has (updated here); only the
    other images are included.  ``part_slots``: part name -> the staves of the system it sits on (0 = top)."""
    sent = set() if sent is None else sent
    images, systems = {}, {}
    for pm in maps:
        for st in pm.strips:
            systems[st.key] = {"w": st.w, "h": st.h, "staves": st.staves}
            if st.key not in sent:
                images[st.key] = "data:image/jpeg;base64," + base64.b64encode(st.jpeg).decode()
                sent.add(st.key)
        if pm.page_jpeg is not None:
            key = f"p{pm.page}"
            systems[key] = {"w": pm.page_size[0], "h": pm.page_size[1], "staves": [], "page": True}
            if key not in sent:
                images[key] = "data:image/jpeg;base64," + base64.b64encode(pm.page_jpeg).decode()
                sent.add(key)
    return {"bars": bar_boxes(maps), "systems": systems, "images": images, "parts": part_slots or {},
            "pages": [{"page": pm.page, "status": pm.status, "reason": pm.reason, "method": pm.method} for pm in maps]}
