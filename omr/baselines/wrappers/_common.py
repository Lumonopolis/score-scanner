"""Shared helpers for wrapper scripts. Wrappers are standalone: `python <wrapper>.py --image IMG --out OUT.xml`.

Contract: exit 0 and write MusicXML (plain or .mxl bytes) to --out; otherwise exit non-zero with the
reason on stderr. No wrapper may substitute an empty or placeholder score on failure.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_args(desc: str = "") -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default=os.environ.get("BASELINES_DEVICE", "cpu"))
    a = ap.parse_args()
    if not a.image.exists():
        fail(f"image not found: {a.image}")
    return a


def fail(msg: str, code: int = 2):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def need_env(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        fail(f"environment variable {name} is not set (see RUN.md)")
    return v


def run(cmd, **kw) -> subprocess.CompletedProcess:
    """Run a subprocess, forward its stderr tail on failure."""
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-3000:])
        sys.stderr.write(p.stderr[-3000:])
        fail(f"{Path(str(cmd[0])).name} exited with code {p.returncode}", p.returncode)
    return p


def workdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="baseline_"))


def _active_spines_after(lines: list[str]) -> int:
    """Active spine count after the given records, following *^ (split) and *v (merge) interpretations."""
    n = None
    for line in lines:
        if not line.strip() or line.startswith("!"):
            continue
        fields = line.split("\t")
        if n is None:
            n = len(fields)
        if all(f.startswith("*") for f in fields):
            n += sum(f == "*^" for f in fields)
            run = 0
            for f in fields + [""]:
                if f == "*v":
                    run += 1
                else:
                    n -= max(run - 1, 0)
                    run = 0
    return n or 1


def ensure_humdrum(text: str) -> str:
    """Models emit spine bodies only: add the **kern exclusive-interpretation header and *- terminators if missing."""
    lines = [l for l in text.strip("\n").split("\n")]
    first = next((i for i, l in enumerate(lines) if l.strip() and not l.startswith("!!")), None)
    if first is None:
        fail("model produced no spine data")
    if not lines[first].startswith("**"):
        lines.insert(first, "\t".join(["**kern"] * (lines[first].count("\t") + 1)))
    if not all(f == "*-" for f in lines[-1].split("\t")):
        lines.append("\t".join(["*-"] * _active_spines_after(lines)))
    return "\n".join(lines) + "\n"


def kern_to_musicxml(kern: str) -> bytes:
    """Humdrum **kern text -> MusicXML bytes using converter21 + music21."""
    import music21
    import converter21
    converter21.register()
    if not kern.strip():
        fail("model produced empty **kern")
    kern = ensure_humdrum(kern)
    d = workdir()
    src, dst = d / "in.krn", d / "out.musicxml"
    src.write_text(kern, encoding="utf-8")
    try:
        score = music21.converter.parse(str(src), format="humdrum", forceSource=True)
    except Exception as e:  # noqa: BLE001 - re-raised with context
        fail(f"music21/converter21 could not parse the model's **kern: {type(e).__name__}: {str(e)[:300]}")
    score.write("musicxml", fp=str(dst))
    return dst.read_bytes()


def abc_to_musicxml(abc: str) -> bytes:
    """ABC text -> MusicXML bytes via Willem Vree's abc2xml.py (path in $ABC2XML_PY)."""
    script = need_env("ABC2XML_PY")
    d = workdir()
    src = d / "in.abc"
    src.write_text(abc, encoding="utf-8")
    p = subprocess.run([sys.executable, script, "-o", str(d), str(src)], capture_output=True, text=True)
    outs = list(d.glob("*.xml"))
    if p.returncode != 0 or not outs:
        fail(f"abc2xml failed (rc={p.returncode}): {(p.stderr or p.stdout)[-500:]}")
    return outs[0].read_bytes()


# ---- page layout helpers used by system-level wrappers (rokot, smt) ----

def load_gray(path: Path):
    from PIL import Image
    im = Image.open(path)
    im.load()
    return im.convert("L")


def find_systems(gray):
    """Detect staves from long horizontal ink runs and group them into systems by the barline joining them.

    A staff is five staff-line rows about one staff-space apart. Two consecutive staves belong to the same system
    when a dark stroke (system barline or brace) runs unbroken through the gap at the left edge of the staves.
    Returns (systems, staff_space) where each system is a list of staves and a staff is (top_line_row, bottom_line_row).
    """
    import numpy as np
    a = np.asarray(gray) < 170
    h, w = a.shape
    rowsum = a.sum(axis=1)
    line_rows = np.where(rowsum > 0.3 * w)[0]
    if len(line_rows) == 0:
        fail("no staff lines found on the page (is this a music page image?)")
    centers, start, prev = [], line_rows[0], line_rows[0]
    for r in line_rows[1:]:
        if r != prev + 1:
            centers.append((start + prev) / 2)
            start = r
        prev = r
    centers.append((start + prev) / 2)
    if len(centers) < 5:
        fail(f"only {len(centers)} staff-line candidates found")
    gaps = np.diff(centers)
    small = gaps[gaps < 2.5 * np.median(gaps)]
    space = float(np.median(small))
    staves, cur = [], [centers[0]]
    for c in centers[1:]:
        if c - cur[-1] < space * 1.6:
            cur.append(c)
        else:
            staves.append(cur)
            cur = [c]
    staves.append(cur)
    staves = [(s[0], s[-1]) for s in staves if len(s) == 5]
    if not staves:
        fail("could not group staff lines into 5-line staves")
    def left(st):
        """Start column of the longest dark run on the staff's top line (the staff's true left edge)."""
        r = int(round(st[0]))
        row = a[r - 1:r + 2].any(axis=0)
        best, best_start, run_start = 0, 0, None
        for x, v in enumerate(list(row) + [False]):
            if v and run_start is None:
                run_start = x
            if not v and run_start is not None:
                if x - run_start > best:
                    best, best_start = x - run_start, run_start
                run_start = None
        return best_start
    systems, cur = [], [staves[0]]
    for prev_st, st in zip(staves, staves[1:]):
        x0 = min(left(prev_st), left(st))
        band = a[int(prev_st[1]) + 3:int(st[0]) - 2, max(0, x0 - 2):x0 + 6]
        connected = band.shape[0] > 0 and bool((band.any(axis=1)).mean() >= 0.9)
        if connected:
            cur.append(st)
        else:
            systems.append(cur)
            cur = [st]
    systems.append(cur)
    return systems, space


def split_units(system):
    """Rokot reads at most two staves at a time: a voice+piano system is [voice] + [piano pair]."""
    n = len(system)
    if n <= 2:
        return [system]
    if n == 3:
        return [system[:1], system[1:]]
    return [system[i:i + 2] for i in range(0, n, 2)]


def crop_box(units_staves, space, height):
    top = max(0, int(units_staves[0][0] - space * 6))
    bot = min(height, int(units_staves[-1][1] + space * 6))
    return top, bot
