"""Start-up self-check: what a scan needs from the machine, looked at once when the app starts.

A missing Tesseract language pack, lyric-reader model or player file otherwise shows up as a worse scan (lyrics read with a
weaker engine, a blank player) long after the build that dropped it.  ``run`` returns the problems as text and ``log`` prints
them (one line each, to stderr); it never raises, so a Space with a gap still starts and the gap is in its log.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
REQUIRED_LANGS = ("eng", "deu", "fra", "lat", "fin")
PLAYER_FILES = ("player.js", "player.css", "zip.js", "pitch.js")


def tesseract_langs() -> tuple[set[str] | None, str]:
    """(installed language packs, '') or (None, why tesseract could not be asked)."""
    exe = shutil.which("tesseract")
    if exe is None:
        return None, "the tesseract program is not installed (packages.txt: tesseract-ocr)"
    try:
        out = subprocess.run([exe, "--list-langs"], capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"tesseract --list-langs failed: {e}"
    return {l.strip() for l in out.splitlines()[1:] if l.strip()}, ""


def run(root: Path | None = None) -> list[str]:
    root = Path(root or HERE)
    problems: list[str] = []
    langs, why = tesseract_langs()
    if langs is None:
        problems.append(why)
    else:
        missing = [l for l in REQUIRED_LANGS if l not in langs]
        if missing:
            problems.append("Tesseract language packs missing: " + ", ".join(missing) + " (packages.txt: " + ", ".join("tesseract-ocr-" + m for m in missing) + ")")
    model = Path(os.environ.get("SCORESCAN_LYRIC_MODEL") or root / "lyricreader" / "model" / "lyricreader.onnx")
    if not model.exists():
        problems.append(f"lyric reader model not found ({model}): lyrics are read with Tesseract only")
    elif model.stat().st_size < 1024:
        problems.append(f"lyric reader model {model} is {model.stat().st_size} bytes: a Git LFS pointer, not the model (LFS rule for *.onnx not applied)")
    player = root / "static" / "score_player"
    for f in PLAYER_FILES:
        if not (player / f).exists():
            problems.append(f"player file missing: {player / f}")
    vend = player / "vendor"
    if vend.is_dir():
        for f in vend.glob("*.js"):
            if f.stat().st_size < 1024 and b"git-lfs" in f.read_bytes()[:200]:
                problems.append(f"{f} is a Git LFS pointer (LFS rule for static/score_player/vendor/*.js not applied)")
    cop = os.environ.get("COPISTERIA_DIR")
    if cop and not (Path(cop) / "models" / "evidence-2m.pt").exists():
        problems.append(f"copista weights missing in {cop}/models")
    return problems


def log(root: Path | None = None, stream=None) -> list[str]:
    stream = stream or sys.stderr
    problems = run(root)
    for p in problems:
        print("SELFCHECK PROBLEM:", p, file=stream, flush=True)
    if not problems:
        print("selfcheck: Tesseract packs, lyric reader model and player files present", file=stream, flush=True)
    return problems
