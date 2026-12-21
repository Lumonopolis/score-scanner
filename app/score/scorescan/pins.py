"""The engine versions the app is checked against, pinned so that a Space restart or a new machine reads with the same code and weights.

copista (Apache-2.0): code from GitHub at ``COPISTERIA_COMMIT``, weights from the Hugging Face Hub at the commits in ``COPISTA_WEIGHTS``.
The sheet-music-scanner reader (MIT): code pinned in the requirements (``sheet-model`` @ bb89bff), weights at ``READER_REVISION`` (the
commit of tag v1.0, which the repository's owner could move).  To move a pin: change it here, run the real-engine tests and the photo
benchmark (RUN.md), redeploy."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

COPISTERIA_REPO = "https://github.com/kobimusic/copisteria"
COPISTERIA_COMMIT = "9d7583ff83e365b189eca52ba8d162a53f3ed848"   # 2026-12-05
COPISTA_WEIGHTS = {   # Hub repository: (commit, files)
    "kobimusic/copista-28m": ("44464d11234a22ba23634ec8eb1e31e3b012021a", ("small/*.pt",)),
    "kobimusic/copista-2m": ("c37d89e1e52edc95c1a73bda0aea5f2f71a9c763", ("evidence-2m.pt", "small/*.pt")),
}
READER_REVISION = "e95915cea406763a20a5cb94d85138e284d1bbbf"     # gregology/sheet-music-scanner, tag v1.0


def installed(requirements: str | Path) -> str:
    """The installed version of every package a requirements file names: a line for the start-up log."""
    from importlib import metadata

    def version(name: str) -> str:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "missing"

    lines = [l.strip() for l in Path(requirements).read_text().splitlines()]
    names = [re.split(r"[\s<>=!~;@\[]", l, maxsplit=1)[0] for l in lines if l and not l.startswith(("#", "-"))]
    return ", ".join(f"{n}=={version(n)}" for n in names)


def ensure_copista(dest: str | Path) -> str:
    """copista's code at ``COPISTERIA_COMMIT`` in ``dest`` and its weights in ``dest/models``, fetched when missing or at another version
    (an existing checkout is moved to the pinned commit, never deleted; git refuses rather than overwrite local changes).  -> a line for the log."""
    dest = Path(dest)

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(dest), *args], check=True, capture_output=True, text=True).stdout.strip()

    head = ""
    if (dest / ".git").exists():
        try:
            head = git("rev-parse", "HEAD")
        except subprocess.CalledProcessError:
            head = ""
    if head != COPISTERIA_COMMIT:
        dest.mkdir(parents=True, exist_ok=True)
        if not (dest / ".git").exists():
            git("init", "-q")
        git("fetch", "-q", "--depth", "1", COPISTERIA_REPO, COPISTERIA_COMMIT)
        git("checkout", "-q", "--detach", COPISTERIA_COMMIT)
    stamp = dest / "models" / ".pins.json"
    want = json.dumps({repo: rev for repo, (rev, _) in COPISTA_WEIGHTS.items()}, sort_keys=True)
    if not stamp.exists() or stamp.read_text() != want:
        from huggingface_hub import snapshot_download

        for repo, (rev, files) in COPISTA_WEIGHTS.items():
            snapshot_download(repo, revision=rev, allow_patterns=list(files), local_dir=dest / "models")
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(want)
    return f"copista {COPISTERIA_COMMIT[:7]}, weights " + ", ".join(f"{repo.split('/')[1]}@{rev[:7]}" for repo, (rev, _) in COPISTA_WEIGHTS.items())
