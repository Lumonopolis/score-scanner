"""Engine versions are pinned (scorescan/pins.py): a Space restart or a new machine reads with the code and weights the app was checked with."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scorescan import pins  # noqa: E402

SHA = re.compile(r"^[0-9a-f]{40}$")


def test_every_pin_is_a_full_commit():
    assert SHA.match(pins.COPISTERIA_COMMIT) and SHA.match(pins.READER_REVISION)
    assert all(SHA.match(rev) for rev, _ in pins.COPISTA_WEIGHTS.values())


def test_the_space_and_the_reader_use_the_pins():
    space = (ROOT / "space_gpu" / "app.py").read_text()
    assert "pins.ensure_copista(" in space and "git clone" not in space and "snapshot_download" not in space
    assert "READER_REVISION" in (ROOT / "scorescan" / "sms.py").read_text() and "READER_REVISION" in (ROOT / "scorescan" / "sms_worker.py").read_text()


def _git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def upstream(tmp_path):
    """A stand-in for copisteria with two commits; the pin is the older one (not the tip, as after an upstream change)."""
    up = tmp_path / "upstream"
    up.mkdir()
    _git(up, "init", "-q")
    _git(up, "config", "uploadpack.allowAnySHA1InWant", "true")
    for k in (1, 2):
        (up / "src").mkdir(exist_ok=True)
        (up / "src" / "v.txt").write_text(str(k))
        _git(up, "add", "-A")
        _git(up, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", f"c{k}")
    old, tip = _git(up, "rev-parse", "HEAD~1"), _git(up, "rev-parse", "HEAD")
    return up, old, tip


def test_ensure_copista_fetches_the_pinned_commit_and_weights_once(upstream, tmp_path, monkeypatch):
    up, old, tip = upstream
    calls = []
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, revision, allow_patterns, local_dir: calls.append((repo, revision)))
    monkeypatch.setattr(pins, "COPISTERIA_REPO", up.as_uri())
    monkeypatch.setattr(pins, "COPISTERIA_COMMIT", old)
    dest = tmp_path / "copisteria"

    line = pins.ensure_copista(dest)
    assert _git(dest, "rev-parse", "HEAD") == old and (dest / "src" / "v.txt").read_text() == "1"
    assert sorted(calls) == sorted((repo, rev) for repo, (rev, _) in pins.COPISTA_WEIGHTS.items())
    assert old[:7] in line

    calls.clear()
    pins.ensure_copista(dest)                          # a restart with everything in place: nothing fetched
    assert calls == []

    _git(dest, "fetch", "-q", up.as_uri(), tip)        # a container left at another version is moved back to the pin
    _git(dest, "checkout", "-q", "--detach", tip)
    pins.ensure_copista(dest)
    assert _git(dest, "rev-parse", "HEAD") == old and calls == []

    moved = dict(pins.COPISTA_WEIGHTS)
    repo = next(iter(moved))
    moved[repo] = ("0" * 40, moved[repo][1])
    monkeypatch.setattr(pins, "COPISTA_WEIGHTS", moved)
    pins.ensure_copista(dest)                          # a moved weight pin downloads again
    assert (repo, "0" * 40) in calls


def test_the_log_line_names_each_requirement_with_its_installed_version(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text("# comment\npytest>=8\nnot-a-package-here==1.0\nsheet-model @ git+https://example.org/x@abc\n-r other.txt\n")
    line = pins.installed(req)
    assert line.startswith(f"pytest=={pytest.__version__}, ") and "not-a-package-here==missing" in line and "sheet-model==" in line and "other" not in line
