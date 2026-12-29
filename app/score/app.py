"""Gradio app: upload a photo or PDF of a choir or piano-vocal score, get editable MusicXML and rehearsal tracks.

Run locally:   python app.py            (environment variables: RUN.md)
Hugging Face Space: space_gpu/app.py runs this app on ZeroGPU.

Privacy design (the text shown in the UI is generated from what this file really does):
  * every temporary file lives under one private directory created at start-up (``PRIVATE_TMP``); ``tempfile`` and
    Gradio's upload/result cache are pointed at it, and it is removed when the process ends;
  * results are kept in a per-session folder only so they can be played and downloaded.  Gradio's own state timer is not
    enough to promise a bound (a closed page keeps its state for an hour), so ``sweep_results`` removes every result folder
    older than SESSION_TTL seconds, checked every SWEEP_EVERY seconds; ``gr.State`` still removes it earlier when it can;
  * Gradio's own cache (the uploaded file and the copies of results it serves) lives in the same private directory and
    is swept every CACHE_SWEEP seconds for files older than CACHE_AGE seconds. The upload stays until then so that you
    can scan the same page again with other options.
"""
from __future__ import annotations

import atexit
import itertools
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

SESSION_TTL = 1800  # seconds a session's result folder is kept
CACHE_SWEEP = int(os.environ.get("SCORESCAN_CACHE_SWEEP", "300"))  # Gradio cache: sweep interval (seconds)
CACHE_AGE = int(os.environ.get("SCORESCAN_CACHE_AGE", "1800"))  # and maximum age of a cached file
SWEEP_EVERY = int(os.environ.get("SCORESCAN_RESULT_SWEEP", "60"))  # result folders: how often they are checked (seconds)
MAX_CONCURRENT_SCANS = int(os.environ.get("SCORESCAN_CONCURRENCY", "1"))
QUEUE_MAX_SIZE = int(os.environ.get("SCORESCAN_QUEUE_SIZE", "8"))


def _init_private_tmp() -> Path:
    root = Path(tempfile.mkdtemp(prefix="scorescan_private_"))
    os.environ["GRADIO_TEMP_DIR"] = str(root / "gradio")  # must be set before gradio is imported
    tempfile.tempdir = str(root)
    atexit.register(shutil.rmtree, root, True)
    try:  # a plain SIGTERM (container stop) must also clean up: turn it into a normal exit so atexit runs
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    except ValueError:  # not the main thread (imported by a test runner thread)
        pass
    return root


PRIVATE_TMP = _init_private_tmp()

import gradio as gr  # noqa: E402

from scorescan import barmap, lyrics, omr, timing  # noqa: E402
from scorescan import musicxml as mx  # noqa: E402
from scorescan.pipeline import GPU_FALLBACK_NOTE, scan_stream, source_of  # noqa: E402

LANGS = {"German + English + French": "deu+eng+fra", "German": "deu", "English": "eng", "French": "fra",
         "Finnish + English": "fin+eng"}
LAYOUTS = {"Detect automatically": "auto", "Choir on two staves (SATB closed score)": "closed",
           "Choir on four staves (open score)": "open", "Voice with piano (leave the parts as read)": "piano-vocal",
           "Do not split voices": "none"}
SAMPLE_DIR = Path(__file__).parent / "tests" / "data" / "satb"


def sample_pages(n: int = 2) -> list[tuple[Path, str]]:
    """The sample pages offered on the start screen, with the piece's title (the manifest's, cut at the first comma or bracket)."""
    titles = {}
    manifest = SAMPLE_DIR / "manifest.jsonl"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            it = json.loads(line)
            titles[it["image"]] = it.get("title", "").split(" (")[0].split(",")[0].strip()
    return [(p, titles.get(p.name) or p.stem.split("-", 2)[-1].replace("-", " ").capitalize()) for p in sorted(SAMPLE_DIR.glob("*.jpg"))[:n]]


SAMPLES = sample_pages()


def where_running() -> str:
    """'space' on Hugging Face Spaces, 'server' when reachable from other machines, else 'local'."""
    if os.environ.get("SPACE_ID") or os.environ.get("SPACE_HOST"):
        return "space"
    host = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    if os.environ.get("SCORESCAN_HOSTED") == "1" or host not in ("127.0.0.1", "localhost", "::1"):
        return "server"
    return "local"


def keep_minutes() -> int:
    """The longest a file stays on the server: a result folder lives SESSION_TTL plus one sweep interval, the uploaded
    picture and Gradio's copies of it CACHE_AGE plus one cache sweep (``delete_cache=(CACHE_SWEEP, CACHE_AGE)``)."""
    return -(-max(SESSION_TTL + SWEEP_EVERY, CACHE_AGE + CACHE_SWEEP) // 60)


def privacy_text(where: str | None = None) -> str:
    where = where or where_running()
    gone = f"is not passed on, and the server deletes it within {keep_minutes()} minutes."
    if where == "space":
        return "Your file goes to this server, " + gone
    if where == "server":
        return "Your file goes to the server this page comes from, " + gone
    return f"Read on this computer; nothing is sent elsewhere. Temporary files are deleted within {keep_minutes()} minutes."


def sweep_results(now: float | None = None, age: float | None = None) -> list[str]:
    """Delete result folders (``scan_*`` in the private directory) older than ``age`` seconds. Returns what was removed."""
    now = time.time() if now is None else now
    age = SESSION_TTL if age is None else age
    gone = []
    for d in PRIVATE_TMP.glob("scan_*"):
        try:
            if d.is_dir() and now - d.stat().st_mtime > age:
                _rm(d)
                gone.append(d.name)
        except OSError:
            continue
    return gone


_sweeper = None


def start_sweeper() -> None:
    global _sweeper
    if _sweeper is not None:
        return

    def loop():
        while True:
            time.sleep(SWEEP_EVERY)
            try:
                sweep_results()
            except Exception as e:  # noqa: BLE001 - a failed sweep is reported and tried again
                print("result sweep failed:", e, file=sys.stderr)

    _sweeper = threading.Thread(target=loop, daemon=True, name="result-sweep")
    _sweeper.start()


def available_backends() -> dict[str, str]:
    out = {}
    for name in omr.BACKENDS:
        ok, why = omr.get_backend(name).available()
        out[name] = "ok" if ok else why
    return out


STATIC_DIR = Path(__file__).parent / "static" / "score_player"
CROSS_JOBS: dict[str, tuple] = {}  # result folder -> (ScanResult whose cross-check engine may still be running, scan id)


def static_url(name: str) -> str:
    """URL under which Gradio serves a file of ``static/score_player`` (registered with ``gr.set_static_paths``)."""
    return f"/gradio_api/file={(STATIC_DIR / name).resolve()}"


def _rm(path) -> None:
    if path:
        CROSS_JOBS.pop(str(path), None)
        shutil.rmtree(path, ignore_errors=True)


_msg_seq = itertools.count(1)
_scan_seq = itertools.count(1)


def _msg(kind: str, xml: bytes | None = None, note: str = "", scan_id: int = 0, **extra) -> str:
    """One message for the in-browser player (see ScorePlayer.handleMessage); a sequence number makes every message a change."""
    d = {"seq": next(_msg_seq), "kind": kind, "note": note, "scan": scan_id, **extra}
    if xml is not None:
        d["xml"] = xml.decode("utf-8")
    return json.dumps(d)


TIMINGS = os.environ.get("SCORESCAN_TIMINGS") == "1"   # the final player message carries ``timings`` (seconds per stage, GPU wait vs work)

STATUS_WORDS = {"reading the first system": "Reading the first line of music", "reading the page": "Reading the page",
                "checking the lyric lines that were doubtful": "The page is ready. Checking the words"}
SENTENCES = {GPU_FALLBACK_NOTE}   # status lines that are already whole sentences


def _normalize_uploads(file) -> list[Path]:
    if not file:
        return []
    items = file if isinstance(file, (list, tuple)) else [file]
    out = []
    for x in items:
        s = x if isinstance(x, str) else getattr(x, "name", "")
        if s:
            out.append(Path(s))
    return out


def run_scan(file, backend, cross, use_lyrics, lang_label, layout_label, prev_dir, progress=gr.Progress()):
    """Generator: the score appears in the player as soon as the first system is read, then page by page.  Audio is
    made in the browser; the server only recognises."""
    uploads = _normalize_uploads(file)
    if not uploads:
        raise gr.Error("Choose a photo or a PDF of your score first.")
    for u in uploads:
        if not u.is_file():
            raise gr.Error("Your file has already been deleted from the server (files are kept for a short time only). Choose it again.")
    upload: Path | list[Path] = uploads[0] if len(uploads) == 1 else uploads
    ok, why = omr.get_backend(backend).available()
    if not ok:
        raise gr.Error(f"Backend {backend} is not available here: {why}")
    cross_name = None if cross in (None, "none") else cross
    if cross_name:
        ok2, why2 = omr.get_backend(cross_name).available()
        if not ok2:
            raise gr.Error(f"Cross-check engine {cross_name} is not available here: {why2}")
    _rm(prev_dir)  # one result folder per session
    scan_id = next(_scan_seq)
    out = Path(tempfile.mkdtemp(prefix="scan_"))
    yield _msg("status", note="Reading page...", scan_id=scan_id), str(out), gr.Timer(active=False)
    partial_shown = False
    sent: set = set()   # page strips the browser already has

    def sources_of(src, everything=False):   # the final message carries every strip again: a page message the browser skipped costs nothing
        return barmap.as_message(src["maps"], src["parts"], set() if everything else sent) if src and src.get("maps") else None
    rec = timing.Recorder()   # explicit: Gradio may resume this generator on another thread between yields
    try:
        stream = scan_stream(upload, out, backend=backend, cross_check=cross_name, read_lyrics=use_lyrics, source=source_of(upload),
                             langs=LANGS[lang_label], layout_hint=LAYOUTS[layout_label], partial=True)
        for ev in timing.iterate(stream, rec):
            if ev.kind == "status":
                words = ev.message if ev.message in SENTENCES else STATUS_WORDS.get(ev.message, ev.message.capitalize()) + "..."
                if partial_shown and ev.message == "reading the page":
                    words = "First line ready. Reading the rest..."
                yield _msg("status", note=words, scan_id=scan_id), str(out), gr.update()
            elif ev.kind == "partial":
                partial_shown = True
                yield _msg("partial", ev.xml, "First line ready. Reading the rest...", scan_id=scan_id), str(out), gr.update()
            elif ev.kind == "page":
                more = ev.info["pages_done"] < ev.info["pages"]
                note = (f"Page {ev.info['pages_done']} of {ev.info['pages']} ready. Reading next..." if more
                        else "Page ready. Checking lyrics...")
                yield _msg("page", ev.xml, note, scan_id=scan_id, doubts=ev.info.get("doubts"), sources=sources_of(ev.info.get("sources"))), str(out), gr.update()
            elif ev.kind == "final":
                res = ev.result
                CROSS_JOBS[str(out)] = (res, scan_id)
                note = {
                    "good": "Ready.", "caution": "Ready. Check tinted bars.",
                    "low": "Low confidence. Check against your copy."}.get(res.confidence.level, "Ready.")
                if rec.seconds.get("cpu_fallback_work"):
                    note += " GPU busy; ran on CPU."
                checks = res.confidence.as_dict()
                if res.cross is not None:
                    checks["pending"] = "A second reading of the page is being compared; this note updates when it is done."
                extra = {"timings": timing.public(rec)} if TIMINGS else {}
                yield (_msg("final", res.musicxml, note, scan_id=scan_id, doubts=res.doubts, sources=sources_of(res.sources, True), checks=checks, **extra),
                       str(out), gr.Timer(active=res.cross is not None))
    except (omr.OMRError, mx.MusicXMLError, lyrics.LyricError, ValueError) as e:
        _rm(out)
        raise gr.Error(str(e))


def poll_cross(prev_dir):
    """Timer tick: the second engine's result, once it is in, replaces the confidence note in the player."""
    res, scan_id = CROSS_JOBS.get(str(prev_dir), (None, 0))
    if res is None or res.cross is None:
        return gr.update(), gr.Timer(active=False)
    if not res.cross.done():
        return gr.update(), gr.Timer(active=True)
    try:
        cross = res.cross.result()
    except Exception as e:  # shown, not hidden
        checks = {**res.confidence.as_dict(), "pending": f"The second reading of the page failed: {e}"}
        return _msg("checks", scan_id=scan_id, checks=checks), gr.Timer(active=False)
    res.confidence = res.confidence_with(cross)
    res.cross = None
    (Path(prev_dir) / "report.json").write_text(json.dumps({**res.report, "confidence": {"level": res.confidence.level, "messages": res.confidence.messages}},
                                                           indent=2, ensure_ascii=False))
    return _msg("checks", scan_id=scan_id, checks=res.confidence.as_dict()), gr.Timer(active=False)


def camera_to_file(path, current=None):
    existing = [x if isinstance(x, str) else x.name for x in (current if isinstance(current, (list, tuple)) else ([current] if current else [])) if x is not None]
    if not path:
        return existing or None
    added = path if isinstance(path, str) else path.name
    return existing + [added]


# ---------------------------------------------------------------- the page
# Gradio carries the upload, the queue and the scan (its front end also passes the visitor's identity to ZeroGPU); what the visitor
# sees is drawn here: a start screen (#landing) and the player (#player-host), switched by the classes ss-score / ss-has-score on
# #ss-shell (not <body>: Gradio prefixes custom CSS with its container, so body-qualified rules lose).
FONT = ["EBG", "serif"]
THEME = gr.themes.Base(primary_hue=gr.themes.colors.rose, neutral_hue=gr.themes.colors.stone, font=FONT, font_mono=FONT).set(
    body_background_fill="#C99E68", body_text_color="#1e1b18", body_text_color_subdued="#4a4a4e",
    color_accent="#2f4c93", color_accent_soft="#f49ab1", link_text_color="#2f4c93",
    block_background_fill="transparent", block_border_width="0px", block_radius="0px", block_shadow="none",
    block_label_background_fill="transparent", block_label_text_color="#1e1b18", block_label_border_width="0px",
    input_radius="1px", input_background_fill="#f4eede", input_border_color="#9c9382", input_border_width="1px",
    accordion_text_color="#1e1b18", border_color_primary="#9c9382", button_large_radius="1px")

ICONS = {
    "mark": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M3 7h18M3 11h18M3 15h18"/><path d="M15 5v12.5" stroke-width="2.2"/><ellipse cx="12.4" cy="17.6" rx="3" ry="2.2" transform="rotate(-20 12.4 17.6)" fill="currentColor" stroke="none"/></svg>',
    "camera": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/></svg>',
    "file": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H6v18h12V7z"/><path d="M14 3v4h4M9 13h6M9 17h6"/></svg>',
    "lock": '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>',
}

HEADER_HTML = f"""<header class="ss-head"><button type="button" class="ss-brand" aria-label="Score Scanner, start screen">{ICONS['mark']}<span>Score Scanner</span></button>
<span class="ss-head-actions"><button type="button" class="ss-hbtn ss-back">Resume</button><button type="button" class="ss-hbtn ss-share">Share</button><button type="button" class="ss-hbtn ss-new"><span>New scan</span><span>Cancel</span></button></span></header>"""

HEADER_JS = """
const shell = () => document.getElementById('ss-shell');
const toTop = () => (document.documentElement.classList.contains('ss-framed') ? document.body : window).scrollTo(0, 0);
let stopped;
const home = () => {
  const player = window.__sp;
  if (player?._scan && player._scan !== stopped) { stopped = player._scan; trigger('stop'); }
  player?.leave(); shell()?.classList.remove('ss-score'); toTop();
};
element.querySelector('.ss-new').addEventListener('click', home);
element.querySelector('.ss-brand').addEventListener('click', () => { if (shell()?.classList.contains('ss-score')) home(); else toTop(); });
element.querySelector('.ss-share').addEventListener('click', () => window.__sp?.share());
element.querySelector('.ss-back').addEventListener('click', () => { window.__sp?.resume(); toTop(); });
"""

HERO_HTML = """<div class="ss-hero"><h1>Practice your part</h1></div>"""

POCKET_HTML = f"""<div class="ss-drop" role="group" aria-label="Your score">
  <div class="ss-drop-actions">
    <button type="button" class="ss-btn ss-btn-primary ss-cam">{ICONS['camera']}<span class="ss-when-empty">Take photo</span><span class="ss-when-files">+ Page</span></button>
    <button type="button" class="ss-btn ss-pick" title="Add photos or a PDF">{ICONS['file']}<span class="ss-when-empty">Choose files</span><span class="ss-when-files">+ Files</span></button>
  </div>
</div>"""

POCKET_JS = """
const zone = element.querySelector('.ss-drop');
const ok = /\\.(pdf|png|jpe?g|webp|tiff?)$/i;
const fileInput = () => document.querySelector('#score-file input[type=file]');
const camInput = () => document.querySelector('input[type=file][data-testid$="-upload-button"]');
element.querySelector('.ss-pick').addEventListener('click', (e) => { e.stopPropagation(); fileInput()?.click(); });
element.querySelector('.ss-cam').addEventListener('click', (e) => { e.stopPropagation(); camInput()?.click(); });
zone.addEventListener('click', () => { if (matchMedia('(hover: hover)').matches) fileInput()?.click(); });
for (const ev of ['dragenter', 'dragover']) zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add('ss-over'); });
for (const ev of ['dragleave', 'drop']) zone.addEventListener(ev, () => zone.classList.remove('ss-over'));
zone.addEventListener('drop', (e) => {
  e.preventDefault();
  const inp = fileInput(), files = [...(e.dataTransfer?.files || [])].filter((f) => ok.test(f.name));
  if (!inp || !files.length) return;
  const dt = new DataTransfer(); files.forEach((f) => dt.items.add(f));
  inp.files = dt.files; inp.dispatchEvent(new Event('change', { bubbles: true }));
});
"""

FOOT_HTML = f"""<div class="ss-foot">
<button type="button" class="ss-link ss-open">Open MusicXML</button>
<details class="ss-privacy"><summary>{ICONS['lock']}{{location}}</summary><p id="privacy">{{privacy}}</p></details>
</div>"""

FOOT_JS = """element.querySelector('.ss-open').addEventListener('click', () => window.__sp?.pickFile());"""

CSS = """
footer, .built-with, .show-api, .settings, #footer { display:none !important }
.gradio-container, .gradio-container > main, .gradio-container main.contain, .gradio-container .main {
  max-width:none !important; padding:0 !important; margin:0 !important; overflow:visible !important
}
.gradio-container .wrap.main-wrap, .gradio-container > .main > .wrap, #ss-shell .html-container { padding:0 !important }
#ss-shell {
  --ink:#1e1b18; --dim:rgba(30,27,24,.72); --rose:#f49ab1;
  position:relative; gap:0 !important; min-height:100dvh; color:var(--ink);
  background:#b88d58 url("$static/wood.jpg") center top / 1400px auto;
  font:400 18px/1.3 EBG,serif; font-variant-numeric:lining-nums; -webkit-font-smoothing:antialiased
}
#ss-shell .ss-head *, #ss-shell .ss-hero *, #ss-shell .ss-drop *, #ss-shell .ss-foot *, #ss-shell .ss-reading * { color:inherit }
#ss-shell .ss-head button, #ss-shell .ss-open, #ss-shell .ss-btn, #ss-samples button, #ss-options > button, #go-btn {
  border:0; padding:0; margin:0; font:600 17px/1.1 EBG,serif; font-variant-caps:all-small-caps;
  letter-spacing:.09em; color:var(--ink); min-height:44px; cursor:pointer; border-radius:1px
}
#ss-shell :is(.ss-head,.ss-hero,.ss-foot,#landing) button:focus-visible { outline:2px solid #2f4c93; outline-offset:2px }
#ss-shell .ss-hbtn, #ss-shell .ss-btn, #ss-shell .ss-open, #go-btn {
  position:relative; align-items:center; justify-content:center; gap:8px; padding:0 15px 0 25px;
  background:rgba(252,252,250,.72); box-shadow:0 1px 0 #fff9 inset, 0 1px 2px #321e0a47;
  transition:transform .12s, background .12s; white-space:nowrap
}
#ss-shell .ss-btn, #ss-shell .ss-open { display:inline-flex }
#ss-shell :is(.ss-hbtn,.ss-btn,.ss-open,#go-btn):hover { background:#fffff5 }
#ss-shell :is(.ss-btn,.ss-open,#go-btn):active { transform:translateX(-3px) }
#ss-shell .ss-hbtn::before, #ss-shell .ss-btn::before, #ss-shell .ss-open::before, #go-btn::before {
  content:""; position:absolute; inset:0 auto 0 0; width:11px; background:var(--rose)
}
#ss-header { padding:0 !important; width:auto !important; position:absolute; inset:32px 0 auto; z-index:3; pointer-events:none }
.ss-head { display:flex; align-items:center; justify-content:space-between; max-width:714px; margin:auto; padding:0 16px }
#ss-shell .ss-head button { pointer-events:auto }
#ss-shell .ss-brand { display:flex; align-items:center; gap:9px; background:none; letter-spacing:.24em; font-size:16px }
.ss-head-actions { display:flex; gap:10px; align-items:center }
#ss-shell .ss-head .ss-hbtn { display:none; padding:9px 14px 0; min-height:36px }
#ss-shell .ss-head .ss-hbtn::before { inset:0 0 auto; width:auto; height:9px }
.ss-hbtn:active { transform:translateY(-3px) }
#ss-shell.ss-score .ss-head :is(.ss-new,.ss-share), #ss-shell.ss-has-score:not(.ss-score) .ss-head .ss-back { display:inline-flex }
#ss-shell.ss-score #ss-header { top:12px; right:422px }
#ss-shell.ss-score .ss-head { justify-content:flex-end; max-width:none; padding:0 }
#ss-shell.ss-score .ss-brand:not(:focus) { position:absolute; clip-path:inset(50%); width:1px; overflow:hidden }
#ss-shell.ss-score .ss-brand:focus { position:absolute; top:0; left:16px; background:#f4eede }
#landing, .ss-reading {
  width:min(774px, calc(100% - 52px)); margin:24px auto !important; padding:78px 46px 26px !important;
  background:#f4eede url("$static/paper.jpg"); box-shadow:0 1px 0 #fff8 inset, 0 2px 3px #3c230a40, 0 18px 40px #3c230a59
}
#landing { min-width:0 !important; flex-grow:0 !important; gap:12px !important }
#ss-shell.ss-score #landing { display:none !important }
#landing .ss-hero h1 { text-wrap:balance; margin:0 0 8px; font:500 clamp(37px,4.2vw,52px)/1.07 EBG,serif; letter-spacing:-.025em }
.ss-drop, #ss-pocket:has(.icon-mode) {
  position:relative; display:flex; flex-direction:column; align-items:center; gap:6px; padding:34px 18px 36px 40px;
  background:linear-gradient(116deg,#ffffff70 0%,#faffff24 18%,#ffffffa0 19%,#ffffff30 23%,#fbffff75 58%,#e9e8e330 70%,#ffffff87 96%);
  border:1px solid #ffffffad; border-bottom:3px double #fff9;
  box-shadow:inset 0 1px #fff, inset 0 -2px 6px #7671671f, 0 2px 4px #3a290e36;
  text-align:center; cursor:pointer
}
.ss-drop::before, #ss-pocket:has(.icon-mode)::before {
  content:""; position:absolute; inset:1px auto 1px 0; width:24px; border-right:3px double #fff9;
  background:radial-gradient(circle at 50% 50%,#8b827752 4px,#ffffffe3 5px,transparent 6px) left top / 24px 42px round,#ffffff35
}
.ss-drop:hover, .ss-drop.ss-over { box-shadow:inset 0 2px var(--rose), 0 3px 7px #3a290e45 }
.ss-drop-actions { display:flex; flex-wrap:wrap; justify-content:center; gap:12px }
.ss-btn svg { width:18px; height:18px; stroke-width:1.5 }
.ss-cam { display:none !important }
@media (hover:none) and (pointer:coarse) {
  .ss-cam { display:inline-flex !important } .ss-drop { cursor:default }
}
#camera-btn { display:none !important }
#ss-pocket { position:relative; gap:12px !important }
#ss-pocket:not(:has(.icon-mode)) #ss-sleeve { z-index:1; pointer-events:none }
#ss-sleeve .ss-drop-actions { pointer-events:auto }
#score-file:not(:has(.icon-mode)) { position:absolute; inset:0; height:100%; padding:0; border:0; background:none }
#score-file:not(:has(.icon-mode)) .upload-container { width:100%; min-height:0; background:none; border:0; padding:0 }
#score-file label, #score-file [data-testid=upload-text] { display:none }
#ss-pocket:has(.upload-container:focus-visible) .ss-drop { outline:2px solid #2f4c93; outline-offset:2px }
#ss-pocket:has(.upload-container:hover) .ss-drop { box-shadow:inset 0 2px var(--rose), 0 3px 7px #3a290e45 }
#ss-pocket:has(.icon-mode) { cursor:default; padding:16px 10px 12px 34px; align-items:stretch }
#ss-pocket:has(.icon-mode) #ss-sleeve { order:1 }
#landing #ss-pocket:has(.icon-mode) .ss-drop { background:none; border:none; box-shadow:none; padding:0; cursor:default }
#ss-pocket:has(.icon-mode) .ss-drop::before { display:none }
#landing:has(#score-file .icon-mode) .ss-drop-actions { margin:0; gap:8px }
.ss-when-files, #landing:has(#score-file .icon-mode) .ss-when-empty { display:none }
#landing:has(#score-file .icon-mode) .ss-when-files { display:inline }
#score-file { background:transparent; border:0 }
#score-file .icon-button:has(.icon-mode), #score-file td.filename, #landing:not(:has(#score-file .icon-mode)) #go-btn { display:none !important }
#score-file .icon-button, #score-file .label-clear-button { min-width:44px; min-height:44px }
#score-file:has(.icon-mode) { padding:0; box-shadow:none }
#score-file .file-preview-holder { padding:0 44px 0 0; overflow:visible }
#score-file table.file-preview { background:none; border:0; box-shadow:none; width:100% }
#score-file table.file-preview tbody { display:flex; flex-wrap:wrap; gap:10px; justify-content:center }
#score-file tr.file { position:relative; display:block; width:93px; flex:none; background:none; border:0; margin:7px }
#score-file tr.file td { display:block; width:auto; height:auto; border:0; padding:0; background:none }
#score-file .download-link { display:grid; grid-template-rows:100%; grid-template-columns:100%; font-size:0; line-height:0; place-items:center; width:93px; height:120px; padding:4px; background:#fffef8; box-shadow:0 2px 4px #3a290e40; color:var(--ink) }
#score-file .download-link svg { display:none }
#score-file .download-link img { grid-area:1/1; width:100%; height:100%; object-fit:contain; min-width:0; min-height:0 }
#score-file .download-link:not(:has(img))::after { content:attr(data-format); grid-area:1/1; font:550 17px EBG,serif }
#score-file .label-clear-button { position:absolute; left:auto; right:-12px; top:-12px; width:44px; height:44px; padding:0; color:var(--ink); font-size:19px; background:radial-gradient(circle,#fffef8 42%,transparent 45%) }
#score-file:has(tr.file + tr.file) .icon-button[aria-label=Clear] svg { display:none }
#score-file:has(tr.file + tr.file) .icon-button[aria-label=Clear]::after { content:"Clear all"; font:italic 14px/1 EBG,serif; color:var(--ink) }
#score-file:not(:has(tr.file + tr.file)) .file-preview-holder { padding-right:0 }
#score-file:has(tr.file + tr.file) .icon-button[aria-label=Clear] { top:0; right:0 }
#score-file .icon-button-wrapper { background:none; border:none; right:0 }
#ss-shell #go-btn { align-self:center; width:auto; font-size:20px; padding:0 24px 0 34px }
#ss-samples { display:grid !important; grid-template-columns:repeat(2,minmax(0,1fr)); min-width:0 !important; gap:10px !important }
#ss-samples::before { grid-column:1 / -1 }
#ss-samples::before, #ss-shell .ss-foot::before {
  content:""; display:block; width:100%; margin-top:6px; height:9px;
  background:repeating-linear-gradient(180deg,#1e1b1847 0 1px,transparent 1px 2px)
}
#ss-samples button.ss-sample {
  display:flex; align-items:center; justify-content:flex-start; gap:16px; padding:5px; text-align:left;
  font:500 20px/1.2 EBG,serif; letter-spacing:0; background:none; box-shadow:none; white-space:normal; min-width:0
}
#ss-samples button.ss-sample::before {
  content:""; width:100px; height:130px; flex:none; background:var(--preview) center / cover;
  border:4px solid #fffef9; box-shadow:0 2px 3px #3c230a4d; transform:rotate(-2deg); transition:transform .15s
}
#ss-samples button.ss-sample:last-child::before { transform:rotate(2deg) }
#ss-samples button.ss-sample:hover::before { transform:rotate(0deg) translateY(-3px) }
#ss-options { border:0 !important; background:transparent !important; padding:0 !important }
#ss-options > button.label-wrap { display:flex; align-items:center; padding:0 4px; min-height:44px; font-size:16px; color:var(--dim) }
#ss-options > button.label-wrap .icon { display:none }
#ss-options > button.label-wrap::after { content:""; width:8px; height:8px; margin-right:6px; border:solid currentColor; border-width:0 1.5px 1.5px 0; transform:rotate(45deg) }
#ss-options > button.label-wrap.open::after { transform:rotate(-135deg) }
#ss-options label, #ss-options .wrap-inner { min-height:44px }
#ss-options .form, #ss-options .block, #ss-options .gap { background:none !important; box-shadow:none }
#ss-options label span { color:var(--ink) }
#ss-options input[type=checkbox] { border-color:var(--ink); background-color:transparent; border-radius:0 }
#ss-options input[type=checkbox]:checked { background-color:var(--rose); background-image:none; box-shadow:inset 0 0 0 3px #f4eede }
#ss-shell .ss-foot { display:flex; align-items:flex-start; flex-wrap:wrap; justify-content:space-between; gap:6px }
#ss-shell .ss-foot::before { flex-basis:100%; margin:0 0 8px }
#ss-shell .ss-privacy { font:italic 16px/1.3 EBG,serif; color:var(--dim) }
#ss-shell .ss-privacy summary { cursor:pointer; display:flex; align-items:center; gap:7px; min-height:44px }
#ss-shell .ss-privacy summary::after { content:""; width:6px; height:6px; margin:0 4px 4px; border:solid currentColor; border-width:0 1.5px 1.5px 0; transform:rotate(45deg) }
#ss-shell .ss-privacy[open] summary::after { transform:rotate(-135deg); margin-top:6px }
#ss-shell .ss-privacy p { margin:0; font:inherit; max-width:43ch }
#ss-shell .ss-open { padding:0; max-width:100%; white-space:normal }
#ss-shell .ss-open::after { content:""; width:6px }
#ss-shell .ss-open::before { position:static; flex:none; height:44px; margin-right:4px }
#player-host { display:none; padding:0 !important; border:0 !important; background:transparent !important; overflow:visible !important }
#ss-shell.ss-score #player-host { display:block }
.ss-reading { display:none; padding-top:40px !important }
#player-host:has(.sp-busy.sp-reading) .ss-reading { display:block }
#ss-shell.ss-score:has(.sp-busy.sp-reading) #ss-header { right:max(16px, calc(50% - 369px)) }
#player-host .sp-busy.sp-reading { display:none !important }
.ss-reading .ss-drop:has(img[hidden]) { display:none }
.ss-new span + span, #ss-shell.ss-score:has(.sp-busy.sp-reading) .ss-head :is(.ss-share,.ss-new span:first-child) { display:none !important }
#ss-shell.ss-score:has(.sp-busy.sp-reading) .ss-new span + span { display:inline !important }
.ss-reading::after { content:""; display:block; width:100%; height:3px; margin-top:15px; background:linear-gradient(90deg,#2f4c93,#2f4c93) left / 33% 100% no-repeat,#2f4c931c; animation:ss-read 2.6s ease-in-out infinite alternate }
@keyframes ss-read { to { background-position:100% 0 } }
.ss-reading .ss-drop { cursor:default; min-height:min(45dvh,380px); justify-content:center; padding:18px 20px 18px 45px }
.ss-reading img { width:auto; max-width:100%; max-height:min(68dvh,700px); object-fit:contain; filter:drop-shadow(0 2px 4px #3925054a) }
#ss-shell .ss-reading p { text-align:center; margin:16px 0 0; font:italic 21px/1.3 EBG,serif }
@media(max-width:1099.98px) {
  #ss-shell.ss-score #ss-header { top:4px; right:16px }
  .ss-head-actions { gap:7px }
  #ss-shell .ss-head .ss-hbtn { min-height:46px; padding:9px 10px 0; font-size:15px }
}
@media(max-width:620px) {
  #ss-header { top:14px }
  .ss-head { padding:0 22px }
  #ss-shell .ss-brand { font-size:14px; gap:6px; letter-spacing:.18em }
  #landing, .ss-reading { width:calc(100% - 16px); margin:12px auto !important; padding:63px 16px 18px !important }
  #landing, .ss-reading { min-height:calc(100dvh - 24px); box-sizing:border-box }
  #landing { justify-content:space-evenly }
  #landing, #ss-pocket { gap:10px !important }
  #player-host:has(.sp-busy.sp-reading) .ss-reading { display:flex; flex-direction:column; justify-content:center }
  .ss-reading .ss-drop { flex:1 }
  #landing:not(:has(.icon-mode)) .ss-drop { min-height:clamp(112px,20dvh,210px) }
  #landing .ss-drop { flex-direction:column; justify-content:center; padding:32px 7px 32px 30px }
  .ss-drop-actions { gap:8px }
  #ss-shell .ss-btn { gap:4px; padding:0 8px 0 18px; font-size:15px; letter-spacing:.06em }
  #ss-samples button.ss-sample { flex-direction:column; gap:9px; justify-content:flex-start; text-align:center; font-size:17px }
  #ss-samples button.ss-sample::before { width:clamp(96px,14dvh,124px); height:clamp(123px,18dvh,160px) }
  #ss-shell .ss-privacy { font-size:15px }
  #score-file .download-link { width:82px; height:106px }
  #score-file tr.file { width:82px }
}
@media(prefers-reduced-motion:reduce) {
  #ss-shell #landing button, #ss-shell #landing button::before { transition:none }
  .ss-reading::after { animation:none; background-position:0 0 }
}
""".replace("$static", static_url("").rstrip("/"))
CSS += "".join(f'#ss-page-{i} {{ --preview:url("/gradio_api/file={path.resolve()}") }}' for i, (path, _) in enumerate(SAMPLES))

APP_JS = """
() => {
  const light = () => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); };
  light(); setTimeout(light, 300); setTimeout(light, 1500);
  const mark = () => {
    const inp = document.querySelector('input[type=file][data-testid$="-upload-button"]');
    if (inp) { inp.setAttribute('capture', 'environment'); inp.setAttribute('accept', 'image/*'); return true; }
    return false;
  };
  if (!mark()) { const t = setInterval(() => { if (mark()) clearInterval(t); }, 400); setTimeout(() => clearInterval(t), 20000); }
  // a Space page on huggingface.co grows its frame to the whole app (iframe-resizer), which leaves the fixed bottom bar at the end of
  // the score.  Framed so, Gradio's cover mode sizes the frame to the visible screen and the app scrolls inside <body>.
  const fit = () => {
    const P = window.parentIFrame, html = document.documentElement;
    if (!P || typeof P.autoResize !== 'function') return false;
    P.autoResize(false);   // the resizer's own content-height updates
    html.classList.add('ss-framed');
    const st = document.createElement('style');
    st.textContent = 'html.ss-framed { height: 100% !important; overflow: hidden !important; } ' +
      'html.ss-framed body { height: 100% !important; overflow-x: hidden !important; overflow-y: auto !important; overscroll-behavior: contain; }';
    document.head.appendChild(st);
    const cover = () => { if (!html.hasAttribute('data-gradio-cover')) html.setAttribute('data-gradio-cover', ''); };
    cover(); new MutationObserver(cover).observe(html, { attributeFilter: ['data-gradio-cover'] });
    return true;
  };
  if (window.self !== window.top && !fit()) { const t = setInterval(() => { if (fit()) clearInterval(t); }, 250); setTimeout(() => clearInterval(t), 20000); }
}
"""


MOUNT_JS = """
(async () => {
  const m = await import(%(player)r);
  const root = element.querySelector('#score-player-root');
  const host = element.closest('#player-host') || element;
  const pocket = element.querySelector('.ss-reading');
  host.append(pocket, root);
  const pages = document.getElementById('score-file');
  const names = %(samples)s;
  const photo = pocket.querySelector('img');
  const preview = () => {
    const links = pages.querySelectorAll('.file a[download]');
    const clear = pages.querySelector('button.icon-button[aria-label="Clear"]');
    if (clear) clear.title = links.length > 1 ? 'Clear all' : 'Remove page';
    for (const [i, a] of links.entries()) {
      a.dataset.format = a.download.split('.').pop().slice(0, 5).toUpperCase();
      a.setAttribute('aria-label', 'Download page ' + (i + 1) + ', ' + a.download);
      a.title = a.download;
      a.closest('tr')?.querySelector('.label-clear-button')?.setAttribute('aria-label', 'Remove page ' + (i + 1));
      if (a.dataset.preview === a.href) continue;
      a.dataset.preview = a.href;
      a.querySelector('img')?.remove();
      if (a.origin !== location.origin || !/\\.(png|jpe?g|webp|tiff?)$/i.test(a.download)) continue;
      const thumb = new Image();
      thumb.alt = '';
      thumb.onerror = () => thumb.remove();
      thumb.src = a.href;
      a.append(thumb);
    }
    const link = links[0];
    const file = link?.download || '';
    const name = Object.hasOwn(names, file) ? names[file] : file.replace(/\\.[^.]+$/, '');
    root.dataset.title = name;
    if (photo.src === link?.href) return;
    photo.hidden = true;
    photo.removeAttribute('src');
    if (/\\.(jpe?g|png|webp|tiff?)$/i.test(file) && link.origin === location.origin) {
      photo.alt = name;
      photo.src = link.href;
    }
  };
  photo.onload = () => { photo.hidden = false; };
  new MutationObserver(preview).observe(pages, { childList:true, subtree:true, attributes:true, attributeFilter:['href'] });
  preview();
  const state = (s) => { const sh = document.getElementById('ss-shell'); sh?.classList.toggle('ss-score', !!s.active); sh?.classList.toggle('ss-has-score', !!s.has); };
  window.__sp = m.mount(root, { open: true, onState: state });
  if (window.__spPending) { window.__sp.handleMessage(window.__spPending); window.__spPending = null; }
})();
"""

# every hidden message from the server goes to the player (queued until the player has mounted)
DELIVER_JS = """
(m) => { try { if (!m) return; if (window.__sp) window.__sp.handleMessage(m); else window.__spPending = m; } catch (e) { console.error(e); } }
"""
FAILED_JS = """() => { window.__sp?.scanFailed(); }"""


def head_html() -> str:
    return f'<meta name="theme-color" content="#b88d58"><link rel="stylesheet" href="{static_url("player.css")}">'


def launch_kwargs() -> dict:
    """What every launcher (this file, the Spaces, the test app) passes to ``launch``.  Server rendering stays off: Spaces turn it
    on, and its page carries only the unscoped copy of ``CSS``, which loses to Gradio's own button and text rules."""
    return dict(theme=THEME, css=CSS, js=APP_JS, head=head_html(), allowed_paths=[str(STATIC_DIR), str(SAMPLE_DIR)], ssr_mode=False)


def build() -> gr.Blocks:
    gr.set_static_paths([STATIC_DIR])
    with gr.Blocks(title="Score Scanner", delete_cache=(CACHE_SWEEP, CACHE_AGE), fill_width=True) as demo:
        state = gr.State("", time_to_live=SESSION_TTL, delete_callback=_rm)
        with gr.Column(elem_id="ss-shell"):
            header = gr.HTML(HEADER_HTML, js_on_load=HEADER_JS, elem_id="ss-header", padding=False)
            with gr.Column(elem_id="landing"):
                gr.HTML(HERO_HTML, padding=False)
                with gr.Column(elem_id="ss-pocket"):
                    gr.HTML(POCKET_HTML, js_on_load=POCKET_JS, elem_id="ss-sleeve", padding=False)
                    f = gr.File(label="Pages", elem_id="score-file", file_count="multiple",
                                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"])
                cam = gr.UploadButton("Take photo", file_types=["image"], elem_id="camera-btn", variant="secondary")
                go = gr.Button("Read", variant="primary", elem_id="go-btn")
                # recognition engine and second-reading choices are for operators, not singers: fixed, but part of the API
                here = [n for n in omr.BACKENDS if omr.get_backend(n).available()[0]] or [omr.DEFAULT_BACKEND]
                backend = gr.Dropdown(here, value=omr.DEFAULT_BACKEND, visible=False)
                cross = gr.Dropdown(["none"] + [n for n in here if n != omr.DEFAULT_BACKEND], value="none", visible=False)
                samples = []
                if SAMPLES:
                    with gr.Column(elem_id="ss-samples"):
                        samples = [(gr.Button(title, elem_classes=["ss-sample"], elem_id=f"ss-page-{i}", variant="secondary"), path)
                                   for i, (path, title) in enumerate(SAMPLES)]
                with gr.Accordion("Options", open=False, elem_id="ss-options"):
                    layout_dd = gr.Dropdown(list(LAYOUTS), value="Detect automatically", label="Layout")
                    use_lyrics = gr.Checkbox(True, label="Read lyrics")
                    lang = gr.Dropdown(list(LANGS), value="German + English + French", label="Lyric language")
                location = "Read locally" if where_running() == "local" else "Server upload"
                gr.HTML(FOOT_HTML.replace("{privacy}", privacy_text()).replace("{location}", location), js_on_load=FOOT_JS, padding=False)
            gr.HTML(html_template='<div class="ss-reading"><div class="ss-drop"><img hidden alt=""></div><p role="status">Reading…</p></div>'
                                  '<div id="score-player-root"></div>',
                    js_on_load=MOUNT_JS % {"player": static_url("player.js"), "samples": json.dumps({p.name: t for p, t in SAMPLES})},
                    elem_id="player-host", padding=False)
        msg = gr.Textbox(visible=False, elem_id="player-msg")
        timer = gr.Timer(2.0, active=False)
        outs = [msg, state, timer]
        scan_in = [f, backend, cross, use_lyrics, lang, layout_dd, state]
        scan = dict(concurrency_limit=MAX_CONCURRENT_SCANS, concurrency_id="scan", show_progress="hidden")
        runs = [go.click(run_scan, scan_in, outs, api_name="scan", **scan)]
        for btn, path in samples:   # one tap: the sample becomes the upload and is read at once
            runs.append(btn.click(lambda p=str(path): [p], None, f, queue=False, show_progress="hidden", api_name=False).then(
                run_scan, scan_in, outs, api_name=False, **scan))
        for r in runs:
            r.failure(None, None, None, js=FAILED_JS)
        header.stop(None, None, None, cancels=runs, queue=False)   # back to the start screen: the scan in progress stops (one scan per page)
        msg.change(None, msg, None, js=DELIVER_JS)
        timer.tick(poll_cross, state, [msg, timer], show_progress="hidden")
        cam.upload(camera_to_file, [cam, f], f)
    demo.queue(max_size=QUEUE_MAX_SIZE)
    start_sweeper()
    return demo


def warm_matplotlib() -> None:
    """Gradio switches matplotlib's backend around every event; the first switch builds the font cache on the event loop and stalls every
    request (about 10 s on macOS, 0.3 s on Debian). Build it before the server listens."""
    try:
        import matplotlib
        matplotlib.use("agg")
        import matplotlib.font_manager  # noqa: F401
    except ImportError:
        pass


def warm_engine() -> None:
    """Load the recognition models in the background so the first upload does not wait for them."""
    import threading

    def run():
        try:
            be = omr.get_backend(omr.DEFAULT_BACKEND)
            if hasattr(be, "warm") and be.available()[0]:
                be.warm()
        except Exception as e:  # noqa: BLE001 - reported; the first scan raises the real error
            print("engine warm-up failed:", e, file=sys.stderr)

    threading.Thread(target=run, daemon=True, name="engine-warm").start()


if __name__ == "__main__":
    from scorescan import selfcheck

    selfcheck.log(Path(__file__).parent)
    warm_matplotlib()
    warm_engine()
    build().launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                   server_port=int(os.environ.get("PORT", "7860")), **launch_kwargs())
