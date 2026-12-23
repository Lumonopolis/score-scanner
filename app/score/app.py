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
    gone = f"; deleted within {keep_minutes()} minutes."
    if where == "space":
        return "Files go only to this server" + gone
    if where == "server":
        return "Files go only to the server this page comes from" + gone
    return "Files stay on this computer" + gone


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
                    "good": "", "caution": "",
                    "low": "Low confidence: check against your copy."}.get(res.confidence.level, "")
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
FONT = ["ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"]
THEME = gr.themes.Base(primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.slate, font=FONT,
                       font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "monospace"]).set(
    body_background_fill="#ffffff", body_text_color="#16191d", body_text_color_subdued="#6a717c", color_accent="#1f4fd8",
    color_accent_soft="#e7edfc", link_text_color="#1f4fd8", block_background_fill="#ffffff", block_border_width="1px",
    block_border_color="#e3e5e9", block_radius="14px", block_shadow="none", block_label_background_fill="transparent",
    block_label_text_color="#6a717c", block_label_border_width="0px", block_title_text_color="#16191d", input_radius="10px",
    input_background_fill="#ffffff", input_border_color="#cdd1d8", input_border_width="1px", button_large_radius="12px", button_large_text_size="16px", button_large_text_weight="600", button_large_padding="0 20px",
    button_primary_background_fill="#1f4fd8", button_primary_background_fill_hover="#1a43b8", button_primary_text_color="#ffffff",
    button_primary_border_color="#1f4fd8", button_secondary_background_fill="#ffffff", button_secondary_background_fill_hover="#f3f4f6",
    button_secondary_border_color="#cdd1d8", button_secondary_text_color="#16191d", button_primary_shadow="none", button_secondary_shadow="none",
    accordion_text_color="#464d57", border_color_primary="#e3e5e9")

ICONS = {
    "mark": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M3 7h18M3 11h18M3 15h18"/><path d="M15 5v12.5" stroke-width="2.2"/><ellipse cx="12.4" cy="17.6" rx="3" ry="2.2" transform="rotate(-20 12.4 17.6)" fill="currentColor" stroke="none"/></svg>',
    "camera": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/></svg>',
    "file": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H6v18h12V7z"/><path d="M14 3v4h4M9 13h6M9 17h6"/></svg>',
    "share": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3.5v11M8 7.5l4-4 4 4"/><path d="M6 11.5v8h12v-8"/></svg>',
    "plus": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M13.5 3.5H6.5v17h11V7.5z"/><path d="M13.5 3.5v4h4M12 11v6M9 14h6"/></svg>',
    "back": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 6 8.5 12l6 6"/></svg>',
    "lock": '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>',
}

HEADER_HTML = f"""<header class="ss-head"><button type="button" class="ss-brand" aria-label="Score Scanner, start screen">{ICONS['mark']}<span>Score Scanner</span></button>
<span class="ss-head-actions"><button type="button" class="ss-hbtn ss-back" aria-label="Back to the score" title="Back to the score">{ICONS['back']}<span>Score</span></button><button type="button" class="ss-hbtn ss-ibtn ss-share" aria-label="Share a practice link" title="Share a practice link">{ICONS['share']}</button><button type="button" class="ss-hbtn ss-ibtn ss-new" aria-label="New scan" title="New scan">{ICONS['plus']}</button></span></header>"""

HEADER_JS = """
const shell = () => document.getElementById('ss-shell');
const toTop = () => (document.documentElement.classList.contains('ss-framed') ? document.body : window).scrollTo(0, 0);
const home = () => { trigger('stop'); window.__sp?.leave(); shell()?.classList.remove('ss-score'); toTop(); };   // 'stop' cancels a running scan
element.querySelector('.ss-new').addEventListener('click', home);
element.querySelector('.ss-brand').addEventListener('click', () => { if (shell()?.classList.contains('ss-score')) home(); else toTop(); });
element.querySelector('.ss-share').addEventListener('click', () => window.__sp?.share());
element.querySelector('.ss-back').addEventListener('click', () => { window.__sp?.resume(); toTop(); });
"""

HERO_HTML = f"""<div class="ss-hero">
<h1>Practice your part from a photo of the score</h1>
<div class="ss-drop" role="group" aria-label="Your score: photos of each page, or a PDF (drop them here)">
  <div class="ss-drop-actions">
    <button type="button" class="ss-btn ss-btn-primary ss-cam">{ICONS['camera']}<span class="ss-when-empty">Take photo</span><span class="ss-when-files">Add photo</span></button>
    <button type="button" class="ss-btn ss-pick">{ICONS['file']}<span class="ss-when-empty">Choose files</span><span class="ss-when-files">Add files</span></button>
  </div>
</div></div>"""

HERO_JS = """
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

FOOT_HTML = f"""<div class="ss-foot"><p id="privacy" class="ss-privacy">{ICONS['lock']}<span>{{privacy}}</span></p>
<button type="button" class="ss-link ss-open">Open MusicXML</button></div>"""

FOOT_JS = """element.querySelector('.ss-open').addEventListener('click', () => window.__sp?.pickFile());"""

CSS = """
.gradio-container { overflow-x: clip !important; overflow-y: visible !important; }   /* hidden would stop the desktop practice column sticking */
/* Gradio adds a copy of every rule prefixed with its container (and keeps only the prefixed copy inside @media): selectors here
   start at elements inside the app, never at body.  .prose (around every gr.HTML) colours all text: the fragments below inherit instead. */
footer, .built-with, .show-api, .settings, #footer { display: none !important; }
.gradio-container { max-width: none !important; padding: 0 !important; }
#ss-shell .html-container { padding: 0 !important; }
.ss-head *, .ss-hero *, .ss-foot *, .ss-label * { color: inherit; }
.gradio-container > main, .gradio-container main.contain, .gradio-container .main { max-width: none !important; padding: 0 !important; margin: 0 !important; }
.gradio-container .wrap.main-wrap, .gradio-container > .main > .wrap { padding: 0 !important; }
#ss-shell { gap: 0 !important; }
.ss-vh, #camera-btn { position: absolute !important; width: 1px !important; height: 1px !important; min-width: 0 !important; overflow: hidden !important; clip-path: inset(50%) !important; white-space: nowrap; padding: 0 !important; border: 0 !important; }
/* header */
#ss-header { padding: 0 !important; }
.ss-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; max-width: 1240px; height: 56px; margin: 0 auto; padding: 0 16px; }
.ss-brand { display: inline-flex; align-items: center; gap: 8px; border: 0; background: none; padding: 0; color: #16191d; font: 700 17px/1 ui-sans-serif, system-ui, -apple-system, sans-serif; letter-spacing: -.01em; cursor: pointer; }
.ss-brand svg { color: #1f4fd8; }
.ss-hbtn { display: none; height: 40px; padding: 0 16px; border: 1px solid #cdd1d8; border-radius: 20px; background: #fff; color: #16191d; font: 600 14.5px/1 ui-sans-serif, system-ui, sans-serif; cursor: pointer; }
.ss-hbtn:hover { border-color: #464d57; background: #fff !important; color: #16191d; }
.ss-hbtn svg { width: 20px; height: 20px; flex: none; }
.ss-back { gap: 2px; padding: 0 14px 0 8px !important; }
.ss-ibtn { width: 40px; padding: 0 !important; justify-content: center; }
#ss-shell.ss-score .ss-new, #ss-shell.ss-score .ss-share, #ss-shell.ss-has-score:not(.ss-score) .ss-back { display: inline-flex; align-items: center; }
.ss-head-actions { display: flex; gap: 8px; }
#ss-shell:not(.ss-score) .ss-head { max-width: 600px; }
/* start screen */
#landing { max-width: 600px; margin: 0 auto !important; padding: 4px 16px 56px !important; gap: 14px !important; }
#ss-shell.ss-score #landing { display: none !important; }
.ss-hero h1 { text-wrap: balance; margin: 20px 0 18px; font: 700 clamp(26px, 6.4vw, 34px)/1.15 ui-sans-serif, system-ui, -apple-system, sans-serif; letter-spacing: -.02em; color: #16191d; }
.ss-drop { display: flex; flex-direction: column; align-items: center; gap: 6px; padding: 22px 16px; text-align: center; background: #fff; border: 1.5px dashed #c3c9d2; border-radius: 18px; cursor: pointer; transition: border-color .15s, background-color .15s; }
.ss-drop:hover, .ss-drop.ss-over { border-color: #1f4fd8; background: #f7f9ff; }
.ss-drop-actions { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; }
.ss-btn { display: inline-flex; align-items: center; gap: 8px; height: 48px; padding: 0 20px; border: 1px solid #cdd1d8; border-radius: 12px; background: #fff; color: #16191d; font: 600 16px/1 ui-sans-serif, system-ui, -apple-system, sans-serif; cursor: pointer; }
.ss-btn:hover { border-color: #464d57; background: #fff !important; color: #16191d; }
.ss-btn-primary { background: #1f4fd8; border-color: #1f4fd8; color: #fff; }
.ss-btn-primary:hover { background: #1a43b8 !important; border-color: #1a43b8; color: #fff; }
.ss-btn svg { width: 20px; height: 20px; }
.ss-cam { display: none !important; }
@media (hover: none) and (pointer: coarse) {
  .ss-cam { display: inline-flex !important; }
  #landing:not(:has(#score-file .icon-mode)) .ss-drop { border: 0; padding: 0; background: transparent; }
  .ss-drop-actions { width: 100%; flex-wrap: nowrap; }
  .ss-drop-actions .ss-btn { flex: 1 1 0; justify-content: center; padding: 0 12px; }
  .ss-drop { cursor: default; }
}
/* the pages chosen so far: Gradio's file list, shown once there is something in it */
#score-file:not(:has(.icon-mode)) { position: absolute !important; width: 1px !important; height: 1px !important; overflow: hidden !important; clip-path: inset(50%) !important; border: 0 !important; padding: 0 !important; }
#landing:has(#score-file .icon-mode) .ss-drop { flex-direction: row; flex-wrap: wrap; justify-content: space-between; padding: 12px 14px; border-style: solid; border-color: #e3e5e9; text-align: left; cursor: default; }
#landing:has(#score-file .icon-mode) .ss-drop-actions { margin: 0; gap: 8px; }
#landing:has(#score-file .icon-mode) .ss-btn { height: 44px; padding: 0 14px; font-size: 15px; }
#landing:has(#score-file .icon-mode) .ss-btn-primary { background: #fff !important; color: #16191d; border-color: #cdd1d8; }
.ss-when-files, #landing:has(#score-file .icon-mode) .ss-when-empty { display: none; }
#landing:has(#score-file .icon-mode) .ss-when-files { display: inline; }
#go-btn { min-height: 52px; font-size: 17px !important; }
#score-file td.download { display: none; }
#score-file tr.file td { height: 44px; }
#score-file .label-clear-button { min-width: 44px; min-height: 44px; font-size: 18px; }
#landing:not(:has(#score-file .icon-mode)) #go-btn { display: none !important; }
#landing:not(:has(#score-file .icon-mode)) .ss-hero { margin-bottom: 6px; }
/* samples */
#ss-samples { gap: 8px !important; }
.ss-label { margin: 10px 0 0; font-size: 14px; font-weight: 600; color: #6a717c; }
.ss-sample { border: 1px solid #cdd1d8 !important; background: #fff !important; justify-content: space-between !important; min-height: 52px !important; padding: 0 18px !important; text-align: left !important; font-weight: 600 !important; border-radius: 12px !important; }
.ss-sample:hover { border-color: #464d57 !important; }
.ss-sample::after { content: "→"; color: #6a717c; font-weight: 500; margin-left: 12px; }
/* options */
#ss-options { border: 0 !important; background: transparent !important; padding: 0 !important; }
#ss-options > button.label-wrap { padding: 10px 2px !important; font-size: 15px !important; font-weight: 600; color: #464d57 !important; }
#ss-options > button.label-wrap .icon { display: none; }
#ss-options > button.label-wrap::after { content: ""; width: 8px; height: 8px; margin-right: 6px; border: solid #6a717c; border-width: 0 2px 2px 0; transform: rotate(45deg); transition: transform .15s; }
#ss-options > button.label-wrap.open::after { transform: rotate(-135deg); }
/* foot */
.ss-foot { display: flex; flex-direction: column; gap: 10px; align-items: flex-start; margin-top: 6px; }
.ss-privacy { display: flex; gap: 8px; align-items: flex-start; margin: 0; font-size: 13.5px; line-height: 1.45; color: #6a717c; }
.ss-privacy svg { flex: none; margin-top: 2px; }
.ss-link { border: 0; background: none; padding: 6px 0; color: #1f4fd8; font: 600 14.5px/1.3 ui-sans-serif, system-ui, sans-serif; cursor: pointer; }
.ss-link:hover { text-decoration: underline; background: none !important; }
/* the player */
#player-host { display: none; padding: 0 !important; border: 0 !important; background: transparent !important; overflow: visible !important; }
#ss-shell.ss-score #player-host { display: block; }
#player-host .sp { max-width: 1240px; margin: 0 auto; }
@media (min-width: 720px) { #player-host .sp { padding: 0 16px; } }
@media (max-width: 719.98px) {
  .ss-head { height: 52px; padding: 0 12px; }
  .ss-head-actions { gap: 6px; }
  .ss-hbtn { padding: 0 13px; }
}
"""

# phone cameras: the browser opens the camera app instead of the file chooser; the page stays light (the score is black on white)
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
  (element.closest('#player-host') || element).append(root);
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
    return f'<meta name="theme-color" content="#ffffff"><link rel="stylesheet" href="{static_url("player.css")}">'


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
                gr.HTML(HERO_HTML, js_on_load=HERO_JS, padding=False)
                f = gr.File(label="Your pages", elem_id="score-file", file_count="multiple",
                            file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"])
                cam = gr.UploadButton("Take photo", file_types=["image"], elem_id="camera-btn", variant="secondary")
                go = gr.Button("Read score", variant="primary", elem_id="go-btn")
                # recognition engine and second-reading choices are for operators, not singers: fixed, but part of the API
                here = [n for n in omr.BACKENDS if omr.get_backend(n).available()[0]] or [omr.DEFAULT_BACKEND]
                backend = gr.Dropdown(here, value=omr.DEFAULT_BACKEND, visible=False)
                cross = gr.Dropdown(["none"] + [n for n in here if n != omr.DEFAULT_BACKEND], value="none", visible=False)
                samples = []
                if SAMPLES:
                    with gr.Column(elem_id="ss-samples"):
                        gr.HTML('<p class="ss-label">Try a sample</p>', padding=False)
                        samples = [(gr.Button(title, elem_classes=["ss-sample"], variant="secondary"), path) for path, title in SAMPLES]
                with gr.Accordion("Layout and lyrics", open=False, elem_id="ss-options"):
                    layout_dd = gr.Dropdown(list(LAYOUTS), value="Detect automatically", label="Layout")
                    use_lyrics = gr.Checkbox(True, label="Read lyrics")
                    lang = gr.Dropdown(list(LANGS), value="German + English + French", label="Lyric language")
                gr.HTML(FOOT_HTML.replace("{privacy}", privacy_text()), js_on_load=FOOT_JS, padding=False)
            gr.HTML(html_template='<div id="score-player-root"></div>', js_on_load=MOUNT_JS % {"player": static_url("player.js")},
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
