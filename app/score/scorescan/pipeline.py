"""End to end: upload (image or PDF) -> recognised MusicXML (with lyrics) + confidence note, streamed.

``scan_stream`` is a generator of events so the UI can show and play the score while the page is still processing:

    status    a progress message
    partial   the first system of page 1, read alone from a crop (a rough but playable score)
    page      the pages read so far, joined (page 1 may come twice: without lyrics, then with them)
    final     everything done: ``ScanResult`` (the cross-check engine, if asked for, may still be running: ``result.cross``)

Server-side audio is not part of the critical path any more: the browser plays the MusicXML
(``static/score_player``).  ``scan(render_tracks=True)`` still writes the rehearsal MP3s/MIDI for callers that want
files (tests, ``eval_*``); it calls the same ``scan_stream`` and then ``tracks.make_tracks``.

Critical path of a one-page upload: load -> layout of the page (also gives the staff space the
engine needs and the first system's rows) -> engine on the first-system crop (partial) -> engine on the page, while a
worker thread reads the lyric lines -> rhythm repair, voice split, lyric attachment -> MusicXML.  The second engine
(cross-check) starts only after the page is shown.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2

from . import barmap, choir, gpu_session, clef as clef_mod, confidence, doubts as doubts_mod, layout, lyrics, musicxml as mx, names as names_mod, omr, photo, reader as reader_mod, rhythm, sms as sms_mod, timing, tracks, vote as vote_mod
from .timing import stage


@dataclass
class ScanResult:
    outdir: Path
    musicxml: bytes
    report: dict
    confidence: confidence.Confidence
    manifest: dict | None = None
    pages: list = field(default_factory=list)
    layout: choir.Layout | None = None
    sources: dict | None = None  # {"maps": [barmap.PageMap], "parts": {name: image staves}}: where each bar is on the page (scorescan.barmap)
    doubts: dict | None = None  # {"bars": [...], "omitted": [...]}: bars to compare with the printed copy (scorescan.doubts)
    cross: "Future | None" = None  # resolves to {page index: stats} once the cross-check engine has read the pages
    voted: "Future | None" = None  # resolves to the ScanResult of the voted score (copista + homr, bar by bar) when ``vote`` is on
    _rebuild: object = None  # callable(cross dict) -> Confidence

    def confidence_with(self, cross: dict | None) -> confidence.Confidence:
        """The confidence note once the cross-check result is in (the same note ``scan`` returns without deferral)."""
        return self._rebuild(cross) if self._rebuild else self.confidence


@dataclass
class ScanEvent:
    kind: str  # status | partial | page | final
    message: str = ""
    xml: bytes | None = None
    result: ScanResult | None = None
    info: dict = field(default_factory=dict)


GPU_FALLBACK_NOTE = "No graphics processor is free right now, so this page is read on the processor and takes longer."


def _lyric_plan(plan: choir.Plan, lay: choir.Layout) -> lyrics.PartPlan:
    last_kb_pair = bool(plan.kinds) and plan.kinds[-1] == "keyboard" and len(plan.slots[-1]) >= 2
    shared = lay.kind in ("closed", "open")
    return lyrics.PartPlan(plan.slots, [k == "voice" for k in plan.kinds], share=shared,
                           joined_bars=last_kb_pair or not shared, skip_below_when_above_has_lyrics=lay.kind == "closed" and all(v.role != "whole" for v in lay.voices))


OCR_WORKERS = int(os.environ.get("SCORESCAN_OCR_WORKERS", "2"))


def _ocr_all(rd) -> None:
    """Read every lyric strip of a page reader into its cache, ``OCR_WORKERS`` tesseract processes at a time (a strip
    costs ~0.4 s, mostly the process); ``attach_lyrics`` then finds the lines there."""
    rd.extend = False  # the gate's second-stage readings come after the page is shown (finish_lyrics)
    incomplete = getattr(rd, "incomplete_systems", set())
    jobs = [(si, slot) for si in range(len(rd.systems)) if si not in incomplete for slot in range(len(rd.systems[si]))]
    with ThreadPoolExecutor(max_workers=OCR_WORKERS) as pool:
        for f in [pool.submit(rd.candidates, si, slot) for si, slot in jobs]:
            f.result()


class _LyricPrefetch(threading.Thread):
    """Reads the page layout and the OCR of every lyric strip while the engine is busy (the engine leaves a core idle
    part of the time).  ``attach_lyrics`` finds the lines in the reader's cache."""

    def __init__(self, grays: list, staves_total: int, langs: str, read_lyrics: bool):
        super().__init__(daemon=True)
        self.grays, self.staves_total, self.langs, self.read_lyrics = grays, staves_total, langs, read_lyrics
        self.readers: list = [None] * len(grays)
        self.errors: list = [None] * len(grays)
        self.error: BaseException | None = None
        self.seconds = 0.0

    def run(self):
        t = time.perf_counter()
        try:
            for i, g in enumerate(self.grays):
                try:
                    rd = lyrics.PageReader(g, self.staves_total, self.langs)
                except layout.LayoutError as e:
                    self.errors[i] = str(e)
                    continue
                self.readers[i] = rd
                if self.read_lyrics:
                    _ocr_all(rd)
        except BaseException as e:  # noqa: BLE001 - surfaced by the joining thread
            self.error = e
        self.seconds = time.perf_counter() - t


READER_MODES = ("auto", "off")


class _ReaderJob(threading.Thread):
    """The sheet-music-scanner reader on the page images, started before copista and run beside it (one model load, every candidate picture):
    the page as the photo step left it and, for a photo, the raw picture, so the better of the two can be used (``sms.better_read``)."""

    def __init__(self, backend, jobs: list):
        super().__init__(daemon=True)
        self.backend, self.jobs = backend, jobs  # jobs: [(page index, "prepared" | "raw", path)]
        self.reads: dict = {}
        self.error: BaseException | None = None
        self.seconds = 0.0
        self.rec = timing.current()

    def run(self):
        t = time.perf_counter()
        try:
            with timing.use(self.rec):
                with stage("reader"):
                    for (i, kind, _p), read in zip(self.jobs, self.backend.read_images([p for _i, _k, p in self.jobs])):
                        self.reads[(i, kind)] = read
        except BaseException as e:  # noqa: BLE001 - surfaced by whoever needs the reading
            self.error = e
        self.seconds = time.perf_counter() - t

    def get(self) -> dict:
        self.join()
        if self.error is not None:
            raise omr.OMRError(f"the sheet-music-scanner reader failed: {self.error}") from self.error
        return self.reads


def reader_enabled(reader: str | None) -> tuple["sms_mod.SmsBackend | None", str | None]:
    """(backend, None) when the reader is to be used, (None, why not) when it is off or cannot run here.  A reader that is wanted (``auto``) and
    cannot run is reported in the confidence note, not hidden."""
    mode = reader if reader is not None else os.environ.get("SCORESCAN_READER", "auto")
    if mode not in READER_MODES:
        raise omr.OMRError(f"reader must be one of {READER_MODES}, not {mode!r}")
    if mode == "off":
        failed = os.environ.get("SCORESCAN_READER_FAILED")
        return None, (f"the sheet-music-scanner reader could not start ({failed}); copista alone read the page" if failed else None)
    be = sms_mod.SmsBackend()
    ok, why = be.available()
    return (be, None) if ok else (None, f"the sheet-music-scanner reader is not available here ({why}); copista alone read the page")


def _is_photo_report(workdir: Path) -> bool:
    try:
        return bool(json.loads((Path(workdir) / "photo.json").read_text()).get("applied"))
    except (OSError, ValueError):
        return False


def _margin_edge_only(workdir: Path) -> bool:
    """A scan the photo step evened out only for a margin it took for the paper's edge (``photo.margin_edge_only``): print, not a photo."""
    try:
        return photo.margin_edge_only(json.loads((Path(workdir) / "photo.json").read_text()))
    except (OSError, ValueError):
        return False


def _camera_signs(workdir: Path) -> bool:
    """The photo step changed the picture and saw a camera sign (``photo.camera_signs``: the paper's edge in the frame, uneven light, a turn): a camera photo.
    Scans and renders of print show none (439 real-print pages, Sheetly's 31 clean renders, the bundled book-scan renders); every phone photo the photo step
    accepts of gregology's 114 (103) and all 31 of Sheetly's photo31 show at least one."""
    try:
        d = json.loads((Path(workdir) / "photo.json").read_text())
    except (OSError, ValueError):
        return False
    return bool(d.get("applied")) and bool(photo.camera_signs(d))


RAW_PREFERRED_BY = 5  # bars (that add up) the straightened picture must have more than the raw one to be read instead: on 114 phone photos it never did


def _pick_candidates(reads: dict, i: int) -> list[tuple[str, dict]]:
    """The readings of page ``i`` that exist, the one to use first: the raw picture unless the straightened page has at least ``RAW_PREFERRED_BY`` more bars that add up
    (``sms.read_quality``).  The reader's own finder on the raw photo read 0.20 % of the notes wrong on the 81 real photos, on the app's straightened page 5.24 %."""
    c = [(k, reads[(i, k)]) for k in ("raw", "prepared") if (i, k) in reads]
    if len(c) == 2 and sms_mod.read_quality(c[1][1])["bars_ok"] >= sms_mod.read_quality(c[0][1])["bars_ok"] + RAW_PREFERRED_BY:
        c.reverse()
    return c


def source_of(path) -> str:
    """``"pdf"`` when all uploaded files are PDFs, else ``"image"``."""
    paths = [Path(p) for p in path] if isinstance(path, (list, tuple)) else [Path(path)]
    return "pdf" if paths and all(p.suffix.lower() == ".pdf" for p in paths) else "image"


def scan_stream(*args, **kwargs) -> Iterator[ScanEvent]:
    """See ``_scan_stream``.  A scan abandoned half way (the user left, an error) stops its GPU session, which frees the GPU."""
    holder: dict = {}
    try:
        yield from _scan_stream(*args, _holder=holder, **kwargs)
    finally:
        if holder.get("session") is not None:
            holder["session"].cancel()


def _scan_stream(path: Path | list[Path] | tuple[Path, ...], outdir: Path | None = None, backend: str = omr.DEFAULT_BACKEND, cross_check: str | None = None,
                 read_lyrics: bool = True, langs: str = lyrics.DEFAULT_LANGS, dpi: int = 200,
                 layout_hint: str = "auto", max_side: int = omr.MAX_SIDE, repair_rhythm: bool = True,
                 partial: bool = True, defer_cross_check: bool = True, vote: bool = False, reader: str | None = None, source: str = "image",
                 _holder: dict | None = None) -> Iterator[ScanEvent]:
    outdir = Path(outdir or tempfile.mkdtemp(prefix="scorescan_"))
    outdir.mkdir(parents=True, exist_ok=True)
    work = outdir / "pages"
    in_paths = [Path(p) for p in path] if isinstance(path, (list, tuple)) else Path(path)
    with stage("load_pages"):
        images = omr.load_pages(in_paths, work, dpi=dpi, max_side=max_side)
    rd_be, rd_why = reader_enabled(reader)
    if vote and cross_check and rd_be is not None:
        raise omr.OMRError("vote=True compares copista with homr; with the sheet-music-scanner reader on (the default) pass reader='off'")
    raws = []   # the pictures as loaded, kept for the reader (the photo step overwrites page 1)
    for k, im in enumerate(images):
        raws.append(work / f"raw_{k + 1}{im.suffix}")
        shutil.copyfile(im, raws[-1])
    photo_err: photo.PhotoRejected | None = None
    with stage("photo"):   # phone photos: find the page, flatten, even out the light, straighten the staves
        try:
            images = photo.prepare_pages(in_paths, images, work)
        except photo.PhotoRejected as e:
            if rd_be is None or e.cut:   # a picture that misses part of the page is not readable by any reader
                raise
            photo_err = e
    photographed = photo_err is not None or (_is_photo_report(work) and not _margin_edge_only(work))
    grays = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in images]

    # ---- layout of page 1: staff space, incipit masking (before reader/engine start), first system for partial result
    page1, sp = None, None
    with stage("layout"):
        try:
            page1 = layout.analyze(grays[0])
            if photo_err is None and not photographed:
                cleaned, incipit_box = layout.mask_incipit_stub(grays[0], page1)
                if incipit_box is not None:
                    c_img = work / "page_1_no_incipit.png"
                    cv2.imwrite(str(c_img), cleaned)
                    images = [c_img, *images[1:]]
                    grays[0] = cleaned
                    page1 = layout.analyze(cleaned)
            sp = layout.staff_space(page1)
        except layout.LayoutError:
            pass  # no partial result and no staff-space hint; the lyric step reports the failure per page

    job: _ReaderJob | None = None
    if rd_be is not None:
        jobs = []
        for k, (im, raw) in enumerate(zip(images, raws), start=1):
            if photo_err is None:
                jobs.append((k, "prepared", im))
            if photographed:
                jobs.append((k, "raw", raw))
        job = _ReaderJob(rd_be, jobs)
    be = omr.get_backend(backend)
    use_gpu_session = gpu_session.enabled(be.name == "copista" and photo_err is None and be.inprocess(),
                                          rd_be is not None and sms_mod.inprocess())
    if job is not None and not use_gpu_session:
        job.start()   # beside copista; with a GPU session it starts below, once the session's tasks are known
    later_sp = None
    if use_gpu_session and len(images) > 1:   # the staff space of pages 2.. is a CPU stage, done beside the layout of page 1: the session takes its tasks at start
        _ex = ThreadPoolExecutor(max_workers=1)
        later_sp = _ex.submit(lambda: [_staff_space(g) for g in grays[1:]])
        _ex.shutdown(wait=False)

    ev = choir.Evidence()
    first_xml_staves = None
    gpu_noted = False   # the CPU-instead-of-GPU line is said once per scan
    session: gpu_session.GpuSession | None = None
    crop = layout.first_system_crop(page1) if partial and page1 is not None and be.name.startswith("copista") and photo_err is None else None
    cpath = work / "first_system.png"
    if crop is not None:
        cv2.imwrite(str(cpath), crop[0])
    if use_gpu_session:   # ONE GPU acquisition for the whole scan: first system, pages, reader, in the order the user needs them
        tasks: list = []
        if crop is not None:
            tasks.append(("copista", "first", cpath, sp))
        if be.name == "copista" and photo_err is None:
            sps = [sp] + (later_sp.result() if later_sp is not None else [])
            tasks += [("copista", ("page", i), img, sps[i - 1]) for i, img in enumerate(images, start=1)]
        if job is not None:
            tasks.append(("sms", "reader", [p for _i, _k, p in job.jobs], None))
        session = gpu_session.GpuSession(tasks)
        if job is not None:
            job.backend = session.reader_view()
        if _holder is not None:
            _holder["session"] = session
        session.start()
        if job is not None:
            job.start()
    if crop is not None:
        img, n1 = crop
        res: dict = {}

        def ocr_first():  # evidence for the layout decision, read while the engine reads the crop
            try:
                pr = lyrics.PageReader(img, n1, langs)
                res["labels"] = names_mod.read_labels(pr.page, pr.systems[0])
                if read_lyrics:
                    res["lyr"] = {slot: pr.has_lyrics(slot) for slot in range(n1)}
            except Exception as e:  # noqa: BLE001 - the partial is a preview; its evidence may be absent
                res["error"] = f"{type(e).__name__}: {e}"

        th = threading.Thread(target=ocr_first, daemon=True)
        th.start()
        yield ScanEvent("status", "reading the first system")
        try:
            with stage("engine_first_system"):
                xml_c, tm_c = session.copista("first") if session is not None else be.recognize_timed(cpath, sp)
        except omr.OMRError as e:
            th.join()
            yield ScanEvent("status", f"first system could not be read separately ({e}); reading the whole page")
        else:
            th.join()
            with stage("partial_split"):
                root_c = mx.parse(xml_c)
                first_xml_staves = len(choir.staff_refs(root_c))
                ev_c = choir.Evidence()
                if "labels" in res and first_xml_staves == n1:
                    ev_c.labels, ev_c.raw_labels = res["labels"]
                    ev_c.lyrics_under = dict(res.get("lyr", {}))
                lay_c = choir.decide(root_c, ev_c, layout_hint)
                clef_mod.fix_page(root_c, lay_c, None)  # the range rule only: the crop's image is not read for the 8 here
                plan_c = choir.apply(root_c, lay_c, ev_c)
                pxml = mx.tostring(plan_c.root)
            timing.mark("first_result")
            if tm_c.get("gpu_fallback"):
                gpu_noted = True
                yield ScanEvent("status", GPU_FALLBACK_NOTE)
            yield ScanEvent("partial", "first system", pxml, info={"engine": tm_c, "voices": plan_c.names})

    # ---- whole pages
    yield ScanEvent("status", "reading the page")
    pages: list[omr.PageResult] = []
    n_pages = len(images)
    staves_hint = first_xml_staves or (len(page1.staves) if page1 is not None and len(page1.staves) <= 4 else None)
    prefetch = None
    if staves_hint:
        prefetch = _LyricPrefetch(grays, staves_hint, langs, read_lyrics)
        prefetch.start()
    state = _State(read_lyrics, langs, layout_hint, repair_rhythm, outdir)
    for i, img in enumerate(images, start=1):
        t = time.perf_counter()
        pr = omr.PageResult(index=i, image=img, engine=be.name)
        try:
            if photo_err is not None:   # the photo step refused the picture; the reader alone reads it (below), or the retake request stands
                pr.xml, pr.engine_timings = _reader_alone(job, i, photo_err, raws[i - 1], state.reader_doubt), {}
                pr.engine = "sms"
            else:
                with stage("engine"):
                    if session is not None:
                        pr.xml, pr.engine_timings = session.copista(("page", i))
                    else:
                        pr.xml, pr.engine_timings = be.recognize_timed(img, _staff_space(grays[i - 1]) if i > 1 else sp)
            if pr.engine_timings.get("gpu_fallback") and not gpu_noted:
                gpu_noted = True
                yield ScanEvent("status", GPU_FALLBACK_NOTE)
            pr.stats = mx.stats(mx.parse(pr.xml))
        except photo.PhotoRejected:
            raise   # neither the photo step nor the reader can read this picture: the retake request goes to the user
        except omr.OMRError as e:
            pr.error = str(e)
        pr.seconds = time.perf_counter() - t
        pages.append(pr)
        if pr.xml is None:
            yield ScanEvent("status", f"page {i}: {pr.error}")
            continue
        state.add_ok(pr)
        if i == 1 and prefetch is not None:
            # the lyric lines were being read while the engine worked; wait for the rest if it is not done
            with stage("lyrics_wait"):
                prefetch.join()
            if prefetch.error is not None:
                raise prefetch.error
            timing.add("lyrics_prefetch_thread", prefetch.seconds)
        with stage("assemble"):
            xml = state.assemble(grays, prefetch)
        timing.mark("page_done" if i == 1 else f"page{i}_done")
        yield ScanEvent("page", f"page {i} of {n_pages} read", xml, info={"pages_done": i, "pages": n_pages, "doubts": state.doubts.as_dict(), "sources": state.sources})
    ok = [p for p in pages if p.xml is not None]
    failed = [p for p in pages if p.xml is None]
    if not ok:
        raise omr.OMRError("no page could be recognised: " + "; ".join(f"page {p.index}: {p.error}" for p in pages))

    # second stage of the lyric gate: lines that failed on the first readings get more readings now that the page is
    # playable; the final score carries whatever they show
    if prefetch is not None and any(rd is not None and rd.deferred for rd in prefetch.readers):
        yield ScanEvent("status", "checking the lyric lines that were doubtful")
        with stage("lyrics_stage2"):
            for rd in prefetch.readers:
                if rd is not None:
                    rd.extend = True
            state.assemble(grays, prefetch)
    result = state.finish(pages, ok, failed, backend, cross_check)
    if job is not None or rd_why:
        yield ScanEvent("status", "comparing with the sheet-music-scanner reader" if job is not None else rd_why)
        merge_source = "image" if source == "image" and (photo_err is not None or _camera_signs(work)) else "pdf"   # an image without camera signs is print: the safe merge
        res2 = _reader_result(state, pages, ok, failed, job, grays, prefetch, backend, cross_check, rd_why, photo_err, raws, photographed, merge_source)
        if res2 is not None:
            result = res2
            yield ScanEvent("page", "pages re-read with the sheet-music-scanner reader", result.musicxml,
                            info={"pages_done": n_pages, "pages": n_pages, "doubts": result.doubts, "sources": result.sources, "reader": True})
    # ---- cross-check: after the page is shown (deferred), or inline for the blocking API.  With ``vote`` the second engine's
    # pages are also voted bar by bar against the first engine's (``vote.py``); the voted score replaces the first one when ready:
    # ``result.voted`` (deferred) or the final result itself (inline).
    if vote and not cross_check:
        raise omr.OMRError("vote needs a second engine: pass cross_check='homr'")
    if cross_check:
        be2 = omr.get_backend(cross_check)
        fut: Future = Future()
        vfut: Future | None = Future() if vote else None

        def run_cross():
            try:
                with stage("cross_check"):
                    res2 = omr.recognize_pages([p.image for p in ok], be2)
                cross, hx = {}, {}
                for p, r in zip(ok, res2):
                    if r.xml is not None:
                        cross[p.index] = {**r.stats, "engine": be2.name}
                        hx[p.index] = r.xml
                fut.set_result(cross)
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)
                if vfut is not None:
                    vfut.set_exception(e)
                return
            if vfut is not None:
                try:
                    vfut.set_result(_voted_result(state, pages, ok, failed, hx, grays, prefetch, backend, cross_check, cross))
                except BaseException as e:  # noqa: BLE001 - shown by whoever waits on result.voted
                    vfut.set_exception(e)

        if defer_cross_check:
            rec = timing.current()

            def run_cross_recorded():
                with timing.use(rec):
                    run_cross()

            threading.Thread(target=run_cross_recorded, daemon=True).start()
            result.cross = fut
            result.voted = vfut
        else:
            run_cross()
            result.cross = fut
            result.voted = vfut
            result.confidence = result.confidence_with(fut.result())
            state.write_report(result)
            if vfut is not None:
                voted = vfut.result()
                voted.cross, voted.voted = fut, vfut
                result = voted
    timing.mark("final_done")
    yield ScanEvent("final", "done", result.musicxml, result)


def _reader_alone(job: "_ReaderJob | None", page: int, err: "photo.PhotoRejected", raw: Path | None = None, doubt: dict | None = None) -> bytes:
    """A picture the photo step refused, read by the reader on the raw picture: the MusicXML with one part per line it found (the page's
    structure cannot be known without the photo step's straightened page), or the photo step's retake request when the reader found no
    bar whose notes add up either."""
    if job is None:
        raise err
    try:
        read = job.get().get((page, "raw"))
    except omr.OMRError as e:
        raise photo.PhotoRejected(f"{err.reason}; the second reader failed too ({e})", err.advice) from e
    if read is None or sms_mod.read_quality(read)["bars_ok"] < 1:
        raise err
    try:
        gray = cv2.imread(str(raw), cv2.IMREAD_GRAYSCALE) if raw is not None else None
        if gray is None:
            return sms_mod.lines_to_musicxml([l["checked"] for l in read["lines"]], 1)  # no picture to see the systems in: one line of music
        xml, info = reader_mod.photo_page(read, gray)   # the page-level guard: no copista here to fall back on, so a page it declines is shown with every bar tinted
        if xml is None:
            xml = reader_mod.alone_xml(read, gray)[0]
            info = {"unfit": [m.get("number") for m in mx.parse(xml).find("part").findall("measure")], "guard": info["guard"]}
        if doubt is not None:
            doubt[page] = list(info["unfit"])
        return xml
    except sms_mod.SmsError as e:
        raise photo.PhotoRejected(f"{err.reason}; the reader could not make notes of what it saw ({e})", err.advice) from e


def choose_merge(xml: bytes, cands: list, pics: dict, glyphs: dict, skip, photographed: bool, source: str, quality: dict) -> "tuple[str, reader_mod.Merge] | None":
    """The merge of one page from the readings ``cands`` (``_pick_candidates`` order), (picture kind, ``reader.Merge``), None when there is no reading.  ``quality``: {kind: ``sms.read_quality``}.
    A photo the reader's finder reads whole is its own page, from the first picture that gives one, unless that picture is a lot less of the sheet than one the guard declined."""
    chosen = None
    for kd, r in cands:
        m = reader_mod.merge_page(xml, r, pics[kd], glyphs, skip, photo=photographed, source=source)
        alone = m.rebuilt is not None and m.guard is None and photographed
        if alone and chosen is not None and quality[kd]["bars_ok"] < 0.9 * quality[chosen[0]]["bars_ok"]:
            alone = False
            continue
        if chosen is None or alone or (m.eligible and not chosen[1].eligible):
            chosen = (kd, m)
        if m.eligible or alone:
            break
    return chosen


def _reader_result(state: "_State", pages, ok, failed, job, grays, prefetch, backend: str, cross_check, why_not: str | None,
                   photo_err, raws, photographed: bool = False, source: str = "image") -> "ScanResult | None":
    """The pages with the reader's bars written into the staves it may read (``reader.merge_page``), through the same assembly again.  None when
    there is nothing to merge (no reader here, reader-only pages).  The report (``report['reader']``), the confidence note and the doubts
    (kind ``readers``: the bars where the two readers differ) say what was done and what was not."""
    reports, merged, bars, doubt = [], [], {}, {}
    reads, err = {}, None
    if job is not None:
        try:
            with stage("reader_wait"):
                reads = job.get()
        except omr.OMRError as e:
            err = str(e)
    if err is None and job is not None and photo_err is None:
        with stage("reader_merge"):
            for p in ok:
                k = state.ok.index(p)
                rd = state.final["readers"][k]
                cands = _pick_candidates(reads, p.index)
                rep = {"page": p.index, "candidates": {kd: sms_mod.read_quality(r) for kd, r in cands}, "timings": {kd: r.get("timings") for kd, r in cands}}
                pics = {"prepared": grays[p.index - 1], "raw": cv2.imread(str(raws[p.index - 1]), cv2.IMREAD_GRAYSCALE)}
                glyphs = {s.slot: g for s in state.final["lay"].staves if rd is not None and (g := clef_mod.printed_glyph(rd, s.slot))} if rd is not None else {}
                chosen = choose_merge(p.xml, cands, pics, glyphs, frozenset(state.final["lay"].accompaniment_slots), photographed, source, rep["candidates"])
                if chosen is None:
                    rep["error"] = "the reader read nothing on this page"
                    reports.append(rep)
                    merged.append(p)
                    continue
                kd, m = chosen
                rep.update({"source": kd, **m.as_dict()})
                reports.append(rep)
                bars[p.index] = [n for _s, n in m.doubtful]
                doubt[p.index] = list(m.unfit) + list(m.doubt_all)
                if m.xml is None:
                    merged.append(p)
                    continue
                q = omr.PageResult(index=p.index, image=p.image, engine=p.engine, xml=m.xml, seconds=p.seconds, engine_timings=p.engine_timings,
                                   reader_alone=m.rebuilt is not None)
                q.stats = mx.stats(mx.parse(m.xml))
                merged.append(q)
    elif photo_err is not None and job is not None and err is None:
        reports = [{"page": p.index, "source": "raw", "candidates": {kd: sms_mod.read_quality(r) for kd, r in _pick_candidates(reads, p.index)},
                    "note": f"photo step refused the picture ({photo_err.reason}); the reader read the raw picture alone"} for p in ok]
    changed = (any(q is not p for q, p in zip(merged, ok)) or any(doubt.values())) if merged else False
    if changed:
        st2 = _State(state.read_lyrics, state.langs, state.layout_hint, state.repair_rhythm, state.outdir)
        st2.ok = merged
        st2.reader_bars = bars
        st2.reader_doubt = doubt
        with stage("assemble_reader"):
            st2.assemble(grays, prefetch)
        res = st2.finish(pages, merged, failed, backend, cross_check)
    else:
        st2, res = state, state.finish(pages, ok, failed, backend, cross_check)
    res.report["reader"] = {"mode": "sms main reader on eligible staves", "pages": reports, "error": err, "unavailable": why_not,
                            "photo_refused": photo_err.reason if photo_err else None}
    res.confidence = res.confidence_with(None)
    n_rep = sum(r.get("replaced", 0) for r in reports)
    n_bars = sum(r.get("bars", 0) for r in reports)
    n_diff = sum(len(r.get("doubtful", [])) for r in reports)
    if job is not None and err is None and photo_err is None:
        res.confidence.checks.append(f"read by two readers: {n_bars} bar(s) of single-voice staves taken from the sheet-music-scanner reader, {n_diff} of them differ from copista (tinted)")
    if photo_err is not None and err is None:
        res.confidence.messages.append(f"The photo could not be straightened ({photo_err.reason}); it was read by the sheet-music-scanner reader alone, with the staves grouped into systems as the picture shows them. Check the notes against your copy.")
    for r in reports:
        for x in r.get("skipped", []):
            if x["slot"] is None and "not used" not in x["reason"]:
                res.confidence.messages.append(f"Page {r['page']}: {x['reason']}.")
        if r.get("error"):
            res.confidence.messages.append(f"Page {r['page']}: {r['error']}.")
    if err:
        res.confidence.messages.append(f"{err}; copista alone read the page.")
    if why_not:
        res.confidence.messages.append(why_not + ".")
    st2.write_report(res)
    timing.mark("reader_done")
    return res


def _voted_result(state: "_State", pages, ok, failed, hx: dict, grays, prefetch, backend: str, cross_check: str, cross: dict) -> ScanResult:
    """The score after the vote: the first engine's pages with the bars the checks preferred from the second engine, run through
    the same assembly (rhythm repair, clefs, voice split, lyrics) again.  Per page report in ``report["vote"]``."""
    reports, voted, vote_bars = [], [], {}
    with stage("vote"):
        for p in ok:
            hxml = hx.get(p.index)
            if hxml is None:
                reports.append({"page": p.index, "error": f"{cross_check} read nothing on this page: not voted"})
                voted.append(p)
                continue
            syl = None
            k = state.ok.index(p)
            rd, plan = state.final["readers"][k], state.final["lyric_plans"][k]
            if state.read_lyrics and rd is not None:
                with stage("vote_syllables"):
                    try:
                        syl = vote_mod.syllable_counts(rd, plan, len(mx.parse(p.xml).find("part").findall("measure")))
                    except layout.LayoutError:
                        syl = None  # no bars in the image: no lyric evidence for this page (the lyric step says so itself)
            try:
                glyphs = None
                if rd is not None:
                    with stage("vote_clef_glyphs"):
                        glyphs = {s.slot: g for s in state.final["lay"].staves if (g := clef_mod.printed_glyph(rd, s.slot))}
                pv = vote_mod.vote_page(p.xml, hxml, syl, glyphs, frozenset(state.final["lay"].accompaniment_slots), second=cross_check)
            except (vote_mod.VoteError, mx.MusicXMLError) as e:
                reports.append({"page": p.index, "error": f"vote failed: {e}"})
                voted.append(p)
                continue
            reports.append({"page": p.index, **pv.as_dict()})
            vote_bars[p.index] = [n for _s, n in pv.doubtful]
            if pv.xml is None:
                voted.append(p)
                continue
            q = omr.PageResult(index=p.index, image=p.image, engine=p.engine, xml=pv.xml, seconds=p.seconds, engine_timings=p.engine_timings)
            q.stats = mx.stats(mx.parse(pv.xml))
            voted.append(q)
    st2 = _State(state.read_lyrics, state.langs, state.layout_hint, state.repair_rhythm, state.outdir)
    st2.ok = voted
    st2.vote_bars = vote_bars
    with stage("assemble_voted"):
        st2.assemble(grays, prefetch)
    res = st2.finish(pages, voted, failed, backend, cross_check)
    res.report["vote"] = {"engines": [backend, cross_check], "pages": reports}
    res.confidence = res.confidence_with(cross)
    n_changed = sum(len(r.get("changed_bars", [])) for r in reports)
    n_doubt = sum(len(r.get("doubtful", [])) for r in reports)
    errs = [f"page {r['page']}: {r['error']}" for r in reports if r.get("error")]
    skipped = [f"page {r['page']}: {x['reason']}" for r in reports for x in r.get("skipped", [])]
    res.confidence.checks.append(f"two engines compared bar by bar: {n_changed} bar(s) taken from {cross_check}, {n_doubt} bar(s) where neither reading fit")
    for e in errs + skipped:
        res.confidence.messages.append(f"The second reading could not be used: {e}.")
    for r in reports:
        for c in r.get("clef_choices", []):
            if c.get("label_differs"):
                res.confidence.messages.append(
                    f"Page {r['page']}, staff {c['slot'] + 1}: the clef may be misread (copista {c['copista'][0]}{c['copista'][1]}, "
                    f"{cross_check} {c['homr'][0]}{c['homr'][1]}, print {c['image'] or 'not read'}). The notes were left as read: check the clef.")
    st2.write_report(res)
    timing.mark("voted_done")
    return res


def _staff_space(gray) -> float | None:
    try:
        return layout.staff_space(layout.analyze(gray))
    except layout.LayoutError:
        return None


class _State:
    """Everything that carries from one page to the next (the layout decision is made on page 1)."""

    def __init__(self, read_lyrics, langs, layout_hint, repair_rhythm, outdir):
        self.read_lyrics, self.langs, self.layout_hint, self.repair_rhythm, self.outdir = read_lyrics, langs, layout_hint, repair_rhythm, outdir
        self.ok: list[omr.PageResult] = []
        self.final: dict = {}
        self._barmaps: dict = {}
        self.sources: dict = {"maps": [], "parts": {}}
        self.vote_bars: dict = {}  # page index -> bar numbers where the engine vote found neither reading fit
        self.reader_bars: dict = {}  # page index -> bar numbers where the sheet-music-scanner reader and copista differ
        self.reader_doubt: dict = {}  # page index -> bar numbers of a photo the reader's page is not sure of (bars that do not add up; every bar when its clefs disagree)

    def add_ok(self, pr):
        self.ok.append(pr)

    def assemble(self, grays, prefetch) -> bytes:
        """Join the pages read so far (trees are rebuilt from the engine XML each time, so calling again is safe)."""
        ok = self.ok
        raw_roots, short, repairs = [], [], []
        with stage("rhythm_repair"):
            for k, p in enumerate(ok):
                root = mx.parse(p.xml)
                sb = rhythm.fix_short_bars(root, first_page=(k == 0))
                raw_roots.append(root)
                short.append(sb)
                repairs.append(rhythm.repair_bars(root, sb.lengths) if self.repair_rhythm else None)
        staves_total = len(choir.staff_refs(raw_roots[0]))
        read_lyrics = self.read_lyrics
        readers, errors = [], []
        for p in ok:
            g = grays[p.index - 1]
            rd, err = None, None
            if prefetch is not None and prefetch.staves_total == staves_total and prefetch.readers[p.index - 1] is not None:
                rd = prefetch.readers[p.index - 1]
            elif prefetch is not None and prefetch.staves_total == staves_total and prefetch.errors[p.index - 1]:
                err = prefetch.errors[p.index - 1]
            else:
                with stage("layout"):
                    try:
                        rd = lyrics.PageReader(g, staves_total, self.langs)
                    except layout.LayoutError as e:
                        err = str(e)
                if rd is not None and self.read_lyrics:   # the prefetch guessed another staff count: read the strips in parallel, as it does
                    with stage("lyrics_ocr_parallel"):
                        _ocr_all(rd)
            readers.append(rd)
            errors.append(err)
        ev = choir.Evidence()
        if readers[0] is not None:
            rd0 = readers[0]
            with stage("margin_names"):
                ev.labels, ev.raw_labels = names_mod.read_labels(rd0.page, rd0.first_complete_system())
            if self.read_lyrics:
                with stage("lyrics_ocr"):
                    for slot in range(staves_total):
                        ev.lyrics_under[slot] = rd0.has_lyrics(slot)
        with stage("voice_split"):
            lay = choir.decide(raw_roots[0], ev, self.layout_hint)
        roots, lyric_reports, split_reports, lyric_plans, part_slots = [], [], [], [], {}
        for p, root, rd, err in zip(ok, raw_roots, readers, errors):
            refs = choir.staff_refs(root)
            g = lambda c: "G" if c == "G8" else c  # the octave sign is decided per page below, not part of the structure
            if [(r.part, r.staff, g(r.clef)) for r in refs] != [(r.part, r.staff, g(r.clef)) for r in lay.staves]:
                raise omr.OMRError(f"page {p.index} has a different staff structure from page 1 "
                                   f"({[r.clef for r in refs]} vs {[r.clef for r in lay.staves]}); cannot join")
            with stage("clefs"):
                cfix = clef_mod.fix_page(root, lay, rd, reader_clefs=p.reader_alone)
            with stage("voice_split"):
                plan = choir.apply(root, lay, ev)
            split_reports.append({"page": p.index, **plan.report.as_dict(), "clef_fixes": cfix.as_dict()["fixes"]})
            lyric_plans.append(_lyric_plan(plan, lay))
            part_slots = dict(zip(plan.names, plan.slots))
            if read_lyrics:
                if rd is None:
                    rep = lyrics.LyricReport(status="skipped", reason=f"layout analysis failed: {err}")
                else:
                    with stage("lyrics_ocr"):
                        rep = lyrics.attach_lyrics(plan.root, grays[p.index - 1], self.langs, _lyric_plan(plan, lay), rd,
                                                   staves_total)
                lyric_reports.append({"page": p.index, "report": rep.as_dict(), "parts": plan.names})
            roots.append(plan.root)
        with stage("musicxml"):
            try:
                joined = mx.join_pages(roots)
            except mx.MusicXMLError as e:
                raise omr.OMRError(f"pages could not be joined: {e}") from e
            xml = mx.tostring(joined)
        self.sources = self._sources(ok, grays, readers, lyric_plans, roots, part_slots)
        self.doubts = doubts_mod.collect(roots, lyric_reports, repairs, joined, [p.index for p in ok], self.vote_bars, self.reader_bars, self.reader_doubt)
        self.final = dict(lyric_plans=lyric_plans, readers=readers, raw_roots=raw_roots, short=short, repairs=repairs, lay=lay, ev=ev, lyric_reports=lyric_reports,
                          split_reports=split_reports, joined=joined, xml=xml)
        return xml

    def _sources(self, ok, grays, readers, lyric_plans, roots, part_slots) -> dict:
        """Bar n of the score -> its place on the uploaded page (``barmap``); an error is reported, not hidden."""
        maps = []
        with stage("barmap"):
            for p, rd, lp, root in zip(ok, readers, lyric_plans, roots):
                n = len(root.find("part").findall("measure"))
                key = (p.index, n, id(rd), tuple(map(tuple, lp.slots)), tuple(lp.voice), lp.joined_bars)
                if key not in self._barmaps:
                    try:
                        self._barmaps[key] = barmap.map_page(p.index, grays[p.index - 1], rd, lp, n)
                    except Exception as e:  # noqa: BLE001 - a failed mapping must not stop the score; the player says it is missing
                        self._barmaps[key] = barmap.PageMap(p.index, n, "no_layout", f"{type(e).__name__}: {e}")
                maps.append(self._barmaps[key])
        return {"maps": maps, "parts": {k: list(v) for k, v in part_slots.items()}}

    def finish(self, pages, ok, failed, backend, cross_check) -> ScanResult:
        f = self.final
        lay, joined, xml = f["lay"], f["joined"], f["xml"]
        read_lyrics = self.read_lyrics

        def build_conf(cross):
            with stage("confidence"):
                conf = confidence.assess(ok, cross, f["lyric_reports"], joined, failed, read_lyrics, lay, f["split_reports"], doubts=self.doubts)
            n_rep = 0
            for sr in f["split_reports"]:
                for cf in sr.get("clef_fixes", []):
                    conf.checks.append(f"page {sr['page']}: {cf['role'] or 'staff'} clef: {cf['reason']}"
                                       + (f" (pitches moved {cf['shift'] // 12:+d} octave)" if cf["shift"] else ""))
            for k, (sb, rp) in enumerate(zip(f["short"], f["repairs"])):
                pg = ok[k].index
                if sb.implicit:
                    conf.checks.append(f"page {pg}: pickup / short bars recognised (bars {', '.join(sb.implicit)})")
                n_rep += len(rp.repaired) if rp is not None else 0
            if n_rep:
                bars = sorted(b for b, ks in self.doubts.bars.items() if "repaired" in ks)
                conf.messages.append(f"In {n_rep} place(s) a voice did not add up to the bar and was corrected using the other voices"
                                     + (f" (bar{'s' if len(bars) != 1 else ''} " + ", ".join(map(str, bars)) + ", tinted on the score)." if bars else "."))
            return conf

        conf = build_conf(None)
        (self.outdir / "score.musicxml").write_bytes(xml)
        report = {"backend": backend, "cross_check": cross_check, "pages": [
            {"index": p.index, "engine": p.engine, "seconds": round(p.seconds, 1), "stats": p.stats, "error": p.error,
             "engine_timings": getattr(p, "engine_timings", None)} for p in pages], "lyrics": f["lyric_reports"],
            "layout": {"kind": lay.kind, "voices": [v.name for v in lay.voices], "names_from": lay.names_from,
                       "notes": lay.notes, "margin_text": f["ev"].raw_labels, "splits": f["split_reports"],
                       "short_bars": [sb.as_dict() for sb in f["short"]],
                       "rhythm_repairs": [r.as_dict() if r else None for r in f["repairs"]]},
            "confidence": {"level": conf.level, "messages": conf.messages},
            "stats": mx.stats(joined)}
        res = ScanResult(self.outdir, xml, report, conf, None, pages, lay, doubts=self.doubts.as_dict(), sources=self.sources)
        report["doubts"] = res.doubts
        res._rebuild = build_conf
        self._report = report
        self.write_report(res)
        return res

    def write_report(self, res: ScanResult) -> None:
        self._report["confidence"] = {"level": res.confidence.level, "messages": res.confidence.messages}
        (self.outdir / "report.json").write_text(json.dumps(self._report, indent=2, ensure_ascii=False))


def scan(path: Path, outdir: Path | None = None, backend: str = omr.DEFAULT_BACKEND, cross_check: str | None = None,
         read_lyrics: bool = True, langs: str = lyrics.DEFAULT_LANGS, dpi: int = 200, make_audio: bool = True,
         tempo_scale: float = 1.0, bpm: float | None = None, count_in: bool = True, include_piano: bool = True,
         render_tracks: bool = True, layout_hint: str = "auto", max_side: int = omr.MAX_SIDE,
         repair_rhythm: bool = True, partial: bool = False, vote: bool = False, reader: str | None = None, source: str = "image") -> ScanResult:
    """Blocking API: run ``scan_stream`` to the end (cross-check included) and optionally render server-side tracks."""
    result = None
    for ev in scan_stream(path, outdir, backend=backend, cross_check=cross_check, read_lyrics=read_lyrics, langs=langs,
                          dpi=dpi, layout_hint=layout_hint, max_side=max_side, repair_rhythm=repair_rhythm,
                          partial=partial, defer_cross_check=False, vote=vote, reader=reader, source=source):
        if ev.kind == "final":
            result = ev.result
    assert result is not None
    if render_tracks:
        result.manifest = tracks.make_tracks(result.musicxml, result.outdir, tempo_scale=tempo_scale, bpm=bpm,
                                             count_in=count_in, include_piano=include_piano, render_audio=make_audio)
    return result
