"""Lyric reader: OCR the text lines under voice staves and attach syllables to the notes of the MusicXML.

None of the strong open OMR engines output lyrics, so this is a separate pass over the page image:

 1. ``layout`` finds staves, groups them into systems and finds barlines (measure boundaries in the image).
 2. For each voice staff, the strip between the staff and the next staff is OCR'd with Tesseract
    (word boxes with x positions); words are grouped into text lines (= verses).
 3. Words are split into syllables: explicit hyphens in the OCR text, hyphen dashes detected in the image
    between words, and (only where a word spans several notes without a hyphen) Pyphen hyphenation.
 4. Each syllable goes to a measure by its x position (barline intervals); within a measure a monotonic
    assignment (dynamic programming) matches syllables to the part's notes by horizontal position
    (note x is estimated from the rhythmic position inside the measure).
 5. <lyric> elements are written into the MusicXML.

Everything that cannot be matched (measure-count disagreement between image and MusicXML, more syllables than
notes, unreadable text) is counted in the returned report, never silently dropped.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
import pyphen
import pytesseract
from lxml import etree

from . import layout

# Tesseract spawns one OpenMP thread per CPU per call; several calls in parallel then fight for the cores (one page took
# 461 s instead of 6 s). One thread per call; callers that run a single OCR at a time may override the variable.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

DEFAULT_LANGS = "deu+eng+fra"
PYPHEN_LANG = {"deu": "de_DE", "eng": "en_GB", "fra": "fr_FR", "fin": "fi_FI", "ita": "it_IT", "spa": "es"}
LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


class LyricError(RuntimeError):
    pass


@dataclass
class Syllable:
    text: str
    x: float
    syllabic: str = "single"  # single|begin|middle|end
    verse: int = 1
    conf: float = 0.0
    x0: float = 0.0
    x1: float = 0.0
    doubt: bool = False  # the scored gate shows the syllable but doubts it (probability below ``linescore`` doubt threshold): the UI tints it


@dataclass
class LyricReport:
    status: str = "ok"  # ok | skipped
    reason: str = ""
    systems: int = 0
    systems_with_lyrics: int = 0
    syllables_read: int = 0
    syllables_attached: int = 0
    overflow: int = 0  # syllables dropped because a measure had fewer notes
    measures_overflow: list = field(default_factory=list)
    image_measures: int = 0
    xml_measures: int = 0
    pyphen_splits: int = 0
    shared_from_neighbour: int = 0  # (system, part) pairs that took the lyric line of a neighbouring staff
    per_part: dict = field(default_factory=dict)  # part id/name -> syllables attached
    lines_read: int = 0  # printed lyric lines found (before the checks)
    lines_shown: int = 0  # lines that passed the checks and were attached
    lines_hidden: int = 0  # lines hidden because a check failed: never shown wrong
    syllables_doubtful: int = 0  # attached syllables of shown lines that the gate doubts (``Syllable.doubt``)
    doubtful: list = field(default_factory=list)  # [{"system", "verse", "text", "p"}] the doubted syllables of shown lines
    hidden_reasons: list = field(default_factory=list)  # [{"system", "part", "verse", "reason", "first_measure", "n_measures"}] (measure indexes 0-based, within the page)
    incomplete_systems: list = field(default_factory=list)  # [{"system", "staves_found", "staves_expected", "first_measure", "n_measures"}]
    languages: list = field(default_factory=list)  # language packs used for reading
    reader: str = ""  # "trained" (lyricreader, ONNX) or "tesseract" (fallback)
    reader_note: str = ""  # why the fallback is in use (the trained model failed to load); empty otherwise
    _shown_keys: set = field(default_factory=set, repr=False)  # (system, slot, verse) of the printed lines counted as shown
    _hidden_keys: set = field(default_factory=set, repr=False)

    def hide_shown(self, key: tuple) -> None:
        """A line counted as shown turns out not to fit a voice: it becomes hidden, once however many voices share it (the
        counts are of printed lines, never of copies per voice; they used to go negative)."""
        if key in self._hidden_keys:
            return
        self._hidden_keys.add(key)
        if key in self._shown_keys:
            self._shown_keys.discard(key)
            self.lines_shown -= 1
        self.lines_hidden += 1

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------- OCR


def is_numeric_token(raw: str) -> bool:
    """A verse number, page number, measure number, tune number ("1", "2.", "(18)", "8 7.8 8.4"): no letters, has digits."""
    return not LETTER.search(raw) and bool(re.search(r"\d", raw))


def has_digit(text: str) -> bool:
    """A syllable never contains a digit: such a token is a misread (an accented letter read as "8&")."""
    return bool(re.search(r"\d", text))


def strip_leading_number(raw: str) -> str:
    """"2The" / "1.Hail" -> "The" / "Hail": a verse number glued to the first word."""
    return re.sub(r"^\d+[.):]*(?=[^\W\d_])", "", raw, flags=re.UNICODE)


def _clean_word(t: str) -> str:
    t = t.replace("’", "'").replace("‘", "'").replace("`", "'")
    t = re.sub(r"^[^\w']+|[^\w']+$", "", t.replace("_", "-").replace("—", "-").replace("–", "-"), flags=re.UNICODE)
    return t


def _dash_between(binary_strip: np.ndarray, xa: float, xb: float, y0: int, y1: int, sp: float) -> bool:
    """Is there a short flat mark (a lyric hyphen) whose centre lies between x=xa and x=xb in rows y0..y1?

    Components are found over the whole text band first, so a dash is never cut by the search window.
    """
    reg = (binary_strip[y0:y1, :] > 0).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(reg, connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if 0.25 * sp <= w <= 1.3 * sp and h <= 0.45 * sp and w >= 1.8 * h and xa <= cen[i][0] <= xb:
            return True
    return False


def read_lines(gray: np.ndarray, staff: layout.Staff, y_limit: int, langs: str = DEFAULT_LANGS) -> list[list[dict]]:
    """OCR the strip below ``staff``; return text lines, each a list of syllable dicts left to right (single reading,
    no checks: the reader before the line checks; ``read_candidates`` is what the pipeline uses)."""
    return [c["syl"] for c in _strip_lines(gray, staff, y_limit, langs)]


def _strip_lines(gray: np.ndarray, staff: layout.Staff, y_limit: int, langs: str = DEFAULT_LANGS) -> list[dict]:
    sp = staff.space
    y0 = int(staff.bottom + 1.0 * sp)
    y1 = int(min(y_limit - 0.25 * sp, gray.shape[0]))
    if y1 - y0 < 1.2 * sp:
        return []
    x0, x1 = max(0, staff.x0 - 4), min(gray.shape[1], staff.x1 + 4)
    strip = gray[y0:y1, x0:x1]
    scale = max(1.0, 30.0 / sp)  # tesseract likes x-height of about 20 px
    big = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    try:
        d = pytesseract.image_to_data(big, lang=langs, config="--psm 6 -c preserve_interword_spaces=1",
                                      output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractError as e:
        raise LyricError(f"tesseract failed (languages {langs}; are the language packs installed?): {e}") from e
    bstrip = (cv2.threshold(cv2.GaussianBlur(strip, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1])
    words = []
    for i, t in enumerate(d["text"]):
        t = t.strip()
        conf = float(d["conf"][i])
        if not t or conf < 0:
            continue
        if is_numeric_token(t):
            continue  # verse / page / measure numbers are not syllables (and not connectors)
        t = strip_leading_number(t)
        if has_digit(t):
            continue
        w = {"raw": t, "line": (d["block_num"][i], d["par_num"][i], d["line_num"][i]),
             "x": d["left"][i] / scale + x0, "w": d["width"][i] / scale,
             "y": (d["top"][i] + d["height"][i] / 2) / scale + y0, "h": d["height"][i] / scale, "conf": conf}
        w["clean"] = _clean_word(t)
        words.append(w)
    keep = []
    for w in words:
        letters = len(LETTER.findall(w["raw"]))
        if letters == 0:
            keep.append(w)  # connector candidates ("-", "_") are kept for hyphen detection, text is empty
            continue
        if w["conf"] < 30 or letters < 0.6 * len(w["raw"]) - 1:
            continue
        if letters == 1 and len(w["clean"]) == 1 and w["conf"] < 80:
            continue
        if w["h"] > 3.2 * sp or w["h"] < 0.45 * sp:
            continue
        keep.append(w)
    # tesseract's own line segmentation (block, paragraph, line), ordered top to bottom
    by_line: dict[tuple, list[dict]] = {}
    for w in keep:
        by_line.setdefault(w["line"], []).append(w)
    lines = sorted(by_line.values(), key=lambda ln: np.mean([v["y"] for v in ln]))
    merged: list[list[dict]] = []
    for ln in lines:  # tesseract sometimes splits one printed line in two: merge lines on the same baseline
        if merged and abs(np.mean([v["y"] for v in merged[-1]]) - np.mean([v["y"] for v in ln])) < 0.6 * sp:
            merged[-1].extend(ln)
        else:
            merged.append(list(ln))
    lines = merged
    out = []
    for ln in lines:
        ln.sort(key=lambda w: w["x"])
        real = [w for w in ln if w["clean"]]
        if len(real) < 2 or np.mean([w["conf"] for w in real]) < 65:
            continue
        yc = float(np.mean([w["y"] for w in real]))
        ya, yb = int(yc - y0 - 0.5 * sp), int(yc - y0 + 0.9 * sp)
        syl = _line_to_syllables(ln, bstrip, x0, max(0, ya), max(1, yb), sp)
        for t in syl:
            t["y"] = yc
        if plausible_line(syl):
            out.append({"syl": syl, "yc": yc, "y0": y0, "x0": x0, "sp": sp, "strip": strip})
    return out


VOWEL = re.compile(r"[aeiouyàáâäæèéêëìíîïòóôöœùúûüÿ]", re.IGNORECASE)


def plausible_line(syl: list[dict]) -> bool:
    """Is this a line of words rather than noise read from music glyphs ("a a", "ur a a a")?

    Needs 3+ syllables, at most 40 % stray single letters (other than a, i, o) and 60 % of the longer ones with a vowel
    (a motet line may be one hyphenated word).
    Such lines used to take verse numbers and displace the real verses (line k of the strip = verse k).
    """
    if len(syl) < 3:
        return False
    texts = [s["text"] for s in syl]
    if max(len(t) for t in texts) <= 2 and not any(s["hyphen_after"] for s in syl):
        return False  # only tiny unhyphenated tokens: music glyphs, not words
    stray = sum(1 for w in texts if len(w) == 1 and w.lower() not in "aio")
    longer = [w for w in texts if len(w) >= 2]
    return stray <= 0.4 * len(texts) and bool(longer) and sum(bool(VOWEL.search(w)) for w in longer) >= 0.6 * len(longer)


def page_verses(reader: "PageReader", max_verses: int = 4) -> dict[str, list]:
    """Lyric lines of the page keyed ``s<slot>v<k>``: line k (top to bottom) under staff ``slot`` is verse k,
    one list entry per system ({"system", "syllables": [[text, hyphen_after], ...]}). This is the text the reader
    would attach; the lyric benchmark scores it against the printed words."""
    out: dict[str, list] = {}
    incomplete = getattr(reader, "incomplete_systems", set())
    for si, sysm in enumerate(reader.systems):
        if si in incomplete:
            continue
        for slot in range(len(sysm)):
            for k, ln in enumerate(reader.lines(si, slot)[:max_verses], start=1):
                if not ln:
                    continue
                out.setdefault(f"s{slot}v{k}", []).append(
                    {"system": si, "syllables": [[t["text"], bool(t["hyphen_after"])] for t in ln]})
    return out


def _line_to_syllables(ln: list[dict], bstrip: np.ndarray, x0: int, ya: int, yb: int, sp: float) -> list[dict]:
    """Words -> syllable dicts (text, x, hyphen_after), using OCR hyphens and dashes seen in the image."""
    syl: list[dict] = []
    pending_hyphen = False
    prev_word = None
    for w in ln:
        if not w["clean"]:
            if re.fullmatch(r"[-_—–.]+", w["raw"]) and syl:
                syl[-1]["hyphen_after"] = syl[-1]["hyphen_after"] or ("-" in w["raw"] or "—" in w["raw"] or "–" in w["raw"] or len(w["raw"]) == 1)
            continue
        if prev_word is not None and not syl[-1]["hyphen_after"]:
            gx0 = prev_word["x"] + prev_word["w"] - 0.8 * sp - x0
            gx1 = w["x"] + 1.3 * sp - x0
            if _dash_between(bstrip, gx0, gx1, ya, yb, sp) and gx1 - gx0 < 6 * sp:
                syl[-1]["hyphen_after"] = True
        parts = [p for p in re.split(r"-+", re.sub(r"(?<=\w)\.(?=\w)", "-", w["clean"])) if p]
        tot = sum(len(p) for p in parts) or 1
        cx = w["x"]
        for k, p in enumerate(parts):
            pw = w["w"] * len(p) / tot
            syl.append({"text": p, "x": cx + pw / 2, "w": pw, "conf": w["conf"], "hyphen_after": k < len(parts) - 1})
            cx += pw
        if re.search(r"[-_—–]$", w["raw"]) and parts:
            syl[-1]["hyphen_after"] = True
        prev_word = w
    return syl


# ----------------------------------------------------------------------------- line checks and hypotheses
#
# The printed lyric line is read several ways (language packs, page-segmentation modes, preprocessing; optionally a
# neural reader); each reading is a hypothesis. A line is shown only when the best hypothesis passes the checks:
#   - dictionary: the words (syllables joined across hyphens) are words of the line's language;
#   - hyphenation: every syllable has a vowel and the breaks agree with pyphen / vowel-nucleus rules (soft);
#   - music: the syllable count fits the notes under the line (one per note, minus tie continuations, minus slur
#     melismas); more syllables than notes is always a reading error;
#   - agreement: at least ``GATE.min_agree`` independent readings give the same syllables.
# Lines that fail are hidden, never shown wrong. ``decide_line`` is the single entry point; thresholds live in ``GATE``
# and were calibrated on the dev half of the lyric benchmark .

import shutil
import subprocess
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

LINE_LANGS = ("eng", "deu", "fra", "lat")  # the Tesseract packs of the fallback reader
GATE_LANGS = ("eng", "deu", "fra", "lat", "ita", "spa")  # languages the dictionary check knows (scorescan/data/wordlists)
WORDLIST_DIR = Path(__file__).resolve().parent / "data" / "wordlists"
VOWEL_RE = re.compile(r"[aeiouyàáâäæèéêëìíîïòóôöœùúûüÿ]", re.IGNORECASE)
ELIDED_PREFIX = re.compile(r"^(l|d|j|c|s|n|m|t|qu|jusqu|lorsqu|puisqu)'(?=\w)", re.IGNORECASE)


def norm_syl(t: str) -> str:
    """Letters only, lower case, sharp s as ss: the form syllables are compared in."""
    return "".join(LETTER.findall(t.lower().replace("ß", "ss")))


def _tessdata_dir() -> Path:
    prefix = os.environ.get("TESSDATA_PREFIX")
    cands = [Path(prefix)] if prefix else []
    cands += [Path(p) for p in ("/usr/share/tesseract-ocr/5/tessdata", "/usr/share/tesseract-ocr/4.00/tessdata",
                                "/usr/share/tessdata", "/usr/local/share/tessdata")]
    for c in cands:
        if (c / "eng.traineddata").exists():
            return c
    raise LyricError("tessdata directory not found (set TESSDATA_PREFIX; need eng, deu, fra, lat language packs)")


@lru_cache(maxsize=None)
def wordlist(lang: str) -> frozenset:
    """Lower-cased word list of a Tesseract language pack (extracted once from its word DAWG into the cache dir).

    Raises LyricError when the pack or the extraction tools (combine_tessdata, dawg2wordlist) are missing: a missing
    dictionary must not silently turn the dictionary check into a pass."""
    cache = Path(os.environ.get("SCORESCAN_CACHE", Path.home() / ".cache" / "scorescan")) / "wordlists"
    f = cache / f"{lang}.txt"
    if not f.exists():
        pack = _tessdata_dir() / f"{lang}.traineddata"
        if not pack.exists():
            raise LyricError(f"language pack {pack} missing: needed for the dictionary check of '{lang}'")
        if not (shutil.which("combine_tessdata") and shutil.which("dawg2wordlist")):
            raise LyricError("combine_tessdata / dawg2wordlist not found (package tesseract-ocr)")
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(["combine_tessdata", "-u", str(pack), f"{td}/{lang}."], capture_output=True, text=True)
            if r.returncode:
                raise LyricError(f"combine_tessdata failed for {pack}: {r.stderr[-300:]}")
            r = subprocess.run(["dawg2wordlist", f"{td}/{lang}.lstm-unicharset", f"{td}/{lang}.lstm-word-dawg", f"{td}/w.txt"],
                               capture_output=True, text=True)
            if r.returncode or not Path(f"{td}/w.txt").exists():
                raise LyricError(f"dawg2wordlist failed for {lang}: {r.stderr[-300:]}")
            words = {w.strip().lower() for w in Path(f"{td}/w.txt").read_text(encoding="utf8").split("\n")}
        words = {w for w in words if len(w) >= 3 or w in _SHORT_WORDS.get(lang, ())}
        f.write_text("\n".join(sorted(words)), encoding="utf8")
    return frozenset(f.read_text(encoding="utf8").split("\n"))


class WordSet:
    """A set of words kept as sorted 64-bit hashes (8 bytes a word instead of ~130 for a Python string: the six lists are 4.4 M words). A false positive
    needs a 64-bit collision: about 2e-13 per lookup."""

    def __init__(self, keys: np.ndarray):
        self.keys = keys

    @staticmethod
    def key(w: str) -> int:
        return int.from_bytes(hashlib.blake2b(w.encode("utf8"), digest_size=8).digest(), "little")

    def __contains__(self, w: str) -> bool:
        k = np.uint64(self.key(w))
        i = int(np.searchsorted(self.keys, k))
        return i < len(self.keys) and self.keys[i] == k

    def __len__(self) -> int:
        return len(self.keys)


def _wordset_cache(f: Path) -> Path:
    st = f.stat()
    base = Path(os.environ.get("SCORESCAN_CACHE", Path.home() / ".cache" / "scorescan")) / "wordlists"
    return base / f"{f.stem.split('.')[0]}-{st.st_size}-{int(st.st_mtime)}.keys.npy"


@lru_cache(maxsize=None)
def dictionary(lang: str) -> WordSet:
    """Words of ``lang`` for the show/hide check: Hunspell / SCOWL / Wiktionary lists kept in the repository (``scorescan/data/wordlists``, built by
    ``lyricreader.wordlists``, licences in LICENSES.md), archaic and church forms included. The first use of a list hashes it (~1 s per million words) and
    caches the hashes next to the Tesseract word lists in the cache dir; later runs map that file. Raises when the list is missing: a missing dictionary
    must not turn the check into a pass."""
    import gzip
    f = WORDLIST_DIR / f"{lang}.txt.gz"
    if not f.exists():
        raise LyricError(f"dictionary {f} missing (python -m lyricreader.wordlists build)")
    cache = _wordset_cache(f)
    if cache.exists():
        try:
            return WordSet(np.load(cache, mmap_mode="r"))
        except (OSError, ValueError):
            pass  # a damaged cache file is rebuilt below
    with gzip.open(f, "rt", encoding="utf8") as fh:
        words = fh.read().split("\n")
    keys = np.unique(np.fromiter((WordSet.key(w) for w in words if w), dtype=np.uint64, count=sum(1 for w in words if w)))
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, keys)
        tmp.replace(cache)
    except OSError:
        pass  # a read-only cache dir only costs the hashing on the next start
    return WordSet(keys)


_SHORT_WORDS = {
    "eng": {"a", "i", "o", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it", "me", "my", "no", "of", "oh",
            "on", "or", "so", "to", "up", "us", "we", "ye", "am"},
    "deu": {"o", "ah", "an", "am", "da", "du", "er", "es", "ia", "im", "in", "ja", "so", "um", "zu", "ob", "wo", "ihr", "ich"},
    "fra": {"à", "a", "au", "ce", "de", "du", "en", "et", "il", "je", "la", "le", "ma", "me", "mi", "ne", "ô", "on", "ou", "où", "se", "si", "sa", "ta", "te", "tu", "un", "y", "ai", "eu", "ni"},
    "lat": {"a", "o", "e", "ad", "et", "in", "ab", "ex", "de", "me", "te", "se", "ut", "sed", "est", "es", "ei", "qui", "cum", "non", "sum"},
}


def word_letters(w: str) -> str:
    return "".join(LETTER.findall(w.lower()))


def word_known(word: str, lang: str) -> bool:
    """Is ``word`` a word of ``lang``? Handles elision ("l'heure", "ne'er" via the part lists), German compounds
    (two known parts of 3+ letters), Latin enclitics (-que, -ne, -ve) and a trailing apostrophe-s."""
    wl = dictionary(lang)
    w = word.lower().replace("’", "'").strip("'")
    if not w:
        return False
    if w in wl or w.replace("ß", "ss") in wl:
        return True
    m = ELIDED_PREFIX.match(w)
    if m and word_known(w[m.end():], lang):
        return True
    if "'" in w:
        parts = [p for p in w.split("'") if p]
        if len(parts) > 1 and all(len(word_letters(p)) <= 1 or p in wl for p in parts):
            return True
        if lang == "eng" and w.rstrip("s'").rstrip("'") in wl:
            return True
        w = w.replace("'", "")
        if w in wl:
            return True
        if lang == "eng" and w in ("oer", "neer", "eer", "heav'n", "heavn", "evn", "ev'n"):
            return True
    if lang == "lat":
        for suf in ("que", "ne", "ve"):
            if w.endswith(suf) and len(w) > len(suf) + 2 and w[:-len(suf)] in wl:
                return True
    if lang == "deu" and len(w) >= 7:
        for i in range(3, len(w) - 2):
            a, b = w[:i], w[i:]
            if (a in wl or a.rstrip("s") in wl or a.rstrip("e") in wl) and b in wl:
                return True
    if lang == "deu" and len(w) >= 6 and w.endswith(("lein", "chen")) and w[:-4] in wl:
        return True
    if "-" in w:  # printed compound ("dormez-vous", "Homme-Dieu"): every part is a word
        return all(word_known(p, lang) for p in w.split("-") if p)
    return False


def group_words(sylls: list[tuple[str, bool]]) -> list[list[str]]:
    """[(text, hyphen_after)] -> words as lists of syllable texts (a word ends at the first syllable without hyphen)."""
    out, cur = [], []
    for t, h in sylls:
        if norm_syl(t):
            cur.append(t)
        if not h and cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


@lru_cache(maxsize=None)
def _pyphen(lang: str):
    code = PYPHEN_LANG.get(lang)
    return pyphen.Pyphen(lang=code, left=1, right=1) if code else None


def hyphenation_agreement(words: list[list[str]], lang: str) -> float:
    """Share of the breaks inside the hyphenated words that pyphen's patterns for ``lang`` also allow (1.0 when there are
    no breaks, and for Latin, which has no pyphen patterns: there the vowel rule in ``syllables_ok`` is the check)."""
    py = _pyphen(lang)
    breaks = ok = 0
    for w in words:
        if len(w) < 2:
            continue
        flat = "".join(w)
        allowed = set(py.positions(flat)) if py else None
        pos = 0
        for part in w[:-1]:
            pos += len(part)
            breaks += 1
            if allowed is None or pos in allowed:
                ok += 1
    return ok / breaks if breaks else 1.0


def syllables_ok(sylls: list[tuple[str, bool]]) -> float:
    """Share of syllables that can be a syllable: a vowel inside (or a lone consonant-only word like "St", counted bad)."""
    texts = [t for t, _ in sylls if norm_syl(t)]
    if not texts:
        return 0.0
    return sum(bool(VOWEL_RE.search(t)) for t in texts) / len(texts)


@dataclass
class Hyp:
    """One reading of one printed lyric line."""
    syl: list  # [(text, hyphen_after)]
    source: str = ""
    lang: str = ""
    conf: float = 0.0
    pos: list = field(default_factory=list)  # per syllable: (x centre, width) in the coordinates of the reading
    text_only: bool = False  # the reader gives words but no hyphens (neural readers): counts as agreement on words only
    minp: float = 1.0  # trained reader: probability of its least certain character (1.0 = not measured)
    margins: list = field(default_factory=list)  # trained reader: per syllable, its least certain character's decisive-frame margin (top-1 minus top-2 probability)
    leaks: list = field(default_factory=list)  # trained reader: per syllable, the largest letter mass on blank-winning frames of its span (a letter may be missing)
    margins_raw: list = field(default_factory=list)  # trained reader: per syllable, the smallest margin over all frames of its characters (boundary frames included)

    def key(self) -> tuple:
        return tuple(norm_syl(t) for t, _ in self.syl if norm_syl(t))

    def hy_key(self) -> tuple:
        return tuple((norm_syl(t), bool(h)) for t, h in self.syl if norm_syl(t))


@dataclass
class Gate:
    """Thresholds of the show/hide decision. Defaults = the gate chosen on the dev texts of the lyric benchmark
    ."""
    min_known: float = 1.0      # share of words (3+ letters) found in the dictionary of the line's language
    min_vowel_ok: float = 1.0   # share of syllables that contain a vowel
    min_hyphen: float = 0.8     # share of breaks that agree with pyphen (Latin: no patterns, always agrees)
    min_agree: int = 3          # readings (language packs / variants) with the same normalised syllables
    budget_slack: float = 0.0   # a line may have this share fewer syllables than notes that need one (0 = exact fit)
    min_syllables: int = 3
    min_conf: float = 0.0       # trained reader: geometric-mean character probability x 100 of the chosen reading (0 = not used)
    min_minp: float = 0.0       # trained reader: probability of the least certain character of the chosen reading (0 = not used)


GATE = Gate()
# The trained reader has no Gate: ``decide_line`` scores its lines (``scorescan/linescore.py``, coefficients in ``data/linescore.json`` fitted on dev by
# the lyric benchmark's gate fit). ``Gate`` is the threshold gate of the Tesseract reader and of explicit ``gate=`` arguments.
# Same checks, but a line may have up to 20 % fewer syllables than the notes that need one (slurs the OMR did not see):
# more lines shown, lower shown accuracy; the benchmark reports both.
GATE_TOLERANT = Gate(budget_slack=0.2)


_FEATURES: dict = {}
_REPAIRED: dict = {}


def line_features(h: Hyp, lang_pool=GATE_LANGS) -> dict:
    """Dictionary / vowel / hyphenation features of a reading in the best language of ``lang_pool`` (a single language
    forces it). Memoised: the benchmark re-scores the same readings under many gates."""
    key = (tuple(h.syl), h.lang, tuple(lang_pool))
    if key not in _FEATURES:
        _FEATURES[key] = _line_features(h, lang_pool)
    return dict(_FEATURES[key])


def _line_features(h: Hyp, lang_pool=GATE_LANGS) -> dict:
    words = group_words(h.syl)
    long_words = [w for w in words if len(word_letters("".join(w))) >= 3] or words
    best_lang, best = "", -1.0
    for lg in lang_pool:
        k = sum(word_known("".join(w), lg) for w in long_words) / max(1, len(long_words))
        if k > best + 1e-9 or (abs(k - best) < 1e-9 and lg == h.lang):
            best_lang, best = lg, k
    return {"lang": best_lang, "known": best, "vowel_ok": syllables_ok(h.syl),
            "hyphen": hyphenation_agreement(words, best_lang), "n_syl": len(h.key()), "words": len(words),
            "unknown": ["".join(w) for w in long_words if not word_known("".join(w), best_lang)]}


def fits_budget(n_syl: int, n_attach: int | None, n_min: int | None, slack: float) -> bool | None:
    """Do ``n_syl`` syllables fit the notes? At most one per note that can carry one (``n_attach``: notes minus tie
    continuations); at least the notes that must carry one (``n_min``: minus slur melismas), less ``slack``."""
    if n_attach is None:
        return None
    if n_syl > n_attach:
        return False
    return n_min is None or n_syl >= int(n_min * (1.0 - slack))


@dataclass
class Decision:
    shown: bool
    hyp: Hyp | None
    reason: str = ""
    features: dict = field(default_factory=dict)
    agree: int = 0
    p_syl: list = field(default_factory=list)   # scored gate: probability that each syllable of ``hyp`` is right
    doubt: list = field(default_factory=list)   # scored gate: per syllable, below the doubt threshold (shown tinted)


def edits1(w: str, alphabet: str):
    splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    for a, b in splits:
        if b:
            yield a + b[1:]
            for c in alphabet:
                yield a + c + b[1:]
        for c in alphabet:
            yield a + c + b


CONFUSABLE = [("q", "g"), ("c", "e"), ("l", "i"), ("i", "j"), ("n", "u"), ("h", "b"), ("o", "a"), ("o", "c"), ("f", "t"),
              ("t", "l"), ("a", "n"), ("s", "e"), ("v", "y"), ("k", "h"), ("ß", "r"), ("ß", "b"), ("t", "i"), ("l", "t")]
CONF_PAIRS = {frozenset(p) for p in CONFUSABLE if len(p[0]) == 1 and len(p[1]) == 1}


def _word_spans(syl: list) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(syl):
        j = i
        while j < len(syl) - 1 and syl[j][1]:
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def _carry_margins(h: Hyp, new_syl: list) -> tuple[list, list, list]:
    """Margins / leaks of ``h`` for the syllables of a repaired reading: unchanged syllables keep theirs, a syllable the repair wrote has margin 0
    (the reader did not read it: it is as doubtful as a syllable can be)."""
    if len(h.margins) != len(h.syl):
        return [], [], []
    import difflib
    old = [norm_syl(t) for t, _ in h.syl]
    new = [norm_syl(t) for t, _ in new_syl]
    marg, leaks, raw = [0.0] * len(new), [1.0] * len(new), [0.0] * len(new)
    for tag, i0, i1, j0, j1 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            marg[j0:j1] = h.margins[i0:i1]
            leaks[j0:j1] = h.leaks[i0:i1]
            raw[j0:j1] = h.margins_raw[i0:i1]
    return marg, leaks, raw


def repair_hyp(h: Hyp, lang: str) -> Hyp:
    """Dictionary repairs of one reading (never applied to a word that is already known):
      - a one-letter misread (same length, syllable boundaries kept) becomes the one dictionary word one substitution away;
        with several, only a visually confusable pair (q/g, c/e, l/i ...) counts, and only if it picks exactly one word;
      - two words merged by the OCR ("Praiseand", "himnow") are split where both halves are dictionary words
        (parts of 2+ letters, the split with the longer shorter part; a single-syllable word only)."""
    if not lang:
        return h
    syl = [list(s) for s in h.syl]
    pos = list(h.pos) if len(h.pos) == len(h.syl) else None
    alpha = "abcdefghijklmnopqrstuvwxyz" + {"deu": "äöüß", "fra": "àâçéèêëîïôùûœ", "lat": "æœ", "eng": ""}.get(lang, "")
    changed = False
    spans = _word_spans(syl)
    new_syl, new_pos = [], []
    for i, j in spans:
        word = "".join(syl[k][0] for k in range(i, j + 1))
        core = word_letters(word)
        done = False
        if len(core) >= 4 and not word_known(word, lang) and len(word) == len(core):
            low = word.lower()
            cands = []
            for p in range(len(low)):
                for c in alpha:
                    if c != low[p]:
                        w2 = low[:p] + c + low[p + 1:]
                        if word_known(w2, lang):
                            cands.append((p, low[p], c, w2))
            pick = None
            conf = [c for c in cands if frozenset((c[1], c[2])) in CONF_PAIRS]  # only substitutions OCR really makes
            if len(conf) == 1:
                pick = conf[0][3]
            if pick is None and i == j and len(core) >= 6:  # merged words
                best = None
                for cut in range(2, len(low) - 1):
                    a_, b_ = low[:cut], low[cut:]
                    if word_known(a_, lang) and word_known(b_, lang):
                        key = (min(len(a_), len(b_)), cut)
                        if best is None or key > best[0]:
                            best = (key, cut)
                if best:
                    cut = best[1]
                    t = syl[i][0]
                    x, w = pos[i] if pos else (0.0, 0.0)
                    wa = w * cut / len(t)
                    new_syl += [[t[:cut], False], [t[cut:], bool(syl[i][1])]]
                    if pos:
                        new_pos += [(x - w / 2 + wa / 2, wa), (x - w / 2 + wa + (w - wa) / 2, w - wa)]
                    changed = done = True
            elif pick is not None:
                off = 0
                for k in range(i, j + 1):
                    L_ = len(syl[k][0])
                    old = syl[k][0]
                    syl[k][0] = "".join(n.upper() if o.isupper() else n for o, n in zip(old, pick[off:off + L_]))
                    off += L_
                changed = True
        if not done:
            for k in range(i, j + 1):
                new_syl.append(syl[k])
                if pos:
                    new_pos.append(pos[k])
    if not changed:
        return h
    marg, leaks, raw = _carry_margins(h, [tuple(s) for s in new_syl])
    return Hyp([tuple(s) for s in new_syl], h.source + "+repair", h.lang, h.conf, new_pos if pos else [], h.text_only, h.minp, marg, leaks, raw)


def available_pool() -> tuple:
    """Languages a line can be checked in (every dictionary shipped in the repository)."""
    return tuple(lg for lg in GATE_LANGS if (WORDLIST_DIR / f"{lg}.txt.gz").exists())


def word_key(syl) -> tuple:
    return tuple(norm_syl("".join(w)) for w in group_words([(t, bool(h)) for t, h in syl]) if norm_syl("".join(w)))


def latin_breaks(word: str) -> set:
    """Break positions of a word by vowel nuclei (diphthongs ae, oe, au stay together; "qu" is a consonant; one
    consonant goes to the next syllable, of two the first stays)."""
    w = word.lower()
    nuc = [(m.start(), m.end()) for m in re.finditer(r"ae|oe|au|[aeiouyæœ]", w)
           if not (w[m.start()] == "u" and m.start() > 0 and w[m.start() - 1] == "q")]
    out = set()
    for (a0, a1), (b0, b1) in zip(nuc, nuc[1:]):
        gap = b0 - a1
        out.add(a1 if gap <= 1 else a1 + 1)
    return out


def split_candidates(word: str, lang: str) -> list:
    """Break positions two independent rules agree on (pyphen patterns of the language and the vowel-nucleus rule);
    Latin has no pyphen patterns, so the vowel rule alone. Used only to place missing hyphens when the notes demand it."""
    vow = latin_breaks(word)
    py = _pyphen(lang)
    if py is None:
        return sorted(vow)
    return sorted(vow & set(py.positions(word)))


def resplit_to_notes(h: Hyp, lang: str, n_min: int, n_attach: int | None) -> Hyp:
    """The music says more syllables than were read (unhyphenated words that span several notes): split the known
    unhyphenated words at the breaks both rules allow, but only when that gives exactly the number of syllables the
    notes need (one solution), never by guessing which words to split."""
    n = len(h.key())
    need = n_min - n
    if need <= 0 or not lang:
        return h
    spans = _word_spans([list(s) for s in h.syl])
    cand = []
    for i, j in spans:
        if i == j and word_known(h.syl[i][0], lang):
            br = split_candidates(h.syl[i][0], lang)
            if br:
                cand.append((i, br))
    total = sum(len(b) for _, b in cand)
    if total != need:
        return h
    syl, pos, marg, leaks, raw = [], [], [], [], []
    cmap = dict(cand)
    has_m = len(h.margins) == len(h.syl)
    for k, (t, hy) in enumerate(h.syl):
        x, w = h.pos[k] if len(h.pos) == len(h.syl) else (0.0, 0.0)
        n0 = len(syl)
        if k in cmap:
            cuts = [0] + cmap[k] + [len(t)]
            for q, (a, b) in enumerate(zip(cuts, cuts[1:])):
                syl.append((t[a:b], True if q < len(cuts) - 2 else hy))
                wq = w * (b - a) / len(t)
                pos.append((x - w / 2 + w * (a + b) / 2 / len(t), wq))
        else:
            syl.append((t, hy))
            pos.append((x, w))
        if has_m:  # the pieces of a split syllable inherit its margin
            marg += [h.margins[k]] * (len(syl) - n0)
            leaks += [h.leaks[k]] * (len(syl) - n0)
            raw += [h.margins_raw[k]] * (len(syl) - n0)
    return Hyp(syl, h.source + "+resplit", h.lang, h.conf, pos if h.pos else [], h.text_only, h.minp, marg, leaks, raw)


def _vote_hyphens(best: Hyp, same: list[Hyp]) -> Hyp:
    """Hyphen flag after each syllable = majority of the readings with the same syllables (ties: the winner's own)."""
    if len(same) < 3:
        return best
    kept = [i for i, (t, _) in enumerate(best.syl) if norm_syl(t)]
    votes = []
    for h in same:
        flags = [bool(f) for t, f in h.syl if norm_syl(t)]
        votes.append(flags)
    syl = list(best.syl)
    for n_, i in enumerate(kept):
        yes = sum(v[n_] for v in votes)
        if yes * 2 != len(votes):
            syl[i] = (syl[i][0], yes * 2 > len(votes))
    return Hyp(syl, best.source, best.lang, best.conf, best.pos, best.text_only, best.minp, best.margins, best.leaks, best.margins_raw)


@dataclass
class Selection:
    """The reading chosen among the views of a line, before any show/hide rule: what the rules and the line score are computed from."""
    best: Hyp
    hyps: list          # all readings after repair / resplit
    features: dict      # dictionary / vowel / hyphen features of ``best`` (+ "fit")
    agree: int
    lang: str


def select_reading(hyps: list[Hyp], n_attach: int | None = None, n_min: int | None = None, slack: float = 0.0, repair: bool = True) -> Selection | None:
    """Pick the best reading of a line: score of a reading = (readings that agree with it, dictionary share, music fit, hyphen agreement, OCR confidence).
    A reader without hyphens (neural, ``text_only``) confirms the words of another reading and never wins against one; alone it is the reading."""
    hyps = [h for h in hyps if h.key()]
    if not hyps:
        return None
    # the language of the line is voted by all its readings (a reading from one pack may be right only in another's
    # alphabet: "Frére" is not a French word, "Frère" is)
    vote = {lg: sum(line_features(h, (lg,))["known"] for h in hyps) for lg in available_pool()}
    line_lang = max(vote, key=lambda lg: (vote[lg], lg == hyps[0].lang))
    if repair:
        fixed = []
        for h in hyps:
            lg = line_lang
            rk = (tuple(h.syl), lg)
            if rk not in _REPAIRED:  # whether a repair applies depends only on the syllables; positions are per reading
                _REPAIRED[rk] = bool(lg) and repair_hyp(h, lg) is not h
            fixed.append(repair_hyp(h, lg) if _REPAIRED[rk] else h)
        hyps = fixed
    if n_min is not None:
        hyps = [resplit_to_notes(h, line_lang, n_min, n_attach) for h in hyps]
    counts = Counter(h.key() for h in hyps if not h.text_only)
    best, best_s, best_f = None, None, None
    contenders = [h for h in hyps if not h.text_only] or hyps
    for h in contenders:
        f = line_features(h, (line_lang,))
        fit = fits_budget(f["n_syl"], n_attach, n_min, slack)
        s = (counts[h.key()] + sum(1 for o in hyps if o.text_only and word_key(o.syl) == word_key(h.syl)), f["known"],
             fit is not False, f["hyphen"], h.conf)
        if best_s is None or s > best_s:
            best, best_s, best_f = h, s, f
    best = _vote_hyphens(best, [h for h in hyps if h.key() == best.key()])
    best_f["fit"] = fits_budget(best_f["n_syl"], n_attach, n_min, slack)
    agree = counts[best.key()] + sum(1 for o in hyps if o.text_only and word_key(o.syl) == word_key(best.syl))
    return Selection(best, hyps, best_f, agree, line_lang)


def decide_line(hyps: list[Hyp], n_attach: int | None = None, n_min: int | None = None, gate: Gate | None = None,
                repair: bool = True) -> Decision:
    """Pick the best reading of a line and decide whether to show it.

    Trained reader (sources ``crnn-*``, no explicit ``gate``): the line is shown when its score (``linescore``: margins, agreement of the views, dictionary,
    ...) reaches the threshold fitted on the development lines, and the syllables below the doubt threshold are returned in ``Decision.doubt``.
    Otherwise (Tesseract readings, or an explicit ``Gate``): shown only if the winner has enough syllables, a vowel in every syllable, all long words in
    the dictionary of one language, a syllable count that fits the notes (when the notes are given), and agreement of ``min_agree`` readings.
    The reason of a hidden line is returned, so a report can say why (never silently)."""
    hyps = [h for h in hyps if h.key()]
    if not hyps:
        return Decision(False, None, "no text read")
    neural = gate is None and hyps[0].source.startswith("crnn")
    if neural:  # the score is fitted on the trained reader's views; another reader's words are not a view (no margins, no hyphens)
        hyps = [h for h in hyps if h.source.startswith("crnn")]
    g = gate or GATE
    if neural:
        seg = [h for h in hyps if SEG_SOURCE in h.source]
        if seg and len(seg) < len(hyps):  # a crop with wide gaps was also read in segments: a rescue for a line the whole-crop reading cannot show
            whole = [h for h in hyps if SEG_SOURCE not in h.source]
            dw = decide_line(whole, n_attach, n_min, None, repair)
            if dw.shown:  # a shown whole-line reading is never replaced (the segment readings are the second chance, and the best-of-two score is optimistic)
                return dw
            ds = decide_line(seg, n_attach, n_min, None, repair)
            return ds if ds.shown and ds.features.get("p_line", -1.0) > dw.features.get("p_line", -1.0) else dw
    sel = select_reading(hyps, n_attach, n_min, g.budget_slack if not neural else NEURAL_SLACK, repair)
    best, f, agree = sel.best, sel.features, sel.agree
    if neural:
        return _decide_scored(sel)
    why = None
    if f["n_syl"] < g.min_syllables:
        why = f"only {f['n_syl']} syllables"
    elif f["vowel_ok"] < g.min_vowel_ok:
        why = "a syllable without a vowel"
    elif f["known"] < g.min_known:
        why = f"words not in the {f['lang']} dictionary: {f['unknown'][:4]}"
    elif f["hyphen"] < g.min_hyphen:
        why = "hyphenation disagrees with the language patterns"
    elif f["fit"] is False:
        why = f"{f['n_syl']} syllables do not fit the notes ({n_min}..{n_attach})"
    elif agree < g.min_agree:
        why = f"only {agree} reading(s) agree"
    elif best.conf < g.min_conf:
        why = f"reader confidence {best.conf:.0f} < {g.min_conf:.0f}"
    elif best.minp < g.min_minp:
        why = f"least certain character {best.minp:.2f} < {g.min_minp:.2f}"
    return Decision(why is None, best, why or "", f, agree)


SEG_SOURCE = "crnn-seg-"  # sources of the readings joined from the segments of a wide-gap line (lyricreader.segments)
NEURAL_SLACK = 0.2  # the music check of the scored gate: a line may have this share fewer syllables than the notes that need one (melismas the OMR missed)
MIN_SYLLABLES_NEURAL = 3


def _decide_scored(sel: Selection) -> Decision:
    """The scored gate: hard checks first (too few syllables, a syllable that cannot be one, syllable count against the notes), then the line score."""
    from . import linescore
    coef = linescore.load_coefficients()
    f, best = sel.features, sel.best
    if f["n_syl"] < MIN_SYLLABLES_NEURAL:
        return Decision(False, best, f"only {f['n_syl']} syllables", f, sel.agree)
    if f["fit"] is False:
        return Decision(False, best, f"{f['n_syl']} syllables do not fit the notes", f, sel.agree)
    p_line, p_syl = linescore.score_line(best, sel.hyps, f, coef)
    f["p_line"] = p_line
    doubt = [bool(p < coef["doubt"]) for p in p_syl]
    if p_line < coef["threshold"]:
        why = f"line score {p_line:.2f} < {coef['threshold']:.2f}"
        if f["unknown"]:
            why += f" (words not in the {f['lang']} dictionary: {f['unknown'][:3]})"
        elif any(doubt):
            why += " (doubtful syllables)"
        return Decision(False, best, why, f, sel.agree, p_syl=[float(x) for x in p_syl], doubt=doubt)
    return Decision(True, best, "", f, sel.agree, p_syl=[float(x) for x in p_syl], doubt=doubt)


# ----------------------------------------------------------------------------- reading one line (hypotheses)

OCR_SOURCES = ("tess",)  # extra readers (neural) register here: name -> callable(gray_line, sp) -> list[Hyp]
EXTRA_READERS: dict = {}


def _tess_words(img: np.ndarray, lang: str, psm: int, scale: float, x0: float = 0.0, y0: float = 0.0, timeout: int = 20):
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else img
    try:
        d = pytesseract.image_to_data(big, lang=lang, config=f"--psm {psm} -c preserve_interword_spaces=1",
                                      output_type=pytesseract.Output.DICT, timeout=timeout)
    except pytesseract.TesseractError as e:
        raise LyricError(f"tesseract failed (language {lang}, psm {psm}; are the language packs installed?): {e}") from e
    words = []
    for i, t in enumerate(d["text"]):
        t = t.strip()
        conf = float(d["conf"][i])
        if not t or conf < 0 or is_numeric_token(t):
            continue
        t = strip_leading_number(t)
        if has_digit(t):
            continue
        words.append({"raw": t, "line": 0, "clean": _clean_word(t), "conf": conf,
                      "x": d["left"][i] / scale + x0, "w": d["width"][i] / scale,
                      "y": (d["top"][i] + d["height"][i] / 2) / scale + y0, "h": d["height"][i] / scale})
    return sorted(words, key=lambda w: w["x"])


def hyp_from_words(words: list[dict], gray_line: np.ndarray, sp: float, source: str, lang: str, x_off: float = 0.0) -> Hyp | None:
    """Words in the coordinates of ``gray_line`` -> a hypothesis whose positions are shifted by ``x_off`` (page coordinates)."""
    if not any(w["clean"] for w in words):
        return None
    b = cv2.threshold(cv2.GaussianBlur(gray_line, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    syl = _line_to_syllables(words, b, 0, 0, b.shape[0], sp)
    syl = [s for s in syl if LETTER.search(s["text"]) and not has_digit(s["text"])]
    if not syl:
        return None
    conf = float(np.mean([s["conf"] for s in syl]))
    return Hyp([(s["text"], bool(s["hyphen_after"])) for s in syl], source, lang, conf, [(s["x"] + x_off, s["w"]) for s in syl])


def available_langs(want=LINE_LANGS) -> tuple:
    """Language packs of ``want`` that are installed. eng, deu and fra are required (LyricError); a missing Latin pack
    only removes Latin from the languages a line can be read in (``available_langs`` is reported by the callers)."""
    d = _tessdata_dir()
    have = tuple(lg for lg in want if (d / f"{lg}.traineddata").exists())
    for need in ("eng", "deu", "fra"):
        if need not in have:
            raise LyricError(f"tesseract language pack '{need}' not installed in {d}")
    return have


def tess_hypotheses(gray_line: np.ndarray, sp: float, langs=None, x0: float = 0.0, y0: float = 0.0, stage: int = 0,
                    have: list | None = None) -> list[Hyp]:
    """Tesseract readings of one line crop. Stage 1: each language pack alone (the mixed deu+eng+fra model confuses
    languages). Stage 2 (only when the first readings did not pass): in the two best packs another segmentation mode,
    a second scale and a binarised copy, plus a background-flattened copy for scans and photos. stage 0 = both."""
    langs = langs or available_langs()
    scale = max(1.0, 34.0 / max(sp, 1.0))
    pad = cv2.copyMakeBorder(gray_line, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=int(np.median(gray_line)))
    out: list[Hyp] = []

    def run(lang, psm, sc, tag, img=pad):
        h = hyp_from_words(_tess_words(img, lang, psm, sc), pad, sp, f"tess-{lang}-{tag}", lang, x_off=x0 - 12)
        if h:
            out.append(h)
        return h

    firsts = []
    if stage in (0, 1):
        firsts = [(lg, run(lg, 7, scale, "p7")) for lg in langs]
    if stage in (0, 2):
        pool = list(have or []) + [h for _, h in firsts if h]
        score = {}
        for h in pool:
            if h.lang:
                score[h.lang] = max(score.get(h.lang, -1.0), line_features(h)["known"])
        ranked = sorted(langs, key=lambda lg: -score.get(lg, -1.0))
        flat = flatten_background(pad)
        for lg in ranked[:2]:
            run(lg, 13, scale, "p13")
            run(lg, 7, scale * 1.4, "p7x")
            run(lg, 7, scale, "p7b", cv2.threshold(cv2.GaussianBlur(pad, (3, 3), 0), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1])
            run(lg, 7, scale, "p7f", flat)
    return out


def flatten_background(gray: np.ndarray) -> np.ndarray:
    """Divide by a large-kernel background estimate (removes shading and shadows of photos), stretch to 0..255."""
    k = max(15, (gray.shape[0] // 2) | 1)
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((3, 3), np.uint8)), k if k % 2 else k + 1)
    flat = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)


def _more_readings_cannot_help(reason: str) -> bool:
    """A hidden line whose reason is about its own syllables (too few, no vowel, does not fit the notes) is not changed by another reading of the same text."""
    return reason.startswith(("only", "a syllable without", "no text")) and "reading(s) agree" not in reason or "do not fit the notes" in reason


@dataclass
class LineRead:
    """One printed lyric line of a strip: its readings (hypotheses) and a way to get more of them if the first are not enough."""
    y: float
    hyps: list
    sp: float
    gray: np.ndarray
    x0: float
    y0: float
    extended: bool = False
    deferred: bool = False  # hidden on the first readings and the second stage not run yet (extend=False)
    trained: bool = False  # the first readings are the trained reader's views: its second stage is Tesseract as one more reading (words only)

    def decide(self, n_attach=None, n_min=None, gate: Gate | None = None, extend: bool = True) -> Decision:
        """Show or hide.  A line the first readings do not pass gets a second stage of readings (more Tesseract runs, about
        0.4 s a line) unless ``extend`` is False, which leaves them for later: the page is then playable earlier and
        ``deferred`` says that a second pass can still show lines."""
        dec = decide_line(self.hyps, n_attach, n_min, gate)
        self.deferred = False
        if self.trained and gate is None:
            return dec  # the scored gate has all it can use (the views, their margins, the dictionary): a second Tesseract reading changes nothing
        if self.trained and not dec.shown and _more_readings_cannot_help(dec.reason):
            return dec
        if not dec.shown and not self.extended and not extend:
            self.deferred = True
        if not dec.shown and not self.extended and extend and self.trained:
            # an explicit ``gate`` was given: Tesseract (one reading per language pack) confirms the trained reader's words (text_only)
            self.extended = True
            try:
                extra = tess_hypotheses(self.gray, self.sp, x0=self.x0, y0=self.y0, stage=1)
            except LyricError as e:  # Tesseract crashes on some very wide crops (SIGFPE): the line stays hidden, and says why
                import warnings
                warnings.warn(f"second stage of a lyric line failed, line stays hidden: {e}", RuntimeWarning, stacklevel=2)
                return Decision(False, dec.hyp, f"second stage failed: {e}", dec.features, dec.agree)
            for h in extra:
                h.text_only = True
            self.hyps = self.hyps + extra
            dec = decide_line(self.hyps, n_attach, n_min, gate)
        elif not dec.shown and not self.extended and extend:
            self.extended = True
            self.hyps = self.hyps + tess_hypotheses(self.gray, self.sp, x0=self.x0, y0=self.y0, stage=2, have=self.hyps)
            for name, fn in EXTRA_READERS.items():
                self.hyps += fn(self.gray, self.sp, self.x0, self.y0)
            dec = decide_line(self.hyps, n_attach, n_min, gate)
        return dec


# ----------------------------------------------------------------------------- the trained reader (lyricreader) and its fallback

_TRAINED: dict = {"state": None, "reader": None, "error": ""}
READER_ENV = "SCORESCAN_LYRIC_READER"  # "tesseract" = use Tesseract on purpose (benchmarks); anything else = trained model, Tesseract only if it fails to load


def trained_reader():
    """The ONNX line recogniser, loaded once. None when it cannot be loaded (the reason is in ``reader_status()``, a warning is issued once):
    Tesseract is then the reader. Setting ``SCORESCAN_LYRIC_READER=tesseract`` selects Tesseract without a warning."""
    if _TRAINED["state"] is None:
        if os.environ.get(READER_ENV, "").lower() == "tesseract":
            _TRAINED.update(state="off", error="")
        else:
            try:
                from lyricreader.reader import LineReader
                _TRAINED.update(state="on", reader=LineReader(threads=2), error="")
            except Exception as e:  # ModelError, ImportError (onnxruntime), anything that makes the model unusable
                import warnings
                _TRAINED.update(state="failed", reader=None, error=f"{type(e).__name__}: {e}")
                warnings.warn(f"trained lyric reader not available, falling back to Tesseract: {_TRAINED['error']}", RuntimeWarning, stacklevel=2)
    return _TRAINED["reader"]


def reader_status() -> tuple[str, str]:
    """(reader name, note): ("trained", "") or ("tesseract", why)."""
    trained_reader()
    return ("trained", "") if _TRAINED["state"] == "on" else ("tesseract", _TRAINED["error"] or "selected by " + READER_ENV)


def reset_trained_reader():
    _TRAINED.update(state=None, reader=None, error="")


def _trained_candidates(rd, gray: np.ndarray, staff: layout.Staff, y_limit: int) -> list["LineRead"]:
    """Lines of the strip under ``staff`` read by the trained model: row-profile line finder, one crop per line, one reading per view."""
    from lyricreader import lines as line_finder
    sp = staff.space
    y0 = int(staff.bottom + 1.0 * sp)
    y1 = int(min(y_limit - 0.25 * sp, gray.shape[0]))
    if y1 - y0 < 1.2 * sp:
        return []
    x0, x1 = max(0, staff.x0 - 4), min(gray.shape[1], staff.x1 + 4)
    strip = gray[y0:y1, x0:x1]
    out = []
    for b in line_finder.find_lines(strip, sp):
        crop = strip[b.y_top:b.y_bot, :]
        if crop.shape[0] < 8:
            continue
        hyps = rd.read(crop, x0=float(x0))
        lr = LineRead(y0 + b.baseline - 0.5 * b.x_height, hyps, sp, crop, float(x0), float(y0 + b.y_top))
        lr.trained = True  # second stage (deferred, see LineRead.decide): Tesseract confirms words; the views are all the trained reader gives
        out.append(lr)
    return out


def read_candidates(gray: np.ndarray, staff: layout.Staff, y_limit: int, langs: str = DEFAULT_LANGS) -> list[LineRead]:
    """The lines of the strip under ``staff`` with their readings: the strip reading (positions from the whole-strip
    Tesseract run) plus one reading per language pack of the line crop. Nothing is decided here.
    The trained reader (``lyricreader``) is used when it loads; Tesseract is the fallback reader only when it does not."""
    rd = trained_reader()
    if rd is not None:
        return _trained_candidates(rd, gray, staff, y_limit)
    out = []
    for c in _strip_lines(gray, staff, y_limit, langs):
        sp = c["sp"]
        syl = c["syl"]
        base = Hyp([(t["text"], bool(t["hyphen_after"])) for t in syl], "strip", "", float(np.mean([t["conf"] for t in syl])),
                   [(t["x"], t["w"]) for t in syl])
        ya = max(0, int(c["yc"] - c["y0"] - 0.95 * sp))
        yb = int(c["yc"] - c["y0"] + 0.85 * sp) + 1
        band = c["strip"][ya:yb, :]
        hyps = [base] + tess_hypotheses(band, sp, x0=c["x0"], y0=c["y0"] + ya, stage=1)
        out.append(LineRead(c["yc"], hyps, sp, band, c["x0"], c["y0"] + ya))
    return out


# ----------------------------------------------------------------------------- syllable assembly


def assemble(sylls: list[dict], verse: int) -> list[Syllable]:
    out = []
    prev_h = False
    sylls = [s for s in sylls if LETTER.search(s["text"]) and not has_digit(s["text"])]  # a syllable always has a letter
    for i, s in enumerate(sylls):
        nxt = s["hyphen_after"]
        syllabic = "single" if (not prev_h and not nxt) else "begin" if (not prev_h and nxt) else \
            "end" if (prev_h and not nxt) else "middle"
        out.append(Syllable(s["text"], s["x"], syllabic, verse, s["conf"], s["x"] - s["w"] / 2, s["x"] + s["w"] / 2, bool(s.get("doubt"))))
        prev_h = nxt
    return out


def pyphen_split(word_syl: Syllable, w_x0: float, w_x1: float, langs: str) -> list[Syllable] | None:
    for code in langs.split("+"):
        lang = PYPHEN_LANG.get(code)
        if not lang:
            continue
        parts = pyphen.Pyphen(lang=lang).inserted(word_syl.text).split("-")
        if len(parts) >= 2 and all(parts):
            tot = sum(len(p) for p in parts)
            out, cx = [], w_x0
            for k, p in enumerate(parts):
                pw = (w_x1 - w_x0) * len(p) / tot
                out.append(Syllable(p, cx + pw / 2, "begin" if k == 0 else "end" if k == len(parts) - 1 else "middle",
                                    word_syl.verse, word_syl.conf, doubt=word_syl.doubt))
                cx += pw
            return out
    return None


# ----------------------------------------------------------------------------- MusicXML side


@dataclass
class NoteSlot:
    el: etree._Element
    frac: float  # onset fraction inside the measure
    x: float = 0.0


def measure_slots(measure: etree._Element) -> list[NoteSlot]:
    """Pitched, non-tied-continuation, first-of-chord notes of the main voice, with onset fractions."""
    cur, longest = 0, 0
    items = []
    for el in measure:
        if el.tag == "note":
            if el.find("grace") is not None:
                continue
            is_chord = el.find("chord") is not None
            onset = cur - 0 if not is_chord else last_onset
            if not is_chord:
                last_onset = cur
                onset = cur
                cur += int(el.findtext("duration") or 0)
            items.append((el, onset, int(el.findtext("voice") or 1)))
        elif el.tag == "backup":
            cur -= int(el.findtext("duration") or 0)
        elif el.tag == "forward":
            cur += int(el.findtext("duration") or 0)
        longest = max(longest, cur)
    length = max(longest, 1)
    cand = [(e, o, v) for e, o, v in items if e.find("pitch") is not None and e.find("chord") is None
            and not any(t.get("type") == "stop" for t in e.findall("tie"))]
    if not cand:
        return []
    counts: dict[int, int] = {}
    for _, _, v in cand:
        counts[v] = counts.get(v, 0) + 1
    main = max(counts, key=lambda v: (counts[v], -v))
    # engraved spacing grows less than linearly with duration: place events of the main voice (notes and
    # rests) by cumulative width dur**0.6 instead of by onset
    seq = [(e, int(e.findtext("duration") or 0)) for e, o, v in items if v == main and e.find("chord") is None]
    widths = [max(d, 1) ** 0.6 for _, d in seq]
    total = sum(widths) or 1.0
    pos, acc = {}, 0.0
    for (e, _), w in zip(seq, widths):
        pos[id(e)] = acc / total
        acc += w
    return [NoteSlot(e, pos.get(id(e), o / length)) for e, o, v in cand if v == main]


def note_budget(measures) -> tuple[int, int]:
    """(n_attach, n_min) for the notes of ``measures`` (MusicXML measure elements of one voice part, in order).

    n_attach: notes that can carry a syllable (tie continuations cannot); more syllables than that cannot be right.
    n_min: n_attach minus the notes that continue a slur (the melisma convention: one syllable under a slur); a lower
    bound, since a slur may also be phrasing. Rests and grace notes do not count."""
    attach = extra = 0
    in_slur = False
    for m in measures:
        for s in measure_slots(m):
            attach += 1
            nt = s.el
            kinds = {sl.get("type") for sl in nt.findall("notations/slur")}
            if in_slur:
                extra += 1
            if "start" in kinds:
                in_slur = True
            if "stop" in kinds:
                in_slur = False
    return attach, max(0, attach - extra)


def assign_monotonic(sx: list[float], nx: list[float]) -> list[int]:
    """Map each syllable (sorted by x) to a distinct note, order preserving, minimising total |dx|. Needs len(sx)<=len(nx)."""
    m, k = len(sx), len(nx)
    INF = float("inf")
    D = np.full((m + 1, k + 1), INF)
    D[0, :] = 0.0
    back = np.zeros((m + 1, k + 1), dtype=int)
    for i in range(1, m + 1):
        for j in range(i, k + 1):
            take = D[i - 1, j - 1] + abs(sx[i - 1] - nx[j - 1])
            skip = D[i, j - 1] if j - 1 >= i else INF
            if take <= skip:
                D[i, j], back[i, j] = take, 1
            else:
                D[i, j], back[i, j] = skip, 0
    res, i, j = [], m, k
    while i > 0:
        if back[i, j] == 1:
            res.append(j - 1)
            i -= 1
            j -= 1
        else:
            j -= 1
    return res[::-1]


def add_lyric(note: etree._Element, s: Syllable) -> etree._Element:
    ly = etree.SubElement(note, "lyric", number=str(s.verse))
    etree.SubElement(ly, "syllabic").text = s.syllabic
    etree.SubElement(ly, "text").text = s.text
    return ly


def _voice_part_indices(root) -> list[int]:
    """Parts that carry one staff and are candidates for lyrics (a keyboard part has staves > 1)."""
    out = []
    for i, p in enumerate(root.findall("part")):
        staves = max([int(s.text) for s in p.findall(".//attributes/staves")] + [1])
        if staves == 1:
            out.append(i)
    return out


@dataclass
class PartPlan:
    """Which image staves each part of the tree sits on, and which parts are sung.

    ``share``: voices on staves without lyric lines of their own take the lines of the nearest staff that has them
    (a hymn prints one lyric line between the staves for all four voices).
    ``joined_bars``: measure boundaries from the last two staves of a system read as one joined stroke (a keyboard
    pair); otherwise barlines must be found on every voice staff of the system.
    """
    slots: list[list[int]]
    voice: list[bool]
    share: bool = False
    joined_bars: bool = True
    skip_below_when_above_has_lyrics: bool = False  # closed score: lyric line sits between the two staves


def default_plan(root) -> PartPlan:
    slots, voice, pos = [], [], 0
    for p in root.findall("part"):
        n = max([int(s.text) for s in p.findall(".//attributes/staves")] + [1])
        slots.append(list(range(pos, pos + n)))
        voice.append(n == 1)
        pos += n
    return PartPlan(slots, voice)


def _spread(c: "LineRead", n: int) -> list:
    """Positions for a reading without boxes: spread over the ink extent of the line crop in proportion to index."""
    ink = np.where((c.gray < 140).any(axis=0))[0]
    x0, x1 = (float(ink.min()), float(ink.max())) if len(ink) else (0.0, float(c.gray.shape[1]))
    step = (x1 - x0) / max(1, n)
    return [(c.x0 + x0 + step * (i + 0.5), step) for i in range(n)]


class PageReader:
    """Layout of one page image plus cached OCR of the strips under its staves."""

    LAST_STAFF_CAP = 6.0  # spaces below the last staff of a system that can still hold a lyric line

    def __init__(self, page_gray: np.ndarray, staves_total: int, langs: str = DEFAULT_LANGS):
        self.langs = langs
        self.staves_total = staves_total
        self.page = layout.analyze(page_gray)  # LayoutError propagates
        self.systems, self.incomplete_systems = layout.group_page_systems(self.page, staves_total)
        self._lines: dict[tuple, list] = {}
        self._bars: dict[tuple, list] = {}
        self.extend = True  # False: no second-stage readings for hidden lines (see LineRead.decide)

    def first_complete_system(self) -> list[layout.Staff]:
        for si, sys_ in enumerate(self.systems):
            if si not in self.incomplete_systems:
                return sys_
        return self.systems[0]

    def below_limit(self, si: int, slot: int) -> int:
        sys_ = self.systems[si]
        staff = sys_[slot]
        if slot + 1 < len(sys_):
            return sys_[slot + 1].top
        nxt = self.systems[si + 1][0].top if si + 1 < len(self.systems) else self.page.gray.shape[0]
        return int(min(nxt, staff.bottom + self.LAST_STAFF_CAP * staff.space))

    def candidates(self, si: int, slot: int) -> list[LineRead]:
        key = (si, slot)
        if key not in self._lines:
            self._lines[key] = read_candidates(self.page.gray, self.systems[si][slot], self.below_limit(si, slot), self.langs)
        return self._lines[key]

    def decisions(self, si: int, slot: int, budget: tuple | None = None, gate: Gate | None = None) -> list[Decision]:
        """One decision per printed line of the strip (line k = verse k), shown or hidden, with the reason."""
        na, nm = budget if budget else (None, None)
        return [c.decide(na, nm, gate, self.extend) for c in self.candidates(si, slot)]

    def lines(self, si: int, slot: int, budget: tuple | None = None, gate: Gate | None = None) -> list[list[dict]]:
        """Syllable dicts of the lines that pass the checks; line k (verse k) that is hidden is an empty list, so the
        verse numbers of the shown lines never shift."""
        out = []
        for c, dec in zip(self.candidates(si, slot), self.decisions(si, slot, budget, gate)):
            if not dec.shown:
                out.append([])
                continue
            h = dec.hyp
            pos = h.pos if len(h.pos) == len(h.syl) else _spread(c, len(h.syl))
            has_p = len(dec.p_syl) == len(h.syl) and len(dec.doubt) == len(h.syl)
            out.append([{"text": t, "x": p[0], "w": p[1], "conf": h.conf, "hyphen_after": hy, "y": c.y,
                         "doubt": dec.doubt[k] if has_p else False, "p": dec.p_syl[k] if has_p else None}
                        for k, ((t, hy), p) in enumerate(zip(h.syl, pos))])
        return out

    def bars(self, si: int, joined: bool, voice_slots: list[int]) -> list[float]:
        key = (si, joined, tuple(voice_slots))
        if key not in self._bars:
            sys_ = self.systems[si]
            if joined:
                self._bars[key] = layout.barlines(self.page.binary, sys_)
            else:
                staves = [sys_[k] for k in voice_slots if k < len(sys_)] or list(sys_)
                self._bars[key] = layout.barlines_each(self.page.binary, sys_, staves)
        return self._bars[key]

    @property
    def deferred(self) -> bool:
        """True when ``extend`` was False and some line that is hidden now could still be shown by its second stage."""
        return any(c.deferred for cs in self._lines.values() for c in cs)

    def has_lyrics(self, slot: int, max_systems: int = 2) -> bool:
        """Is a printed text line under this staff (evidence for the choir layout)?  Deliberately not the show/hide
        decision: a line the gate hides (a hyphenation it doubts) is still a printed lyric line, and deciding here
        would also run the gate's slow second-stage readings on the critical path."""
        complete = [si for si in range(len(self.systems)) if si not in self.incomplete_systems and slot < len(self.systems[si])]
        return any(len(h.syl) >= 2 for si in complete[:max_systems]
                   for c in self.candidates(si, slot) for h in c.hyps[:1])


def attach_lyrics(root: etree._Element, page_gray: np.ndarray, langs: str = DEFAULT_LANGS,
                  plan: PartPlan | None = None, reader: PageReader | None = None,
                  staves_total: int | None = None, gate: Gate | None = None) -> LyricReport:
    """Read lyrics from the page image and write them into ``root`` (in place). Returns a report.

    Contract: the image and the MusicXML are the same page. If the number of measures found in the image
    (barlines) differs from the MusicXML's, nothing is attached and ``status='skipped'`` says why.
    ``plan`` says which image staves each part sits on (needed once a staff has been split into voice parts);
    without it each part is assumed to occupy the next ``staves`` image staves.
    """
    rep = LyricReport()
    parts = root.findall("part")
    plan = plan or default_plan(root)
    voice_pi = [i for i, v in enumerate(plan.voice) if v]
    if not voice_pi:
        rep.status, rep.reason = "skipped", "no voice part in the score"
        return rep
    staves_total = staves_total or sum(len(s) for s in plan.slots)
    try:
        reader = reader or PageReader(page_gray, staves_total, langs)
    except layout.LayoutError as e:
        rep.status, rep.reason = "skipped", f"layout analysis failed: {e}"
        return rep
    systems = reader.systems
    incomplete = getattr(reader, "incomplete_systems", set())
    voice_slots = sorted({plan.slots[i][0] for i in voice_pi})
    bars: list[list[float] | None] = []
    for si in range(len(systems)):
        try:
            bars.append(reader.bars(si, plan.joined_bars, voice_slots))
        except layout.LayoutError as e:
            if si in incomplete:
                bars.append(None)
                continue
            rep.status, rep.reason = "skipped", f"layout analysis failed: {e}"
            return rep
    rep.systems = len(systems)
    rep.reader, rep.reader_note = reader_status()
    rep.languages = ["trained"] if rep.reader == "trained" else list(available_langs())
    rep.xml_measures = len(parts[0].findall("measure"))
    if all(b is not None for b in bars):
        deficit = rep.xml_measures - sum(len(b) - 1 for b in bars)
        if 0 < deficit <= 4 and not plan.joined_bars:
            bars = layout.add_missing_barlines(reader.page.binary, systems, bars, voice_slots, deficit)
        elif 0 < -deficit <= 4:
            bars = layout.merge_courtesy_ends(reader.page.binary, systems, bars, voice_slots)
    counts: list[int] | None = None
    if all(b is not None for b in bars) and sum(len(b) - 1 for b in bars) == rep.xml_measures:
        counts = [len(b) - 1 for b in bars]
    elif len(incomplete) == 1 and all(bars[si] is not None for si in range(len(systems)) if si not in incomplete):
        inc_i = next(iter(incomplete))
        comp_counts = [len(bars[si]) - 1 for si in range(len(systems)) if si != inc_i]
        rem = rep.xml_measures - sum(comp_counts)
        if comp_counts and 1 <= rem <= max(comp_counts) + 2:
            counts = [rem if si == inc_i else len(bars[si]) - 1 for si in range(len(systems))]
            bars[inc_i] = None
    if counts is None:
        raw_counts = [len(b) - 1 if b is not None else 0 for b in bars]
        rep.image_measures = sum(raw_counts)
        rep.status = "skipped"
        rep.reason = (f"measure count mismatch: {rep.image_measures} measures in the image layout "
                      f"({raw_counts} per system) vs {rep.xml_measures} in the recognised score")
        return rep
    rep.image_measures = sum(counts)
    first_measure = 0
    for si, n in enumerate(counts):
        if si in incomplete:
            rep.incomplete_systems.append({
                "system": si,
                "staves_found": len(systems[si]),
                "staves_expected": staves_total,
                "first_measure": first_measure,
                "n_measures": n,
            })
            first_measure += n
            continue
        b = bars[si]
        system = systems[si]
        got: dict[int, list[Syllable]] = {}
        for slot in voice_slots:
            if plan.skip_below_when_above_has_lyrics and any(got.get(s) for s in got if s < slot):
                continue
            owner = next(i for i in voice_pi if plan.slots[i][0] == slot)
            budget = note_budget(parts[owner].findall("measure")[first_measure:first_measure + n])
            decs = reader.decisions(si, slot, budget, gate)
            lines = reader.lines(si, slot, budget, gate)
            for v, dec in enumerate(decs[:4], start=1):
                rep.lines_read += 1
                if dec.shown:
                    rep.lines_shown += 1
                    rep._shown_keys.add((si, slot, v))
                else:
                    rep.lines_hidden += 1
                    rep._hidden_keys.add((si, slot, v))
                    rep.hidden_reasons.append({"system": si, "part": parts[owner].get("id"), "verse": v, "reason": dec.reason,
                                               "first_measure": first_measure, "n_measures": n})
            if any(lines):
                sy_all: list[Syllable] = []
                for v, ln in enumerate(lines[:4], start=1):
                    sy_all.extend(assemble(ln, v))
                    rep.doubtful.extend({"system": si, "verse": v, "text": d["text"], "p": round(d["p"], 3)} for d in ln if d.get("doubt"))
                rep.syllables_doubtful += sum(1 for d in sy_all if d.doubt)
                got[slot] = sy_all
                rep.syllables_read += len(sy_all)
        if got:
            rep.systems_with_lyrics += 1
        for pi in voice_pi:
            slot = plan.slots[pi][0]
            sy = got.get(slot)
            if sy is None and plan.share and got:
                near = min(got, key=lambda s: (abs(s - slot), s > slot))  # nearest staff, the one above on a tie
                sy = got[near]
                rep.shared_from_neighbour += 1
            if not sy:
                continue
            att, _ = note_budget(parts[pi].findall("measure")[first_measure:first_measure + n])
            line_slot = slot if got.get(slot) else near
            keep = []
            for v in sorted({t.verse for t in sy}):  # a shared line must also fit this voice's notes
                vs_ = [t for t in sy if t.verse == v]
                if len(vs_) > att:
                    rep.hide_shown((si, line_slot, v))
                    rep.hidden_reasons.append({"system": si, "part": parts[pi].get("id"), "verse": v,
                                               "reason": f"{len(vs_)} syllables, {att} notes can carry one",
                                               "first_measure": first_measure, "n_measures": n})
                else:
                    keep.extend(vs_)
            if not keep:
                continue
            before = rep.syllables_attached
            _attach_system(parts[pi], first_measure, b, keep, system[slot].space, langs, rep, system_first=True,
                           is_first_system=(si == 0), hide_overflow=True, ctx=(si, parts[pi].get("id"), line_slot))
            name = parts[pi].get("id")
            rep.per_part[name] = rep.per_part.get(name, 0) + rep.syllables_attached - before
        first_measure += n
    return rep


def _attach_system(part, first_measure, bars, syllables, sp, langs, rep: LyricReport, system_first, is_first_system,
                   hide_overflow: bool = False, ctx: tuple = ()):
    measures = part.findall("measure")
    n = len(bars) - 1
    fifths = 0
    for m in measures[:first_measure + 1]:
        f = m.find("attributes/key/fifths")
        if f is not None:
            fifths = int(f.text)
    added: dict[int, list] = {}  # verse -> [(note, lyric element)] attached in this system (rolled back if the line is hidden)
    hidden: set[int] = set()
    for k in range(n):
        m = measures[first_measure + k]
        left, right = bars[k], bars[k + 1]
        pad_l = 0.4 * sp
        if k == 0:
            pad_l = (3.2 + 1.1 * abs(fifths) + (2.8 if (first_measure == 0 or m.find("attributes/time") is not None) else 0)) * sp
        pad_r = 0.8 * sp
        slots = measure_slots(m)
        if not slots:
            continue
        lo, hi = left + pad_l, max(left + pad_l + sp, right - pad_r)
        for s in slots:
            s.x = lo + (hi - lo) * s.frac
        for verse in sorted({s.verse for s in syllables}):
            if verse in hidden:
                continue
            start = left if k else left + 0.6 * pad_l  # clef / key / time signature zone holds no lyrics
            here = sorted([s for s in syllables if s.verse == verse and start <= s.x < right], key=lambda s: s.x)
            if not here:
                continue
            # a plain word spanning several notes without hyphen -> Pyphen
            expanded: list[Syllable] = []
            for s in here:
                if s.syllabic == "single" and len(s.text) >= 4:
                    w0, w1 = s.x0, s.x1
                    under = [x for x in slots if w0 - 0.6 * sp <= x.x <= w1 + 0.6 * sp]
                    sp_ = pyphen_split(s, w0, w1, langs)
                    if sp_ and len(under) >= len(sp_) >= 2:
                        expanded.extend(sp_)
                        rep.pyphen_splits += 1
                        continue
                expanded.append(s)
            here = expanded
            use = here
            if len(here) > len(slots):
                rep.overflow += len(here) - len(slots)
                rep.measures_overflow.append(int(m.get("number", first_measure + k + 1)))
                if hide_overflow:  # more syllables than notes in a bar: the line is misread or misplaced, hide it
                    for note, ly in added.pop(verse, []):
                        note.remove(ly)
                        rep.syllables_attached -= 1
                    hidden.add(verse)
                    rep.hide_shown((ctx[0], ctx[2] if len(ctx) > 2 else None, verse) if ctx else (None, None, verse))
                    rep.hidden_reasons.append({"system": ctx[0] if ctx else None, "part": ctx[1] if ctx else None, "verse": verse,
                                               "reason": f"{len(here)} syllables in measure {m.get('number')} with {len(slots)} notes",
                                               "first_measure": first_measure, "n_measures": n})
                    continue
                use = here[:len(slots)]
            idx = assign_monotonic([s.x for s in use], [x.x for x in slots])
            for s, j in zip(use, idx):
                ly = add_lyric(slots[j].el, s)
                added.setdefault(verse, []).append((slots[j].el, ly))
                rep.syllables_attached += 1
