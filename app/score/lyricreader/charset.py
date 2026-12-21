"""Label alphabet and the printed-text label of a lyric line.

Label grammar (what the recogniser outputs, what the generator draws):
  syllables of one word are joined by ``-``; words by one space; an extender line after a syllable is ``_``;
  a verse number is printed at the start: ``1.``; punctuation, apostrophes (elisions) and accents are characters.
  ``1. A-ma-zing grace_ how sweet`` = verse number 1, "Amazing" in three syllables, "grace" with an extender, ...
CTC blank is index 0.
"""
from __future__ import annotations

import re

LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
ACCENTED = "àáâäãåæçèéêëìíîïñòóôöõœùúûüýÿÀÁÂÄÇÈÉÊËÌÍÎÏÒÓÔÖÙÚÛÜŒÆßÑ"
DIGITS = "0123456789"
PUNCT = ".,;:!?'\"()-_ "
CHARS = LETTERS + ACCENTED + DIGITS + PUNCT
BLANK = 0
STOI = {c: i + 1 for i, c in enumerate(CHARS)}
ITOS = {i: c for c, i in STOI.items()}
N_CLASSES = len(CHARS) + 1

_FOLD = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'", "“": '"', "”": '"', "«": '"', "»": '"', "‐": "-", "‑": "-", "‒": "-", "–": "-",
                       "—": "-", "­": "-", "…": "."})


def fold(text: str) -> str:
    """Typographic variants -> alphabet characters; anything outside the alphabet raises (never silently dropped)."""
    t = text.translate(_FOLD)
    bad = sorted({c for c in t if c not in STOI})
    if bad:
        raise ValueError(f"characters outside the label alphabet: {bad!r} in {text!r}")
    return t


def encode(label: str) -> list[int]:
    return [STOI[c] for c in fold(label)]


def decode_ids(ids) -> str:
    return "".join(ITOS[i] for i in ids if i != BLANK)


def build_label(syllables: list, verse_number: str | None = None) -> str:
    """``syllables``: [(text, hyphen_after, extender_after)] (a 2-tuple means no extender) -> label string."""
    out = []
    for k, s in enumerate(syllables):
        text, hy = s[0], bool(s[1])
        ext = bool(s[2]) if len(s) > 2 else False
        out.append(fold(text) + ("_" if ext else "") + ("-" if hy else " "))
    label = "".join(out).rstrip(" ")
    return (f"{verse_number}. " if verse_number else "") + label


_NUM = re.compile(r"^\d{1,2}[.):]?$")
_NUM_PREFIX = re.compile(r"^\d{1,2}[.):]")


def parse_label(label: str) -> list[tuple[str, bool]]:
    """Label (or recogniser output) -> [(syllable text, hyphen_after)], the form ``lyrics.Hyp`` takes. Verse numbers,
    extender marks and stray separators are dropped; a hyphen at the end of the line marks the last syllable."""
    t = label.strip()
    toks = t.split()
    if toks and _NUM.match(toks[0]):
        toks = toks[1:]
    elif toks and _NUM_PREFIX.match(toks[0]):  # "2.See": the number is printed close to the first syllable
        toks[0] = _NUM_PREFIX.sub("", toks[0])
    out: list[tuple[str, bool]] = []
    for tok in toks:
        tok = tok.replace("_", "")
        ends = tok.endswith("-")
        parts = [p for p in tok.split("-") if p]
        for k, p in enumerate(parts):
            if not re.search(r"[^\W\d_]", p):
                continue
            out.append((p, k < len(parts) - 1 or (ends and k == len(parts) - 1)))
    return out
