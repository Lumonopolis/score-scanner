"""Doubt of a lyric reading: a probability per syllable and a score per line, from signals the trained reader gives.

The show/hide gate used to ask for "every word in the dictionary", which hides most correct lines (rare words, names, old spellings). The checks here
are graded instead: each signal pushes a syllable's (and a line's) probability of being right up or down, and two small logistic regressions
(plain coefficients in ``data/linescore.json``, fitted on the development lines of the lyric benchmark only) turn them into

  * ``p_syl[i]``  probability that syllable ``i`` of the chosen reading is right, and
  * ``p_line``    probability that the whole line is right,

``decide_line`` shows a line when ``p_line`` reaches the threshold stored with the coefficients, and marks the syllables with ``p_syl`` below the doubt
threshold as doubtful (the app tints them like the doubtful bars).

Signals per syllable of the chosen reading (``syllable_matrix``):
  agreement      share of the views that contain the same syllable (aligned by an edit-distance alignment of the normalised syllables)
  margin         top-1 minus top-2 probability of the CTC frames of the syllable's characters, smallest over the matching views (and the reading's own)
  leak           letter probability on frames where blank wins inside the syllable's span (a letter that may be missing), largest over the views
  word known     the syllable's word is in the dictionary of the line's language; its length; its smallest margin when it is unknown
  vowel          the syllable has a vowel; length of the syllable
Signals per line (``line_vector``): the mean / least / total doubt of the syllables, how many views read the very same syllables, the share of known
words, the number of unknown words, the syllable count, hyphenation agreement and the vowel share.
"""
from __future__ import annotations

import difflib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

COEF_FILE = Path(__file__).resolve().parent / "data" / "linescore.json"
ENV_COEF = "SCORESCAN_LINESCORE"

SYL_FEATURES = ("agree", "m_all", "m_own", "m_raw", "leak", "known", "unk_len", "unk_margin", "vowel", "len", "m_all_sq", "single_view")
LINE_FEATURES = ("p_mean_logit", "p_min_logit", "exp_wrong", "views_same", "known", "n_unknown", "log_n_syl", "hyphen", "vowel_ok")


class ScoreError(RuntimeError):
    pass


def t_margin(m: float) -> float:
    """Margin 0..1 on a log scale that separates 0.99 from 0.9999: -log10(1 - m), cut at 4 (a margin of exactly 1.0 is a saturated frame)."""
    return min(4.0, -math.log10(max(1.0 - m, 1e-4)))


def t_leak(x: float) -> float:
    return math.log10(max(x, 1e-3))


def _norm(t: str) -> str:
    from .lyrics import norm_syl
    return norm_syl(t)


FIRST_VIEWS = ("crnn-v100", "crnn-pad")  # the two views read first (lyricreader.reader.VIEWS[:2])


def early_stop_ok(head: list, margin: float | None) -> bool:
    """May the reader stop after its first two views? They must be both there, read the same syllables, and every syllable's decisive-frame margin
    in both must be at least ``margin`` (``None`` = never stop early)."""
    if margin is None or len(head) != 2 or tuple(h.source for h in head) != FIRST_VIEWS:
        return False
    if any(not h.syl or len(h.margins) != len(h.syl) for h in head):
        return False
    return head[0].key() == head[1].key() and all(min(h.margins) >= margin for h in head)


def early_stop_views(hyps: list, margin: float | None) -> list:
    """The readings the reader keeps with the early stop: the first two views when ``early_stop_ok``, else all of ``hyps``. The benchmark replays the
    rule on stored four-view readings with this function."""
    head = [h for h in hyps if h.source in FIRST_VIEWS]
    return head if len(hyps) > 2 and early_stop_ok(head, margin) else hyps


def match_views(best, others: list) -> list[list[int]]:
    """For every other view, the index of the matching syllable of ``best`` per its own syllable (-1 = none): edit-distance alignment of the
    normalised syllable sequences (only syllables with letters)."""
    bk = [_norm(t) for t, _ in best.syl]
    out = []
    for h in others:
        ok = [_norm(t) for t, _ in h.syl]
        m = [-1] * len(ok)
        for tag, i0, i1, j0, j1 in difflib.SequenceMatcher(None, bk, ok, autojunk=False).get_opcodes():
            if tag == "equal":
                for d in range(i1 - i0):
                    m[j0 + d] = i0 + d
        out.append(m)
    return out


def word_spans(syl: list) -> list[tuple[int, int]]:
    """(first, last) syllable index of every word of a reading (a word ends at the first syllable without a hyphen)."""
    spans, i = [], 0
    for k, (t, hy) in enumerate(syl):
        if not hy:
            spans.append((i, k))
            i = k + 1
    if i < len(syl):
        spans.append((i, len(syl) - 1))
    return spans


def syllable_matrix(best, hyps: list, unknown: set, lang: str) -> np.ndarray:
    """[n_syl, len(SYL_FEATURES)] of the chosen reading ``best`` among its views ``hyps`` (``unknown``: words, joined and lower case, not in the dictionary)."""
    from .lyrics import VOWEL_RE, word_letters
    n = len(best.syl)
    others = [h for h in hyps if h is not best]
    mats = match_views(best, others)
    has_m = len(best.margins) == n
    m_own = np.array([t_margin(m) for m in best.margins]) if has_m else np.zeros(n)
    leak_own = np.array([t_leak(x) for x in best.leaks]) if has_m else np.full(n, -3.0)
    raw_own = np.array([t_margin(m) for m in best.margins_raw]) if len(best.margins_raw) == n else np.zeros(n)
    agree = np.ones(n)
    m_raw = raw_own.copy()
    m_all = m_own.copy()
    leak_all = leak_own.copy()
    for h, mt in zip(others, mats):
        seen = np.zeros(n, bool)
        for j, i in enumerate(mt):
            if i >= 0:
                seen[i] = True
                agree[i] += 1
                if len(h.margins) == len(h.syl):
                    m_all[i] = min(m_all[i], t_margin(h.margins[j]))
                    leak_all[i] = max(leak_all[i], t_leak(h.leaks[j]))
                    if len(h.margins_raw) == len(h.syl):
                        m_raw[i] = min(m_raw[i], t_margin(h.margins_raw[j]))
        m_raw[~seen] = 0.0
        m_all[~seen] = 0.0  # a view that reads something else there: no margin worth anything
    agree /= max(1, len(hyps))
    unk = np.zeros(n)
    unk_len = np.zeros(n)
    unk_margin = np.zeros(n)
    for i, j in word_spans(list(best.syl)):
        w = "".join(best.syl[k][0] for k in range(i, j + 1)).lower().strip("'")
        if len(word_letters(w)) >= 3 and w in unknown:
            lo = min(m_all[i:j + 1])
            for k in range(i, j + 1):
                unk[k] = 1.0
                unk_len[k] = min(len(word_letters(w)), 14) / 14.0
                unk_margin[k] = lo
    vowel = np.array([1.0 if VOWEL_RE.search(t) else 0.0 for t, _ in best.syl])
    ln = np.array([min(len(word_letters(t)), 8) / 8.0 for t, _ in best.syl])
    X = np.stack([agree, m_all, m_own, m_raw, leak_all, 1.0 - unk, unk_len, unk_margin, vowel, ln, m_all ** 2 / 4.0,
                  np.full(n, 1.0 if len(hyps) == 1 else 0.0)], axis=1)
    return X


@lru_cache(maxsize=4)
def load_coefficients(path: str | None = None) -> dict:
    """``path``, else ``$SCORESCAN_LINESCORE`` (a refit that is not shipped yet), else ``data/linescore.json``."""
    p = Path(path or os.environ.get(ENV_COEF) or COEF_FILE)
    if not p.exists():
        raise ScoreError(f"line-score coefficients {p} missing (fitted with the lyric benchmark, which is not in the public repository)")
    d = json.loads(p.read_text())
    for k in ("syl", "line", "threshold", "doubt"):
        if k not in d:
            raise ScoreError(f"{p}: key '{k}' missing")
    return d


def logistic(model: dict, X: np.ndarray) -> np.ndarray:
    """Plain logistic regression: ``model`` = {features, mean, scale, coef, intercept}."""
    z = (X - np.asarray(model["mean"])) / np.asarray(model["scale"])
    return 1.0 / (1.0 + np.exp(-(z @ np.asarray(model["coef"]) + model["intercept"])))


def syllable_probs(best, hyps: list, unknown: set, lang: str, coef: dict | None = None) -> np.ndarray:
    coef = coef or load_coefficients()
    if not best.syl:
        return np.zeros(0)
    return logistic(coef["syl"], syllable_matrix(best, hyps, unknown, lang))


def _logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def line_vector(p_syl: np.ndarray, best, hyps: list, feats: dict) -> np.ndarray:
    n = max(1, len(p_syl))
    lg = _logit(p_syl) if len(p_syl) else np.zeros(1)
    same = sum(1 for h in hyps if h.key() == best.key()) / max(1, len(hyps))
    return np.array([float(lg.mean()), float(lg.min()), float((1 - p_syl).sum()) if len(p_syl) else 1.0, same, feats["known"], float(len(feats["unknown"])),
                     math.log(n), feats["hyphen"], feats["vowel_ok"]])


def score_line(best, hyps: list, feats: dict, coef: dict | None = None) -> tuple[float, np.ndarray]:
    """(probability that the line is right, probability per syllable of ``best``)."""
    coef = coef or load_coefficients()
    p = syllable_probs(best, hyps, {u.lower().strip("'") for u in feats["unknown"]}, feats["lang"], coef)
    v = line_vector(p, best, hyps, feats)
    return float(logistic(coef["line"], v[None, :])[0]), p
