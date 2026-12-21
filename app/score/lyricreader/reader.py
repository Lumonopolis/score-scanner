"""Runtime of the trained recogniser: ONNX Runtime on 2 CPU threads, several views of one crop, syllables with hyphens and positions.

``LineReader.read(gray, x0)`` -> [lyrics.Hyp] (one reading per view; the views are the agreement the gate counts).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import prep
from .charset import BLANK, ITOS

DEFAULT_MODEL = Path(__file__).resolve().parent / "model" / "lyricreader.onnx"
ENV_MODEL = "SCORESCAN_LYRIC_MODEL"
# (name, width scale, contrast stretch, vertical padding as a share of the crop height on each side): the same line seen at slightly different
# widths and at two letter sizes (a crop cut tighter than the training crops reads well only with the padded views)
VIEWS = (("v100", 1.0, True, 0.0), ("pad", 1.0, True, 0.25), ("pad88", 0.88, True, 0.25), ("v115", 1.15, True, 0.1))


class ModelError(RuntimeError):
    """The recogniser could not be loaded or run (message names the file and the cause)."""


@dataclass
class Decoded:
    text: str
    chars: list  # per emitted character: [char, prob, first frame, last frame, smallest frame margin, largest frame margin]
    leak: np.ndarray | None = None  # per frame: probability mass outside the blank class, only on frames where blank wins (0 elsewhere)


def ctc_greedy(logits: np.ndarray) -> Decoded:
    """logits [T, C] -> text with per-character probability and frames (collapsed repeats keep first / last frame)."""
    z = logits - logits.max(-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1, keepdims=True)
    idx = p.argmax(-1)
    srt = np.sort(p, axis=-1)
    conf = srt[:, -1]
    margin = srt[:, -1] - srt[:, -2]  # top-1 minus top-2 probability of the frame: how contested the frame's winner is
    leak = np.where(idx == BLANK, 1.0 - p[:, BLANK], 0.0)  # a blank frame that still gives some letter a lot of mass: a letter may be missing
    chars, prev = [], BLANK
    for t, (i, c, m) in enumerate(zip(idx.tolist(), conf.tolist(), margin.tolist())):
        if i != BLANK and i == prev and chars:
            chars[-1][3] = t
            chars[-1][1] = max(chars[-1][1], c)
            chars[-1][4] = min(chars[-1][4], m)
            chars[-1][5] = max(chars[-1][5], m)
        elif i != BLANK:
            chars.append([ITOS[i], c, t, t, m, m])
        prev = i
    return Decoded("".join(c[0] for c in chars), chars, leak)


_NUM = re.compile(r"^\d{1,2}[.):]?$")
_NUM_PREFIX = re.compile(r"^\d{1,2}[.):]")


def syllable_spans(d: Decoded) -> list[dict]:
    """Decoded line -> syllables {text, hyphen, i0, i1} (character index range of the letters), like ``charset.parse_label`` plus positions."""
    text = d.text
    out, i, n = [], 0, len(text)
    first = True
    while i < n:
        while i < n and text[i] == " ":
            i += 1
        j = i
        while j < n and text[j] != " ":
            j += 1
        tok = text[i:j]
        if first and _NUM.match(tok):
            first = False
            i = j
            continue
        if first and _NUM_PREFIX.match(tok):  # "2.See": number glued to the first syllable
            i += _NUM_PREFIX.match(tok).end()
            tok = text[i:j]
        first = False
        k = i
        while k < j:  # split the token at hyphens
            m = k
            while m < j and text[m] != "-":
                m += 1
            seg = [c for c in range(k, m) if text[c] != "_"]
            if seg and re.search(r"[^\W\d_]", "".join(text[c] for c in seg)):
                out.append({"text": "".join(text[c] for c in seg), "hyphen": m < j, "i0": seg[0], "i1": seg[-1]})
            elif seg == [] and m < j and out:
                out[-1]["hyphen"] = True
            k = m + 1
        i = j
    return out


class LineReader:
    """Loads the ONNX model once; thread-safe enough for the app (one session, run per line)."""

    def __init__(self, path: str | Path | None = None, threads: int = 2, views=VIEWS):
        import onnxruntime as ort
        p = Path(path or os.environ.get(ENV_MODEL) or DEFAULT_MODEL)
        if not p.exists():
            raise ModelError(f"lyric recogniser not found: {p} (set {ENV_MODEL})")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        try:
            self.sess = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        except Exception as e:  # corrupt file, wrong opset, ...
            raise ModelError(f"lyric recogniser {p} cannot be loaded: {e}") from e
        meta = p.with_suffix(".json")
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}
        self.path, self.views = p, views
        self.input = self.sess.get_inputs()[0].name

    def logits(self, imgs: list[np.ndarray]) -> list[np.ndarray]:
        x = prep.to_tensor(imgs)
        try:
            y = self.sess.run(None, {self.input: x})[0]
        except Exception as e:
            raise ModelError(f"lyric recogniser {self.path} failed on a crop of {[i.shape for i in imgs]}: {e}") from e
        return [y[k, : -(-imgs[k].shape[1] // prep.STRIDE)] for k in range(len(imgs))]

    def read_views(self, gray: np.ndarray, views=None) -> list[tuple[str, Decoded, float]]:
        """[(view name, decoded, x scale)] for ``views`` (default: every view)."""
        prepared = [(name,) + prep.normalise(gray, ws, contrast, vp) for name, ws, contrast, vp in (views or self.views)]
        outs = self.logits([p[1] for p in prepared])
        return [(p[0], ctc_greedy(lg), p[2]) for p, lg in zip(prepared, outs)]

    def read(self, gray: np.ndarray, x0: float = 0.0, early: float | None | str = "model", segment: bool = True):
        """Hypotheses (``lyrics.Hyp``) of one line crop; ``x0`` shifts positions into page coordinates.

        Early stop: the first two views are read first; when they read the same syllables and every syllable's margin is at least ``early`` the other
        views are not run (``linescore.early_stop_views``, the rule the benchmark replays). ``early="model"`` takes the margin stored with the
        gate's coefficients, ``None`` reads every view."""
        from scorescan import linescore
        if early == "model":
            early = linescore.load_coefficients().get("early_margin")
        hyps = self._hyps(gray, x0, list(self.views[:2]))
        if len(self.views) > 2 and not linescore.early_stop_ok(hyps, early):
            hyps = hyps + self._hyps(gray, x0, list(self.views[2:]))
        return hyps + (self.read_segments(gray, x0) if segment else [])

    def read_segments(self, gray: np.ndarray, x0: float = 0.0, gap_h: float | None = None):
        """A crop with wide gaps between its syllables (hymnal print) is cut at the gaps (``segments.split_wide_gaps``); every segment is read with all
        views and the readings of one view are joined in order: one extra reading per view, source ``crnn-seg-<view>``. [] when the crop has no wide gap.
        ``lyrics.decide_line`` scores the whole-line readings and these separately and keeps the higher line score (the whole line on a tie)."""
        from . import segments
        segs = segments.split_wide_gaps(gray) if gap_h is None else segments.split_wide_gaps(gray, gap_h)
        if len(segs) < 2:
            return []
        per_view: dict[str, list] = {}
        for seg in segs:
            got = {h.source: h for h in self._hyps(gray[:, seg.x0:seg.x1], x0 + seg.x0, list(self.views))}
            for name, *_ in self.views:
                per_view.setdefault(f"crnn-{name}", []).append((seg, got.get(f"crnn-{name}")))
        out = [segments.join_readings(parts) for parts in per_view.values()]
        return [h for h in out if h is not None]

    def _hyps(self, gray: np.ndarray, x0: float, views):
        from scorescan.lyrics import Hyp
        hyps = []
        for name, dec, sx in self.read_views(gray, views):
            spans = syllable_spans(dec)
            if not spans:
                continue
            pos, syl, marg, rawm, leak = [], [], [], [], []
            prev_end = -1
            for k, s in enumerate(spans):
                f0, f1 = dec.chars[s["i0"]][2], dec.chars[s["i1"]][3]
                marg.append(float(min(c[5] for c in dec.chars[s["i0"]:s["i1"] + 1])))  # a character's decisive frame (its largest margin), least certain character
                rawm.append(float(min(c[4] for c in dec.chars[s["i0"]:s["i1"] + 1])))  # every frame of every character, boundaries included
                end = len(dec.leak) if k == len(spans) - 1 else f1 + 1  # the gap before the syllable (and the tail after the last one) belongs to it
                leak.append(float(dec.leak[prev_end + 1:end].max(initial=0.0)))
                prev_end = f1
                cx = (f0 + f1 + 1) / 2 * prep.STRIDE / sx + x0
                w = ((f1 - f0 + 1) * prep.STRIDE + prep.STRIDE) / sx
                pos.append((cx, w))
                syl.append((s["text"], bool(s["hyphen"])))
            probs = [c[1] for c in dec.chars if c[0] not in " -_"] or [0.0]
            conf = 100.0 * float(np.exp(np.mean(np.log(np.maximum(probs, 1e-6)))))
            hyps.append(Hyp(syl, f"crnn-{name}", "", conf, pos, minp=float(min(probs)), margins=marg, leaks=leak, margins_raw=rawm))
        return hyps
