"""Line crop -> network input. The same function runs in training (after the renderer), in evaluation and in the app."""
from __future__ import annotations

import cv2
import numpy as np

HEIGHT = 48
MAX_WIDTH = 2560
STRIDE = 4  # horizontal downsampling of the network: one CTC frame = STRIDE input pixels


def normalise(gray: np.ndarray, width_scale: float = 1.0, contrast: bool = True, vpad: float = 0.0) -> tuple[np.ndarray, float]:
    """gray uint8 (any size) -> uint8 [HEIGHT, W<=MAX_WIDTH] with the line's contrast stretched; returns (image, scale)
    where scale = output pixels per input pixel in x (needed to put syllable positions back into crop pixels)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if vpad:  # more context above / below (replicated paper): the letters get smaller, for crops cut tighter than the training crops
        k = int(round(vpad * gray.shape[0]))
        gray = cv2.copyMakeBorder(gray, k, k, 0, 0, cv2.BORDER_REPLICATE)
    h, w = gray.shape
    sy = HEIGHT / h
    sx = sy * width_scale
    nw = max(8, int(round(w * sx)))
    if nw > MAX_WIDTH:
        sx *= MAX_WIDTH / nw
        nw = MAX_WIDTH
    interp = cv2.INTER_AREA if sx < 1 and sy < 1 else cv2.INTER_CUBIC
    out = cv2.resize(gray, (nw, HEIGHT), interpolation=interp)
    if contrast:
        lo, hi = np.percentile(out, (1.0, 70.0))  # paper level ~ the 70th percentile of a mostly white crop
        hi = max(hi, lo + 24.0)
        dark = np.percentile(out, 0.5)
        lo = min(lo, dark)
        out = np.clip((out.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return out, sx


def to_tensor(imgs: list[np.ndarray]) -> np.ndarray:
    """List of uint8 [H, W_i] -> float32 [B, 1, H, Wmax] in [-1, 1] (ink positive), right-padded with paper."""
    wmax = max(i.shape[1] for i in imgs)
    wmax += (-wmax) % STRIDE
    batch = np.full((len(imgs), 1, HEIGHT, wmax), 255, np.uint8)
    for k, im in enumerate(imgs):
        batch[k, 0, :, : im.shape[1]] = im
    return (255.0 - batch.astype(np.float32)) / 127.5 - 1.0
