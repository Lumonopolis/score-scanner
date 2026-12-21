"""Harsher phone-photo variants of a clean page for the photo-step evaluation (deterministic from the seed).

    python photo_variants.py IMAGE.png OUT_DIR [--seed N]      -> OUT_DIR/<stem>-<kind>.jpg for every kind

Kinds: ``photo`` (mild: slight perspective on a desk), ``lowlight`` (gain 0.2, gamma, heavy noise), ``shadow`` (a hard-edged
cast shadow over ~45 % of the page plus a light gradient), ``tilt30`` (page rotated 30 degrees away from the camera
about its horizontal axis, plus a little yaw), ``curl`` (page bent: vertical bow of 3 % of the height, perspective),
``partial`` (the frame cuts 28 % off one side, into the music). Each one reaches the app as an ordinary JPEG.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

KINDS = ("photo", "lowlight", "shadow", "tilt30", "curl", "partial")
WIDTH = 1500   # page width in the picture (phone photos of a page are 1500-4000 px wide; the synthetic benchmark uses 1400)


def _background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = np.array([rng.uniform(60, 150), rng.uniform(70, 140), rng.uniform(60, 130)])
    bg = np.empty((h, w, 3), np.float32)
    bg[:] = base
    noise = cv2.GaussianBlur(rng.normal(0, 9, (h, w)).astype(np.float32), (0, 0), 2.0)
    return np.clip(bg + noise[..., None], 0, 255)


def _place(page: np.ndarray, quad: np.ndarray, size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    ph, pw = page.shape[:2]
    cw, ch = size
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), quad.astype(np.float32))
    warped = cv2.warpPerspective(page, M, (cw, ch), flags=cv2.INTER_AREA if pw > cw else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (cw, ch), flags=cv2.INTER_LINEAR)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.8).astype(np.float32)[..., None] / 255.0
    bg = _background(ch, cw, rng)
    return warped.astype(np.float32) * mask + bg * (1 - mask)


def _tint(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cast = np.array([rng.uniform(0.9, 1.0), rng.uniform(0.93, 1.0), rng.uniform(0.85, 1.0)], np.float32)
    return img * cast


def _quad_mild(w: int, h: int, rng: np.random.Generator, jitter: float = 0.04) -> np.ndarray:
    pad = 0.08
    q = np.array([[pad * w, pad * h], [(1 + pad) * w, pad * h], [(1 + pad) * w, (1 + pad) * h], [pad * w, (1 + pad) * h]], np.float32)
    return q + rng.uniform(-jitter, jitter, (4, 2)).astype(np.float32) * np.array([w, h], np.float32)


def _tilt_quad(w: int, h: int, rng: np.random.Generator, deg: float, yaw: float) -> np.ndarray:
    """Corners of a page (w x h, centred, camera at 1.2 page heights) rotated by ``deg`` about the horizontal and ``yaw``
    about the vertical axis, pinhole projection; scaled to fill about 85 % of the canvas."""
    pts = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], np.float64)
    a, b = math.radians(deg), math.radians(yaw)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    p = pts @ (Ry @ Rx).T
    f, z0 = 1.2 * h, 1.2 * h
    proj = np.stack([f * p[:, 0] / (p[:, 2] + z0), f * p[:, 1] / (p[:, 2] + z0)], axis=1)
    proj -= proj.min(axis=0)
    k = min(0.88 * w * 1.15 / proj[:, 0].max(), 0.88 * h * 1.15 / proj[:, 1].max())
    proj = proj * k + np.array([0.06 * w, 0.06 * h]) + rng.uniform(-0.01, 0.01, (4, 2)) * np.array([w, h])
    return proj.astype(np.float32)


def _curl(page: np.ndarray, amp: float, period: float, rng: np.random.Generator) -> np.ndarray:
    h, w = page.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    ph = rng.uniform(0, 2 * math.pi)
    dy = amp * h * np.sin(2 * math.pi * xx / (period * w) + ph) * (0.5 + 0.5 * yy / h)
    dx = 0.012 * w * np.sin(2 * math.pi * yy / (1.4 * h) + ph)
    return cv2.remap(page, xx + dx.astype(np.float32), yy + dy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _shadow(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    ang = rng.uniform(0, math.pi)
    d = (xx - w * rng.uniform(0.4, 0.6)) * math.cos(ang) + (yy - h * rng.uniform(0.35, 0.55)) * math.sin(ang)
    edge = 1.0 / (1.0 + np.exp(np.clip(d / 6.0, -50, 50)))            # a hard-ish edge (6 px)
    mask = 1.0 - 0.68 * edge
    grad = 1.0 - 0.25 * (xx / w)
    return img * (mask * grad)[..., None]


def _lowlight(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = np.clip(img / 255.0, 0, 1) ** 1.35 * 0.20
    x = x * 255.0
    x = x + rng.normal(0, 7.0, x.shape).astype(np.float32) + rng.normal(0, 3.5, x.shape[:2]).astype(np.float32)[..., None]
    return x


def make(page_rgb: np.ndarray, kind: str, seed: int) -> np.ndarray:
    """RGB uint8 picture of ``page_rgb`` degraded as ``kind``."""
    rng = np.random.default_rng(seed)
    s = 2.0 * WIDTH / page_rgb.shape[1]      # geometry at 2x, then area-averaged down (no moire on 1 px staff lines)
    page = cv2.resize(page_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    page = _tint(page.astype(np.float32), rng)
    h, w = page.shape[:2]
    cw, ch = int(w * 1.17), int(h * 1.17)
    if kind == "tilt30":
        quad = _tilt_quad(w, h, rng, 30.0, rng.uniform(-8, 8))
        cw, ch = int(w * 1.15), int(h * 1.15)
        img = _place(page, quad, (cw, ch), rng)
    elif kind == "curl":
        img = _place(_curl(page, 0.03, 1.2, rng), _quad_mild(w, h, rng, 0.05), (cw, ch), rng)
    else:
        img = _place(page, _quad_mild(w, h, rng), (cw, ch), rng)
    if kind == "shadow":
        img = _shadow(img, rng)
    elif kind == "lowlight":
        img = _lowlight(img, rng)
    elif kind == "partial":
        cut = int(0.28 * img.shape[1] / 2)
        side = int(rng.integers(0, 2))
        img = img[:, 2 * cut:] if side == 0 else img[:, :-2 * cut]
    elif kind == "photo":
        img = img + rng.normal(0, 3.0, img.shape).astype(np.float32)
    img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    # camera: vignette, blur (lowlight is blurrier), noise, JPEG
    hh, ww = img.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    vig = 1.0 - 0.18 * (((xx / ww - 0.5) ** 2 + (yy / hh - 0.5) ** 2) / 0.5)
    img = img * vig[..., None]
    if kind in ("lowlight", "tilt30"):
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
    return np.clip(img, 0, 255).astype(np.uint8)


def write_all(png: Path, out_dir: Path, seed: int = 11) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    page = cv2.cvtColor(cv2.imread(str(png), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    outs = []
    for i, kind in enumerate(KINDS):
        img = make(page, kind, seed + 101 * i + sum(map(ord, png.stem)))
        f = out_dir / f"{png.stem}-{kind}.jpg"
        cv2.imwrite(str(f), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 60 if kind == "lowlight" else 80])
        outs.append(f)
    return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    for f in write_all(a.image, a.out_dir, a.seed):
        print(f)


if __name__ == "__main__":
    main()
