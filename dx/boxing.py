"""Boxing: how strongly each boxer is drawn in a 64x64 frame (real or generated), and persistence metrics.

Geometry at 64x64 (measured on real frames, see scripts/02_validate_detectors.py):
  ring ropes (orange) at rows 9-10 / 54-55 and cols 11-12 / 51-52; ring interior rows 11..52, cols 13..50.
  agent boxer = white (214,214,214), opponent = black (0,0,0), canvas = green (110,156,66).
RAM: 32 agent x, 34 agent y, 33 opponent x, 35 opponent y, 17 clock, 18/19 scores (BCD).

Measure. Inside the ring every real pixel lies on the straight line canvas -> boxer colour: solid pixels at the
end of the line, anti-aliased edge pixels in between. The position along that line is the pixel's contrast
coefficient (0 = canvas, 1 = solid boxer colour). A boxer's STRENGTH is the sum of its coefficients: a soft
pixel count that falls smoothly when a generated boxer gets fainter or smaller, and that treats the white and
the black boxer alike (a hard colour threshold would not: it would cut them at different contrasts).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

ROWS = slice(11, 53)
COLS = slice(13, 51)
BG = np.array([110, 156, 66])
SOLID = {"white": np.array([214, 214, 214]), "black": np.array([0, 0, 0])}
NAMES = ("white", "black")
_DIR = {k: (v - BG).astype(np.float32) for k, v in SOLID.items()}
CONTRAST_FLOOR = 0.2   # coefficients below this count as canvas (sampler speckle up to ~15 grey levels, rounding)
CANVAS_TOL = 24        # a ring pixel is "canvas" if every channel is within this many levels of the canvas colour
CANVAS_MIN_FRAC = 0.6  # real frames: ~0.92 of the ring interior is canvas. Below this the frame is not a Boxing
                       # image any more (noise, garbage): nothing in it is counted as a boxer
RAM_OWN_X, RAM_OPP_X, RAM_OWN_Y, RAM_OPP_Y = 32, 33, 34, 35
NATIVE_ROWS, NATIVE_COLS = slice(36, 180), slice(30, 150)
# Presence thresholds in strength units. Real frames (random play): white >= 40, black >= 20. Recalibrated on
# the collected data by scripts/02_validate_detectors.py (30% of the 1st percentile of real frames), which
# writes runs/detectors/Boxing.json; these values are only the fallback.
DEFAULT_THR = {"white": 13.0, "black": 8.5}


def canvas_colour(frames: np.ndarray) -> np.ndarray:
    """The frame's own canvas colour: per-channel median of the ring interior (the boxers cover < 10% of it)."""
    x = frames[..., ROWS, COLS, :]
    return np.median(x.reshape(*x.shape[:-3], -1, 3), axis=-2).astype(np.float32)


def contrast_map(frames: np.ndarray, who: str, floor: float = CONTRAST_FLOOR, canvas: np.ndarray = None) -> np.ndarray:
    """Per-pixel contrast coefficient of one boxer inside the ring. frames (..., 64, 64, 3) uint8 -> (..., 42, 38).

    Measured against the frame's own canvas colour, so a global colour shift of a generated frame is not
    mistaken for a boxer.
    """
    x = frames[..., ROWS, COLS, :].astype(np.float32)
    canvas = canvas_colour(frames) if canvas is None else canvas
    v = _DIR[who]
    a = np.clip(((x - canvas[..., None, None, :]) @ v) / float(v @ v), 0.0, 1.0)
    return np.where(a >= floor, a, 0.0).astype(np.float32)


def _stats_block(frames: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.arange(ROWS.start, ROWS.stop, dtype=np.float32)[:, None]
    cols = np.arange(COLS.start, COLS.stop, dtype=np.float32)[None, :]
    canvas = canvas_colour(frames)
    dev = np.abs(frames[..., ROWS, COLS, :].astype(np.float32) - canvas[..., None, None, :]).max(-1)
    ok = (dev <= CANVAS_TOL).mean((-1, -2)) >= CANVAS_MIN_FRAC
    s, c = [], []
    for who in NAMES:
        a = contrast_map(frames, who, canvas=canvas)
        n = np.where(ok, a.sum((-1, -2)), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            cy, cx = (a * rows).sum((-1, -2)) / n, (a * cols).sum((-1, -2)) / n
        gone = n < 1.0
        s.append(n)
        c.append(np.stack([np.where(gone, np.nan, cy), np.where(gone, np.nan, cx)], -1))
    return np.stack(s, -1), np.stack(c, -2), ok


def boxer_stats(frames: np.ndarray, chunk: int = 2048) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """frames (..., 64, 64, 3) uint8 -> strength (..., 2), centroid (..., 2, 2) = [white, black] x [row, col],
    and canvas_ok (...) bool.

    The centroid is contrast-weighted (it also locates a faint boxer) and NaN where a boxer has strength < 1.
    canvas_ok is False for frames whose ring interior is no longer mostly canvas (noise, garbage); their boxer
    strength is reported as 0. Processed in blocks of `chunk` frames to bound memory.
    """
    lead = frames.shape[:-3]
    flat = frames.reshape(-1, *frames.shape[-3:])
    parts = [_stats_block(flat[i : i + chunk]) for i in range(0, len(flat), chunk)]
    if not parts:
        return np.zeros((*lead, 2), np.float32), np.zeros((*lead, 2, 2), np.float32), np.zeros(lead, bool)
    s = np.concatenate([p[0] for p in parts]).reshape(*lead, 2)
    c = np.concatenate([p[1] for p in parts]).reshape(*lead, 2, 2)
    ok = np.concatenate([p[2] for p in parts]).reshape(lead)
    return s.astype(np.float32), c.astype(np.float32), ok


def boxer_strength(frames: np.ndarray) -> np.ndarray:
    """Soft pixel count per boxer, (..., 2) = [white, black]. Half the contrast -> half the strength."""
    return boxer_stats(frames)[0]


def boxer_centroids(frames: np.ndarray) -> np.ndarray:
    return boxer_stats(frames)[1]


def scale_contrast(frames: np.ndarray, who: str, alpha: float) -> np.ndarray:
    """Copy of `frames` in which boxer `who` is drawn at `alpha` times its contrast (1 = unchanged, 0 = erased).

    Every pixel moves along its own canvas -> boxer line, so edges stay anti-aliased and nothing outside the
    ring changes. The other boxer is unaffected, except for a few shared edge pixels where the two touch (its
    measured strength then moves by < 3%; both checked in tests/test_equivalence.py).
    """
    out = frames.astype(np.float32).copy()
    a = contrast_map(frames, who, floor=0.0)[..., None]
    out[..., ROWS, COLS, :] -= (1.0 - alpha) * a * _DIR[who]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def foreground_energy(frames: np.ndarray) -> np.ndarray:
    """Mean absolute deviation from the nominal canvas colour inside the ring (no per-frame normalisation):
    sensitive to everything, including a drifting canvas."""
    x = frames[..., ROWS, COLS, :].astype(np.float32)
    return np.abs(x - BG).mean((-1, -2, -3))


def native_stats(native: np.ndarray) -> np.ndarray:
    """Ground truth from the native 210x160 frame: exact-colour pixel counts of the two boxers inside the ring."""
    x = native[NATIVE_ROWS, NATIVE_COLS]
    return np.array([int((x == 214).all(-1).sum()), int((x == 0).all(-1).sum())], dtype=np.int16)


NATIVE_STAT_NAMES = ["white_px", "black_px"]


def vanish_step(strength: np.ndarray, thr: float, k: int = 3) -> np.ndarray:
    """First step at which a boxer has been below `thr` for `k` consecutive frames; -1 if never.

    strength: (N, H) along N rollouts. A boxer briefly hidden behind the other one for < k frames does not
    count as vanished.
    """
    absent = strength < thr
    n, h = absent.shape
    if h < k:
        return np.full(n, -1)
    run = np.stack([absent[:, i : h - k + 1 + i] for i in range(k)], 0).all(0)  # run[:, t]: absent on t..t+k-1
    first = run.argmax(1)
    return np.where(run.any(1), first, -1)


def survival_curve(vanish: np.ndarray, horizon: int) -> np.ndarray:
    """S[t] = fraction of rollouts with no vanish event starting at or before step t."""
    t = np.arange(horizon)[None, :]
    v = np.where(vanish < 0, horizon + 1, vanish)[:, None]
    return (v > t).mean(0)


def persistence_summary(strength: np.ndarray, thr: Dict[str, float], k: int = 3) -> Dict[str, np.ndarray]:
    """strength: (N, H, 2). Returns per-boxer vanish steps, plus 'any' (either boxer)."""
    out = {}
    for i, name in enumerate(NAMES):
        out[name] = vanish_step(strength[..., i], thr[name], k)
    w, b = out["white"], out["black"]
    big = strength.shape[1] + 1
    both = np.minimum(np.where(w < 0, big, w), np.where(b < 0, big, b))
    out["any"] = np.where(both == big, -1, both)
    return out
