"""Pong: pixel detectors (64x64 frames, real or generated), emulator ground truth, and serve-pause labels.

Geometry at 64x64 (measured on real frames, see scripts/02_validate_detectors.py):
  rows 8-9  top wall (white), rows 59-63 bottom wall, playfield rows 11..58
  opponent paddle (orange) in cols 6-7, agent paddle (green) in cols 56-57, ball = whitish blob.
RAM (128 bytes): 49 ball_x, 54 ball_y, 50 opponent paddle y, 51 agent paddle y, 13/14 scores,
  11 = serve timer: set to ~63 on the raw frame a point is scored, -1 per raw frame, ball returns at 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

ROWS = slice(11, 59)          # playfield rows in the 64x64 frame
OPP_COLS = slice(5, 9)        # opponent (left, orange) paddle columns
OWN_COLS = slice(55, 59)      # agent (right, green) paddle columns
ORANGE = np.array([213, 130, 74])
GREEN = np.array([92, 186, 92])
RAM_BALL_Y, RAM_OPP_Y, RAM_OWN_Y, RAM_TIMER = 54, 50, 51, 11
NATIVE_ROWS = slice(34, 194)  # playfield rows in the native 210x160 frame


def ball_count(frames: np.ndarray) -> np.ndarray:
    """Number of whitish playfield pixels per frame. frames: uint8 (..., 64, 64, 3) -> int (...)."""
    pf = frames[..., ROWS, :, :].astype(np.int16)
    m = (pf[..., 2] > 100) & (pf[..., 0] > 150) & (pf[..., 1] > 120)
    return m.sum((-1, -2))


def ball_present(frames: np.ndarray) -> np.ndarray:
    return ball_count(frames) > 0


def _paddle(frames: np.ndarray, cols: slice, colour: np.ndarray):
    pf = frames[..., ROWS, cols, :].astype(np.int16)
    m = np.abs(pf - colour).sum(-1) < 90
    cnt = m.sum((-1, -2))
    rows = np.arange(ROWS.start, ROWS.stop)
    y = (m.sum(-1) * rows).sum(-1) / np.maximum(cnt, 1)
    return np.where(cnt > 0, y, -1.0), cnt


def opp_paddle(frames: np.ndarray):
    """(y, pixel_count) of the opponent paddle; y = -1 when it is off screen."""
    return _paddle(frames, OPP_COLS, ORANGE)


def own_paddle(frames: np.ndarray):
    return _paddle(frames, OWN_COLS, GREEN)


def native_stats(native: np.ndarray) -> np.ndarray:
    """Ground truth from the native 210x160 frame: [number of exact-white ball pixels in the playfield]."""
    return np.array([int((native[NATIVE_ROWS] == 236).all(-1).sum())], dtype=np.int16)


NATIVE_STAT_NAMES = ["ball_px"]


@dataclass
class Pause:
    """One serve pause. Frame indices are positions in the episode's obs array.

    p:  index of the scoring transition (rew[p] != 0); frame p+1 is the first frame after the point.
    r:  first frame >= p+3 in which the ball is visible again (the serve).
    The pause frames are p+1 .. r-1; elapsed(f) = f - (p+1); time-to-serve(f) = r - f.
    """

    p: int
    r: int
    scorer: int  # +1 agent scored, -1 opponent scored

    @property
    def delay(self) -> int:
        return self.r - self.p


def find_pauses(rew: np.ndarray, present: np.ndarray, max_delay: int = 24) -> List[Pause]:
    """Serve pauses of one episode from the reward stream and a per-frame ball-present flag."""
    T = len(present)
    pauses = []
    for p in np.nonzero(rew)[0]:
        r = None
        for f in range(p + 3, min(T, p + 1 + max_delay)):
            if present[f]:
                r = f
                break
        if r is not None:
            pauses.append(Pause(int(p), int(r), int(np.sign(rew[p]))))
    return pauses


def frame_labels(rew: np.ndarray, present: np.ndarray, clip: int = 31) -> Dict[str, np.ndarray]:
    """Per-frame labels for one episode.

    in_pause[f]  True for frames p+1..r-1 of a pause
    elapsed[f]   f-(p+1) inside a pause, else -1
    tts[f]       r-f inside a pause, else -1  (tts == 1  <=>  the ball is back in the next frame)
    since[f]     frames since the last point, clipped to `clip` (clip before the first point): oracle clock
    pause_id[f]  index into find_pauses(...) or -1
    """
    T = len(present)
    in_pause = np.zeros(T, bool)
    elapsed = np.full(T, -1, np.int16)
    tts = np.full(T, -1, np.int16)
    pause_id = np.full(T, -1, np.int32)
    since = np.full(T, clip, np.int16)
    last = None
    pts = set(np.nonzero(rew)[0].tolist())
    for f in range(T):
        if (f - 1) in pts:
            last = f
        if last is not None:
            since[f] = min(f - last, clip)
    pauses = find_pauses(rew, present)
    for i, pa in enumerate(pauses):
        fs = np.arange(pa.p + 1, pa.r)
        in_pause[fs] = True
        elapsed[fs] = fs - (pa.p + 1)
        tts[fs] = pa.r - fs
        pause_id[fs] = i
    return dict(in_pause=in_pause, elapsed=elapsed, tts=tts, since=since, pause_id=pause_id)


def serve_frame(frames: np.ndarray, first: int = 2) -> np.ndarray:
    """Index of the first generated frame (>= `first`) in which the ball is visible; -1 if never.

    frames: uint8 (N, H, 64, 64, 3) dream frames. Index 0 is the first generated frame.
    """
    pres = ball_present(frames)
    pres[:, :first] = False
    idx = pres.argmax(1)
    return np.where(pres.any(1), idx, -1)
