"""Translate a clearly separated black fighter in real Boxing sequences.

Use integer shifts in the 64x64 frame, excluding contact, clipping and left padding.
All conditions use the same eligible clips. There is no test-set calibration here.
"""

from __future__ import annotations

import numpy as np
import torch

from .boxing import BG, COLS, ROWS


def directions(pixels):
    if pixels < 1 or pixels > 8:
        raise ValueError("Use an integer displacement of 1..8 pixels.")
    return np.array([(0, pixels), (0, -pixels), (pixels, 0), (-pixels, 0)], dtype=np.int64)


def valid_frames(frames, pixels):
    """Return a T x 4 boolean array. Only copy exact RGB pixels from real recordings."""
    result = []
    for start in range(0, len(frames), 512):
        rgb = frames[start : start + 512, ROWS, COLS].astype(np.int32)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        # The sprites blend green with either (0,0,0) or (214,214,214).
        # Reject any pixel inconsistent with either color ray, allowing rounding.
        dark = (r < 110) | (g < 156) | (b < 66)
        light = (r > 110) | (g > 156) | (b > 66)
        dark_ok = (np.abs(r * 156 - g * 110) <= 2 * 156) & (np.abs(b * 156 - g * 66) <= 2 * 156)
        light_ok = (np.abs((r - 110) * 148 - (b - 66) * 104) <= 296) & (
            np.abs((g - 156) * 148 - (b - 66) * 58) <= 296
        )
        valid = ~((dark & light) | (dark & ~dark_ok) | (light & ~light_ok)).any((1, 2))
        valid &= ((g < 80).sum((1, 2)) >= 10) & ((b > 140).sum((1, 2)) >= 10)
        # One-pixel clearance around the other fighter before and after translation.
        pad = np.pad(light, ((0, 0), (1, 1), (1, 1)))
        h, w = dark.shape[1:]
        avoid = np.logical_or.reduce([pad[:, i : i + h, j : j + w] for i in range(3) for j in range(3)])
        valid &= ~(dark & avoid).any((1, 2))
        choices = []
        for dy, dx in directions(pixels):
            safe = valid.copy()
            if dy:
                safe &= ~dark[:, -dy if dy > 0 else 0 : None if dy > 0 else -dy, :].any((1, 2))
            if dx:
                safe &= ~dark[:, :, -dx if dx > 0 else 0 : None if dx > 0 else -dx].any((1, 2))
            moved = np.roll(dark, (dy, dx), (1, 2))
            choices.append(safe & ~(moved & avoid).any((1, 2)))
        result.append(np.stack(choices, 1))
    return np.concatenate(result)


def valid_windows(episodes, length, pixels):
    """One candidate index per episode. Never combine observations across episodes."""
    tables = []
    for episode in episodes:
        if len(episode["obs"]) < length:
            tables.append(np.empty((0, 4), dtype=bool))
            continue
        frame_ok = valid_frames(episode["obs"], pixels)
        tables.append(np.lib.stride_tricks.sliding_window_view(frame_ok, length, axis=0).all(-1))
    return tables


def plan(tables, ep, starts, pixels, seed, step, probability):
    """A deterministic edit plan independent of the sampler and PyTorch RNG."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, 6672]))
    eligible = np.array(
        [
            table[t] if 0 <= t < len(table) else [False] * 4
            for table, t in zip((tables[e] for e in ep), starts)
        ],
        dtype=bool,
    )
    pick = np.where(eligible, rng.random(eligible.shape), -1.0).argmax(1)
    keep = eligible.any(1)
    use = keep & (rng.random(len(ep)) < probability)
    delta = directions(pixels)[pick]
    delta[~use] = 0
    return delta, keep


@torch.no_grad()
def translate(obs, delta):
    """B,T,3,64,64 in [-1,1]. Call only with validated integer shifts from plan()."""
    n, t, _, _, _ = obs.shape
    out = obs.clone()
    x = obs[:, :, :, ROWS, COLS]
    h, w = x.shape[-2:]
    bg = (torch.as_tensor(BG, device=x.device, dtype=x.dtype) / 255 * 2 - 1).view(1, 1, 3, 1, 1)
    dark = (x < bg - 1 / 255).any(2, keepdim=True)
    offsets = torch.as_tensor(delta, dtype=torch.long, device=x.device)
    rows = torch.arange(h, device=x.device)[None, :, None] - offsets[:, 0, None, None]
    cols = torch.arange(w, device=x.device)[None, None, :] - offsets[:, 1, None, None]
    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    # A masked gather has no wrap-around, even at the ring boundary.
    index = (rows.clamp(0, h - 1) * w + cols.clamp(0, w - 1)).view(n, 1, 1, h * w)

    def gather(a):
        return a.flatten(-2).gather(-1, index.expand(n, t, a.size(2), -1)).view_as(a)

    paste = gather(dark) & inside[:, None, None]
    out[:, :, :, ROWS, COLS] = torch.where(paste, gather(x), torch.where(dark, bg, x))
    return out


def training_pair(obs, delta, arm):
    """A context copy and an independent tensor of supervised targets.

    At K=1, observation 4 is target 1 AND an input for target 2. In the
    mismatched arm these two roles must see different pixels.
    """
    if arm == "clean":
        return obs, obs
    if arm not in ("aligned", "mismatch"):
        raise ValueError(arm)
    moved = translate(obs, delta)
    return moved, moved if arm == "aligned" else obs
