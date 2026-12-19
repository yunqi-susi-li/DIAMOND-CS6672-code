"""Episode storage (one .npz per episode, uint8 frames + emulator RAM) and segment sampling for training.

Episode arrays (T = number of agent steps):
  obs (T,64,64,3) uint8   frame seen BEFORE act[t]        act (T,) int16
  rew (T,) float32        reward of transition t          end/trunc (T,) uint8
  ram (T,128) uint8       emulator RAM when obs[t] was rendered
  nat (T,k) int16         game-specific ground truth from the native-resolution frame
  is_random (T,) bool     True where the action was replaced by a uniform random one
  final_obs (64,64,3)     the true last frame (after the last action);  eps: per-episode epsilon
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from . import common
from .common import RUNS, to_float

from data import Batch, SegmentId  # noqa: E402  (official)


def data_dir(game: str, split: str) -> Path:
    return RUNS / "data" / game / split


def save_episode(directory: Path, ep_id: int, ep: Dict[str, np.ndarray]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ep_{ep_id:05d}.npz"
    tmp = directory / f".ep_{ep_id:05d}.tmp.npz"
    np.savez_compressed(tmp, **ep)
    tmp.replace(path)
    return path


def load_episodes(game: str, split: str, max_episodes: Optional[int] = None) -> List[Dict[str, np.ndarray]]:
    d = data_dir(game, split)
    files = sorted(d.glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"no episodes in {d}; run scripts/01_collect.py first")
    eps = []
    for f in files[:max_episodes]:
        with np.load(f) as z:
            ep = {k: z[k] for k in z.files}
        ep["id"] = int(f.stem.split("_")[1])
        eps.append(ep)
    return eps


@dataclass
class SegmentBatch:
    batch: Batch            # official Batch, tensors on device, obs float in [-1, 1]
    ep_idx: np.ndarray      # (B,) index into the episode list
    starts: np.ndarray      # (B,) start timestep of each segment (may be negative: left padding)


class SegmentSampler:
    """Uniform-over-timesteps segment sampler replicating DIAMOND's BatchSampler for a static dataset:
    pick an episode with probability proportional to its length, a timestep t uniformly, then a window of
    `seq_len` frames that contains t and ends at or before the episode end; windows that start before the
    episode are left-padded with zeros and flagged in mask_padding (targets there are excluded from the loss).
    """

    def __init__(self, episodes: List[Dict[str, np.ndarray]], device: torch.device, seed: int = 0) -> None:
        self.eps = episodes
        self.lengths = np.array([len(e["act"]) for e in episodes])
        self.device = device
        self.rng = np.random.default_rng(seed)

    def sample(self, batch_size: int, seq_len: int) -> SegmentBatch:
        p = self.lengths / self.lengths.sum()
        ep_idx = self.rng.choice(len(self.eps), size=batch_size, replace=True, p=p)
        t = self.rng.integers(0, self.lengths[ep_idx])
        stops = np.minimum(self.lengths[ep_idx], t + 1 + self.rng.integers(0, seq_len, size=batch_size))
        starts = stops - seq_len
        return self.make(ep_idx, starts, seq_len)

    def make(self, ep_idx: np.ndarray, starts: np.ndarray, seq_len: int) -> SegmentBatch:
        b = len(ep_idx)
        obs = np.zeros((b, seq_len, 64, 64, 3), np.uint8)
        act = np.zeros((b, seq_len), np.int64)
        rew = np.zeros((b, seq_len), np.float32)
        end = np.zeros((b, seq_len), np.int64)
        trunc = np.zeros((b, seq_len), np.int64)
        mask = np.zeros((b, seq_len), bool)
        for i, (e, s) in enumerate(zip(ep_idx, starts)):
            ep = self.eps[e]
            lo, hi = max(0, s), min(len(ep["act"]), s + seq_len)
            a, z = lo - s, hi - s
            obs[i, a:z] = ep["obs"][lo:hi]
            act[i, a:z] = ep["act"][lo:hi]
            rew[i, a:z] = ep["rew"][lo:hi]
            end[i, a:z] = ep["end"][lo:hi]
            trunc[i, a:z] = ep["trunc"][lo:hi]
            mask[i, a:z] = True
        obs_f = to_float(torch.from_numpy(obs).to(self.device))
        # official make_segment pads with zeros in float space ([-1,1]); padded frames are 0.0 there
        m = torch.from_numpy(mask).to(self.device)
        obs_f = obs_f * m[:, :, None, None, None]
        batch = Batch(
            obs=obs_f,
            act=torch.from_numpy(act).to(self.device),
            rew=torch.from_numpy(rew).to(self.device),
            end=torch.from_numpy(end).to(self.device),
            trunc=torch.from_numpy(trunc).to(self.device),
            mask_padding=m,
            info=[{} for _ in range(b)],
            segment_ids=[SegmentId(int(e), int(max(0, s)), int(s + seq_len)) for e, s in zip(ep_idx, starts)],
        )
        return SegmentBatch(batch, np.asarray(ep_idx), np.asarray(starts))


def gather_windows(episodes, ep_idx: np.ndarray, t_end: np.ndarray, length: int, device, key: str = "obs", pad: bool = False):
    """Windows of `length` consecutive steps ending at (and including) t_end, per (episode, t_end) pair.

    All windows must lie inside their episode, unless pad=True (2026-12-10, for contexts longer than 4 frames):
    then the part before the episode is filled as in training (SegmentSampler.make / official make_segment):
    frames 0.0 in float space, actions 0. Returns float obs (N, length, 3, 64, 64) for key='obs',
    else a LongTensor (N, length).
    """
    out, n_pad = [], []
    for e, t in zip(ep_idx, t_end):
        lo = int(t) - length + 1
        assert lo >= 0 or pad, "window starts before the episode"
        a = episodes[int(e)][key][max(lo, 0) : int(t) + 1]
        if lo < 0:
            a = np.concatenate((np.zeros((-lo,) + a.shape[1:], a.dtype), a))
        out.append(a)
        n_pad.append(max(0, -lo))
    arr = np.stack(out)
    if key == "obs":
        x = to_float(torch.from_numpy(arr).to(device))
        if any(n_pad):
            keep = torch.ones(x.shape[:2], device=x.device)
            for i, k in enumerate(n_pad):
                keep[i, :k] = 0
            x = x * keep[:, :, None, None, None]
        return x
    return torch.from_numpy(arr.astype(np.int64)).to(device)


__all__ = ["data_dir", "save_episode", "load_episodes", "SegmentSampler", "SegmentBatch", "gather_windows", "common"]
