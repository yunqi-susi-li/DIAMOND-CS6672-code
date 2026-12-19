"""Memory-conditioned denoiser: DIAMOND's U-Net with one extra conditioning input.

DIAMOND conditions every ResBlock (AdaGroupNorm) on  cond = MLP(noise_emb + act_emb).
Here:                                                 cond = MLP(noise_emb + act_emb + mem_emb(mem)).
`mem` is either an integer clock (frames since the last point, 'tau') or a recurrent state vector of
DIAMOND's own LSTMs ('vec'). The new embedding is zero-initialised, so a freshly built MemDenoiser loaded
with the official weights computes exactly the official function; fine-tuning then decides whether to use it.
(EDELINE injects its Mamba hidden state through the same normalisation route, plus cross-attention.)
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from . import common  # noqa: F401

from models.diffusion.denoiser import Conditioners, Denoiser, DenoiserConfig  # noqa: E402  (official)
from models.diffusion.inner_model import InnerModel, InnerModelConfig  # noqa: E402  (official)

NUM_BINS = 32  # clock values 0..31; 31 = "31 or more frames since the last point / no point yet"


class MemInnerModel(InnerModel):
    def __init__(self, cfg: InnerModelConfig, mem_kind: str, mem_dim: int = 0) -> None:
        super().__init__(cfg)
        self.mem_kind = mem_kind
        if mem_kind == "tau":
            self.mem_emb = nn.Embedding(NUM_BINS, cfg.cond_channels)
            nn.init.zeros_(self.mem_emb.weight)
        elif mem_kind == "vec":
            self.mem_proj = nn.Linear(mem_dim, cfg.cond_channels)
            nn.init.zeros_(self.mem_proj.weight)
            nn.init.zeros_(self.mem_proj.bias)
            self.register_buffer("mem_mean", torch.zeros(mem_dim))
            self.register_buffer("mem_std", torch.ones(mem_dim))
        else:
            raise ValueError(mem_kind)

    def embed_mem(self, mem: Tensor) -> Tensor:
        if self.mem_kind == "tau":
            return self.mem_emb(mem.long().clamp(0, NUM_BINS - 1))
        return self.mem_proj(((mem.float() - self.mem_mean) / self.mem_std).clamp(-6, 6))

    def forward(self, noisy_next_obs: Tensor, c_noise: Tensor, obs: Tensor, act: Tensor, mem: Optional[Tensor] = None) -> Tensor:
        cond_in = self.noise_emb(c_noise) + self.act_emb(act)
        if mem is not None:
            cond_in = cond_in + self.embed_mem(mem)
        cond = self.cond_proj(cond_in)
        x = self.conv_in(torch.cat((obs, noisy_next_obs), dim=1))
        x, _, _ = self.unet(x, cond)
        return self.conv_out(F.silu(self.norm_out(x)))


class MemDenoiser(Denoiser):
    def __init__(self, cfg: DenoiserConfig, mem_kind: str, mem_dim: int = 0) -> None:
        super().__init__(cfg)
        self.inner_model = MemInnerModel(cfg.inner_model, mem_kind, mem_dim)
        self.mem_kind, self.mem_dim = mem_kind, mem_dim

    def compute_model_output(self, noisy_next_obs: Tensor, obs: Tensor, act: Tensor, cs: Conditioners, mem: Optional[Tensor] = None) -> Tensor:
        return self.inner_model(noisy_next_obs * cs.c_in, cs.c_noise, obs / self.cfg.sigma_data, act, mem)

    @torch.no_grad()
    def denoise(self, noisy_next_obs: Tensor, sigma: Tensor, obs: Tensor, act: Tensor, mem: Optional[Tensor] = None) -> Tensor:
        cs = self.compute_conditioners(sigma)
        return self.wrap_model_output(noisy_next_obs, self.compute_model_output(noisy_next_obs, obs, act, cs, mem), cs)

    @classmethod
    def from_official(cls, denoiser: Denoiser, mem_kind: str, mem_dim: int = 0) -> "MemDenoiser":
        m = cls(denoiser.cfg, mem_kind, mem_dim).to(denoiser.device)
        missing, unexpected = m.load_state_dict(denoiser.state_dict(), strict=False)
        assert not unexpected and all(k.startswith("inner_model.mem_") for k in missing), (missing, unexpected)
        return m


MEM_SOURCES = ("tau", "ac", "re", "acre")


def mem_kind_dim(source: str, state_dim: int = 1024):
    return ("tau", 0) if source == "tau" else ("vec", state_dim * (2 if source == "acre" else 1))


class MemBank:
    """Per-frame memory signals on recorded episodes, for training (teacher-forced memory)."""

    def __init__(self, source: str, since: List[np.ndarray], states: Optional[List[Dict[str, np.ndarray]]], device) -> None:
        self.source, self.device = source, device
        self.since = since    # per episode (T,) int: frames since the last point, clipped
        self.states = states  # per episode dict(ac=(T,1024) f16, re=(T,1024) f16) or None

    def vec(self, e: int, t: int) -> np.ndarray:
        s = self.states[e]
        if self.source == "ac":
            return s["ac"][t]
        if self.source == "re":
            return s["re"][t]
        return np.concatenate((s["ac"][t], s["re"][t]))

    def get(self, ep_idx: np.ndarray, t: np.ndarray) -> Tensor:
        """Memory available at frame t of each episode (t < 0: left padding -> 'no information')."""
        if self.source == "tau":
            v = [int(self.since[e][tt]) if tt >= 0 else NUM_BINS - 1 for e, tt in zip(ep_idx, t)]
            return torch.tensor(v, dtype=torch.long, device=self.device)
        d = self.states[0]["ac"].shape[1] * (2 if self.source == "acre" else 1)
        v = np.stack([self.vec(int(e), int(tt)) if tt >= 0 else np.zeros(d, np.float16) for e, tt in zip(ep_idx, t)])
        return torch.from_numpy(v.astype(np.float32)).to(self.device)

    def stats(self, n: int = 20000, seed: int = 0):
        rng = np.random.default_rng(seed)
        e = rng.integers(0, len(self.states), n)
        t = np.array([rng.integers(0, len(self.states[i]["ac"])) for i in e])
        x = self.get(e, t)
        return x.mean(0), x.std(0).clamp_min(1e-3)


class TauProvider:
    """Clock for a dream: frames since the last point at the last context frame, then +1 per generated frame."""

    def __init__(self, tau0: Tensor, shift: int = 0) -> None:
        self.tau = tau0.long() + shift

    def current(self) -> Tensor:
        return self.tau.clamp(0, NUM_BINS - 1)

    def step(self, prev: Tensor, act: Tensor, new: Tensor) -> None:
        self.tau = self.tau + 1


class LstmProvider:
    """DIAMOND's own LSTMs, started from given states and then run on the frames the dream generates."""

    def __init__(self, agent, source: str, ac_state: Tensor, re_state: Tensor, decode=None, shift: int = 0) -> None:
        self.ac, self.re, self.source = agent.actor_critic, agent.rew_end_model, source
        d = self.ac.lstm_dim
        self.ach, self.acc = ac_state[:, :d].float().clone(), ac_state[:, d:].float().clone()
        self.reh, self.rec = re_state[:, :d].float().clone(), re_state[:, d:].float().clone()
        self.decode, self.shift = decode, shift  # decode: probe mapping a state to clock logits (LSTM-decoded time)

    def state(self) -> Tensor:
        ac = torch.cat((self.ach, self.acc), 1)
        re = torch.cat((self.reh, self.rec), 1)
        return {"ac": ac, "re": re, "acre": torch.cat((ac, re), 1)}[self.source]

    def current(self) -> Tensor:
        if self.decode is None:
            return self.state()
        return (self.decode(self.state()).argmax(1) + self.shift).clamp(0, NUM_BINS - 1)

    @torch.no_grad()
    def step(self, prev: Tensor, act: Tensor, new: Tensor) -> None:
        if self.source in ("ac", "acre"):
            self.ach, self.acc = self.ac.lstm(self.ac.encoder(new).flatten(1), (self.ach, self.acc))
        if self.source in ("re", "acre"):
            f = self.re.encoder(torch.cat((prev, new), 1), self.re.act_emb(act)).flatten(1)
            _, (h, c) = self.re.lstm(f[:, None], (self.reh[None], self.rec[None]))
            self.reh, self.rec = h[0], c[0]


def load_trained_denoiser(agent, path):
    """Load a checkpoint written by scripts/train_denoiser.py. Returns (denoiser, meta); the denoiser is a
    MemDenoiser when the run used memory conditioning, else the agent's own (official) Denoiser."""
    sd = torch.load(path, map_location=agent.device, weights_only=False)
    meta = sd.get("meta", {})
    src = meta.get("mem", "none")
    if src == "none":
        den = agent.denoiser
    else:
        kind, dim = mem_kind_dim(src, 2 * agent.actor_critic.lstm_dim)
        den = MemDenoiser(agent.denoiser.cfg, kind, dim).to(agent.device)
    den.load_state_dict(sd["denoiser"])
    den.eval()
    for p in den.parameters():
        p.requires_grad_(False)
    return den, meta


def load_clock_decoder(path, device):
    """Linear probe (LSTM state -> frames since the last point) fitted by scripts/d1_10_probe_elapsed.py."""
    from .probes import VecProbe

    d = torch.load(path, map_location=device, weights_only=False)
    m = VecProbe(d["dim"], d["n_classes"], d["kind"], torch.zeros(d["dim"]), torch.ones(d["dim"])).to(device)
    m.load_state_dict(d["state_dict"])
    return m.eval(), d["source"]
