"""Next-frame sampling and rollouts under three context regimes.

`sample_next` reproduces DIAMOND's DiffusionSampler.sample step for step (tests/test_equivalence.py checks
bit-equality), and adds two things the official class does not have: an explicit initial-noise tensor (so
conditions can be compared on identical noise) and optional extra conditioning (`mem`).

Context regimes for `rollout` (H frames after a real 4-frame context):
  'sampled'  inference: every frame is sampled from noise and fed back as context (compounding possible)
  'gt'       teacher forcing: every frame is sampled from noise given the REAL last 4 frames (no feedback)
  'recon'    training-style feedback, extended to H steps: each fed-back frame is the one-step denoised
             reconstruction of the REAL next frame noised at sigma (sigma ~ training distribution, or fixed).
             With DIAMOND's `num_autoregressive_steps: 1` the model sees exactly one such frame in training.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor
from torch.distributions.categorical import Categorical

from . import common  # noqa: F401

from models.diffusion.diffusion_sampler import build_sigmas  # noqa: E402  (official)


@dataclass
class SamplerOpts:
    num_steps: int = 3
    sigma_min: float = 2e-3
    sigma_max: float = 5.0
    rho: int = 7
    order: int = 1
    s_churn: float = 0.0
    s_tmin: float = 0.0
    s_tmax: float = float("inf")
    s_noise: float = 1.0
    # 'official': x_init ~ N(0, I), as in DIAMOND's code.  'sigma_max': x_init ~ N(0, sigma_max^2 I), the
    # EDM convention that matches what the denoiser saw at sigma_max during training (x0 + sigma * eps).
    init_scale: str = "official"

    @classmethod
    def from_official(cls, sc, **kw) -> "SamplerOpts":
        return cls(num_steps=sc.num_steps_denoising, sigma_min=sc.sigma_min, sigma_max=sc.sigma_max, rho=sc.rho,
                   order=sc.order, s_churn=sc.s_churn, s_tmin=sc.s_tmin, s_tmax=sc.s_tmax, s_noise=sc.s_noise, **kw)


VARIANTS = {
    "official": {},
    "init_sigma": dict(init_scale="sigma_max"),
    "n1": dict(num_steps=1),
    "n10": dict(num_steps=10),
    "n10_init_sigma": dict(num_steps=10, init_scale="sigma_max"),
    "heun": dict(order=2),
    "churn": dict(s_churn=1.0, num_steps=10),
}


def _denoise(denoiser, x, sigma, obs, act, mem):
    if mem is None:
        return denoiser.denoise(x, sigma, obs, act)
    return denoiser.denoise(x, sigma, obs, act, mem=mem)


@torch.no_grad()
def sample_next(denoiser, opts: SamplerOpts, prev_obs: Tensor, prev_act: Tensor, noise: Optional[Tensor] = None,
                mem: Optional[Tensor] = None, generator: Optional[torch.Generator] = None) -> Tensor:
    """prev_obs (B, L, 3, H, W) float in [-1, 1], prev_act (B, L) long -> next frame (B, 3, H, W)."""
    device = prev_obs.device
    b, t, c, h, w = prev_obs.size()
    obs = prev_obs.reshape(b, t * c, h, w)
    sigmas = build_sigmas(opts.num_steps, opts.sigma_min, opts.sigma_max, opts.rho, device)
    s_in = torch.ones(b, device=device)
    gamma_ = min(opts.s_churn / (len(sigmas) - 1), 2**0.5 - 1)
    x = noise if noise is not None else torch.randn(b, c, h, w, device=device, generator=generator)
    if opts.init_scale == "sigma_max":
        x = x * sigmas[0]
    else:
        assert opts.init_scale == "official", opts.init_scale
    for sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        gamma = gamma_ if opts.s_tmin <= sigma <= opts.s_tmax else 0
        sigma_hat = sigma * (gamma + 1)
        if gamma > 0:
            eps = torch.randn(x.shape, device=device, generator=generator) * opts.s_noise
            x = x + eps * (sigma_hat**2 - sigma**2) ** 0.5
        denoised = _denoise(denoiser, x, sigma, obs, prev_act, mem)
        d = (x - denoised) / sigma_hat
        dt = next_sigma - sigma_hat
        if opts.order == 1 or next_sigma == 0:
            x = x + d * dt
        else:
            x_2 = x + d * dt
            denoised_2 = _denoise(denoiser, x_2, next_sigma * s_in, obs, prev_act, mem)
            d_2 = (x_2 - denoised_2) / next_sigma
            x = x + (d + d_2) / 2 * dt
    return x


@dataclass
class SigmaDist:
    """DIAMOND's training noise distribution: log-normal, clipped (config: denoiser.sigma_distribution)."""

    loc: float = -0.4
    scale: float = 1.2
    sigma_min: float = 2e-3
    sigma_max: float = 20.0

    def sample(self, n: int, device, generator=None) -> Tensor:
        s = torch.randn(n, device=device, generator=generator) * self.scale + self.loc
        return s.exp().clip(self.sigma_min, self.sigma_max)


@torch.no_grad()
def reconstruct(denoiser, target: Tensor, sigma: Tensor, prev_obs: Tensor, prev_act: Tensor, generator=None,
                mem: Optional[Tensor] = None) -> Tensor:
    """One-step denoised reconstruction of `target` noised at `sigma`: the frame DIAMOND feeds back in training."""
    b, c, _, _ = target.shape
    device = target.device
    off = denoiser.cfg.sigma_offset_noise * torch.randn(b, c, 1, 1, device=device, generator=generator)
    noisy = target + off + torch.randn(target.shape, device=device, generator=generator) * sigma.reshape(b, 1, 1, 1)
    return _denoise(denoiser, noisy, sigma, prev_obs.reshape(b, -1, *target.shape[-2:]), prev_act, mem)


@torch.no_grad()
def rollout(denoiser, opts: SamplerOpts, ctx_obs: Tensor, acts: Tensor, horizon: int, mode: str = "sampled",
            gt_future: Optional[Tensor] = None, recon_sigma="train", sigma_dist: Optional[SigmaDist] = None,
            seed: int = 0, mem_provider=None, policy=None) -> Tensor:
    """Generate `horizon` frames after the real context.

    ctx_obs (B, L, 3, H, W): real frames s-L+1..s.     acts (B, L + horizon - 1): actions at frames s-L+1..s+horizon-1
    gt_future (B, horizon, 3, H, W): real frames s+1..s+horizon (needed for 'gt' and 'recon').
    policy: optional actor-critic; if given ('sampled' mode only) it picks the actions from the generated
            frames instead of replaying `acts` (its LSTM is burnt in on the context, as in DIAMOND).
    Returns float frames (B, horizon, 3, H, W) on the k/255 grid.
    """
    assert mode in ("sampled", "gt", "recon")
    device = ctx_obs.device
    b, L = ctx_obs.shape[:2]
    g = torch.Generator(device=device).manual_seed(seed)
    buf = ctx_obs.clone()
    acts = acts.clone()
    out = []
    if mode in ("gt", "recon"):
        assert gt_future is not None and gt_future.size(1) >= horizon
        real = torch.cat((ctx_obs, gt_future[:, :horizon]), 1)
    if mode == "recon" and sigma_dist is None:
        sigma_dist = SigmaDist()
    if policy is not None:
        assert mode == "sampled"
        hx = torch.zeros(b, policy.lstm_dim, device=device)
        cx = torch.zeros(b, policy.lstm_dim, device=device)
        for i in range(L):
            _, _, (hx, cx) = policy.predict_act_value(ctx_obs[:, i], (hx, cx))
    for j in range(horizon):
        a = acts[:, j : j + L]
        mem = mem_provider.current() if mem_provider is not None else None
        if mode == "gt":
            x = sample_next(denoiser, opts, real[:, j : j + L], a, mem=mem, generator=g)
        elif mode == "sampled":
            x = sample_next(denoiser, opts, buf, a, mem=mem, generator=g)
        else:
            sig = sigma_dist.sample(b, device, g) if recon_sigma == "train" else torch.full((b,), float(recon_sigma), device=device)
            x = reconstruct(denoiser, real[:, j + L], sig, buf, a, generator=g, mem=mem)
        out.append(x)
        if mem_provider is not None:
            prev = real[:, j + L - 1] if mode == "gt" else buf[:, -1]
            new = real[:, j + L] if mode == "gt" else x
            mem_provider.step(prev, a[:, -1], new)
        if mode != "gt":
            buf = torch.cat((buf[:, 1:], x[:, None]), 1)
        if policy is not None and j + L < acts.size(1):
            logits, _, (hx, cx) = policy.predict_act_value(x, (hx, cx))
            acts[:, j + L] = Categorical(logits=logits).sample()
    return torch.stack(out, 1)
