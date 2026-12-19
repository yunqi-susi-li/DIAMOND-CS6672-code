"""Denoiser loss with a selectable training-time context ("feedback") regime.

Mirrors official Denoiser.forward line by line; the only degrees of freedom are what is written back into
the context after each target, and optional memory conditioning:

  feedback='none'     nothing is written back: every context is ground truth (pure teacher forcing)
  feedback='recon'    the one-step denoised reconstruction of the noised REAL target is written back
                      (DIAMOND's strategy; with ar_steps=1 this is the official loss, bit for bit)
  feedback='sampled'  an inference-style sample (pure noise -> 3 Euler steps, no gradient) is written back,
                      while the regression target stays the recorded next frame ("self-rollout", cf. Self Forcing's
                      rollout-in-training, but keeping the frame-wise denoising objective)

All three regimes see the same segments and the same number of targets (ar_steps + 1 per segment), so runs
that differ only in `feedback` are matched in data, targets and compute per step (except the extra no-grad
sampling of 'sampled').

Follow-up of 2026-11-30, two more options (the defaults leave the three regimes above exactly as they were):

  feedback='mixed'    per segment: with probability mix_p the fed-back frames are inference-style samples (as
                      'sampled'), otherwise the recorded frames stay in the context (as 'none')
  ctx_noise_max=S     noise augmentation of the context (after GameNGen): Gaussian noise is added to the context
                      frames the model sees, one level per sample drawn from U(0, S), in frame units ([-1, 1]).
                      Target and context stay the recorded pair. Unlike GameNGen the level is not given to the model.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from . import common  # noqa: F401
from .ctxcond import context_len
from .sampling import SamplerOpts, sample_next

FEEDBACKS = ("none", "recon", "sampled", "mixed")


def denoiser_loss(denoiser, batch, feedback: str = "recon", sampler_opts: Optional[SamplerOpts] = None,
                  mem_fn: Optional[Callable[[int], Tensor]] = None, ctx_noise_max: float = 0.0, mix_p: float = 0.5,
                  context_obs=None, target_obs=None):
    """batch: official Batch with obs (B, n + 1 + ar_steps, 3, H, W), n = context length of the denoiser.
    mem_fn(i) -> memory for the i-th context."""
    assert feedback in FEEDBACKS
    n = context_len(denoiser)   # 4 for the official model; K for --context K; 22 for --framepack (2026-12-10)
    seq_length = batch.obs.size(1) - n
    if (context_obs is None) != (target_obs is None):
        raise ValueError("Supply both context and target tensors for the alignment intervention.")
    if context_obs is not None:
        if feedback != "none" or ctx_noise_max or context_obs.shape != batch.obs.shape or target_obs.shape != batch.obs.shape:
            raise ValueError("Alignment requires unnoised teacher forcing with two full sequences.")
    all_obs = batch.obs.clone() if context_obs is None else context_obs
    labels = batch.obs if target_obs is None else target_obs
    use_sampled = None
    if feedback == "mixed":  # decided once per segment: self-rollout (True) or teacher forcing (False)
        use_sampled = torch.rand(all_obs.size(0), device=all_obs.device) < mix_p
    loss = 0
    per_step = []
    for i in range(seq_length):
        obs = all_obs[:, i : n + i]
        next_obs = labels[:, n + i]   # also used to construct the noisy diffusion input
        act = batch.act[:, i : n + i]
        mask = batch.mask_padding[:, n + i]

        b, t, c, h, w = obs.shape
        obs_in = obs
        if ctx_noise_max > 0:  # the model sees a noised context; `obs` itself (and the target) stay untouched
            level = torch.rand(b, 1, 1, 1, 1, device=obs.device) * ctx_noise_max
            is_frame = batch.mask_padding[:, i : n + i, None, None, None]  # left padding stays zero
            obs_in = obs + level * torch.randn_like(obs) * is_frame
        obs_flat = obs_in.reshape(b, t * c, h, w)

        sigma = denoiser.sample_sigma_training(b, denoiser.device)
        noisy_next_obs = denoiser.apply_noise(next_obs, sigma, denoiser.cfg.sigma_offset_noise)

        cs = denoiser.compute_conditioners(sigma)
        if mem_fn is None:
            mem = None
            model_output = denoiser.compute_model_output(noisy_next_obs, obs_flat, act, cs)
        else:
            mem = mem_fn(i)
            model_output = denoiser.compute_model_output(noisy_next_obs, obs_flat, act, cs, mem)

        target = (next_obs - cs.c_skip * noisy_next_obs) / cs.c_out
        step_loss = F.mse_loss(model_output[mask], target[mask]) if mask.any() else model_output.sum() * 0
        loss = loss + step_loss
        per_step.append(step_loss.detach())

        if i < seq_length - 1:
            if feedback == "recon":
                all_obs[:, n + i] = denoiser.wrap_model_output(noisy_next_obs, model_output, cs)
            elif feedback == "sampled":
                all_obs[:, n + i] = sample_next(denoiser, sampler_opts or SamplerOpts(), obs, act, mem=mem)
            elif feedback == "mixed" and bool(use_sampled.any()):
                k = use_sampled
                all_obs[k, n + i] = sample_next(denoiser, sampler_opts or SamplerOpts(), obs[k], act[k], mem=None if mem is None else mem[k])
    loss = loss / seq_length
    return loss, {"loss_denoising": loss.detach(), "loss_per_step": torch.stack(per_step)}


@torch.no_grad()
def eval_tf_loss(denoiser, batches, mem_fns=None, seed: int = 1234) -> float:
    """Held-out one-step denoising loss with ground-truth contexts and a fixed noise stream.

    Comparable across runs: same segments, same sigmas, same noise. Lower = better one-step model.
    """
    state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)
    tot = 0.0
    for k, b in enumerate(batches):
        loss, _ = denoiser_loss(denoiser, b, feedback="none", mem_fn=None if mem_fns is None else mem_fns[k])
        tot += loss.item()
    torch.random.set_rng_state(state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    return tot / max(1, len(batches))
