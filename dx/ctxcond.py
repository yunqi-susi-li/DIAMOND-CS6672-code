"""Two context baselines WITHOUT any memory input (2026-12-10). Both are compared on the Pong serve-timing test
with the LSTM-state conditioning of memcond.py (`--mem re`). Training and evaluation are the same as for every
other arm; only the way past frames enter the denoiser differs.

1. Longer context, as in the original  (scripts/train_denoiser.py --context K, K = 8 / 16 / 32)
   DIAMOND's own setting `num_steps_conditioning` is raised from 4 to K. The model is the official Denoiser /
   InnerModel class with that one number changed, which means (official inner_model.py):
     conv_in   (K + 1) * 3 input channels instead of 15: K past frames + the noisy frame, concatenated
     act_emb   the K past actions, cond_channels // K numbers per action instead of 64
   Start for fine-tuning = the official weights. Every tensor whose shape is unchanged is copied. conv_in keeps
   the official weights on the 4 newest frames and on the noisy frame; the channels of the older frames start at
   zero. act_emb has a new shape, so it cannot be copied: it is newly initialised from N(0, 1), which is what
   nn.Embedding does in the official constructor. At step 0 the image path therefore equals the official model
   and only the action embedding is new.

2. FramePack  (scripts/train_denoiser.py --framepack)
   Zhang, Cai, Li, Wetzstein, Agrawala, NeurIPS 2025, arXiv 2504.12626 ("Frame Context Packing and Drift
   Prevention in Next-Frame-Prediction Video Diffusion Models"), and the released code
   (github.com/lllyasviel/FramePack, class HunyuanVideoPatchEmbedForCleanLatents, forward-only variant F1).
   Taken from the paper / released code:
     * older frames are compressed more: the kernel of the input projection grows with the distance in time.
       Kernel k = k frames x k x k pixels of DIAMOND's full-resolution input go into one feature vector
       (FramePack's kernels (2,4,4) and (4,8,8) are 2x and 4x its base kernel (1,2,2) in every direction);
     * the schedule of the released code, oldest first: 16 frames with kernel 4, 2 frames with kernel 2, then the
       frames at the base rate. The base rate here is DIAMOND's own conditioning, 4 full-resolution frames through
       the pretrained conv_in (untouched), so the model sees 16 + 2 + 4 = 22 past frames;
     * one independent input projection per compression rate (proj_4x, proj_2x, the names of the released code);
     * their weights are initialised from the pretrained input projection by repeating it over the larger kernel
       and dividing by the number of repeats (k^3), i.e. at step 0 a packed projection is the pretrained
       projection applied to the averaged frames (released code: einops.repeat(...) / 8.0 and / 64.0);
     * frames older than the schedule are dropped; history that does not exist yet is zeros (also DIAMOND's own
       left padding); the history frames are clean, only the predicted frame is noised.
   What DIAMOND's U-Net forces (it has no token sequence; FramePack is a transformer):
     * FramePack concatenates the tokens of all frames and lets attention mix them. DIAMOND's input layer mixes
       frames by adding their projections (a convolution over concatenated frames is a sum of one convolution per
       frame). The packed projections are therefore added to the output of conv_in, each feature vector spread
       over the k x k pixels it describes (nearest upsampling). Only the input layer changes, as in FramePack.
     * FramePack marks the time of a token with RoPE. DIAMOND has no positional encoding: a frame's time is the
       input channel it sits in. So each packed time slot has its own input channels (one convolution over the
       concatenated frames of a rate), all slots starting from the same repeated pretrained weights.
     * DIAMOND's conv_in has one 3x3 projection per context frame instead of one for all frames. The packed
       projections start from the one of the oldest context frame (the nearest in time), and they carry no bias
       of their own (conv_in has a single bias for the sum over frames).
     * The actions stay as in the original: the last 4 actions through the official act_emb. FramePack has no
       actions.
   Not included: FramePack's anti-drifting sampling (it generates the end of the video first, which an
   action-conditioned forward model cannot do; the released forward-only F1 model does not use it either) and
   the history discretisation of the final version (a training-time K-means quantisation of history latents).
   DIAMOND's own treatment of the fed-back frame (`--feedback recon --ar-steps 1`) is kept instead.
   `init='zero'` (not FramePack's rule, used by the tests and available as --fp-init zero): packed projections
   start at zero, so the model equals the official one at step 0.
"""
from __future__ import annotations

import copy
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from . import common  # noqa: F401
from . import memcond

from models.diffusion.denoiser import Denoiser, DenoiserConfig  # noqa: E402  (official)
from models.diffusion.inner_model import InnerModel, InnerModelConfig  # noqa: E402  (official)

# (number of frames, kernel), oldest first: the schedule of the released FramePack code (f16k4 f2k2, then the base rate)
FRAMEPACK_SCHEDULE: Tuple[Tuple[int, int], ...] = ((16, 4), (2, 2))


def context_len(denoiser) -> int:
    """Number of past frames (and actions) the denoiser is given."""
    return int(getattr(denoiser, "context_len", None) or denoiser.cfg.inner_model.num_steps_conditioning)


# ---------------------------------------------------------------------------------------------------------
# 1. the original with K conditioning frames
# ---------------------------------------------------------------------------------------------------------
def cfg_with_context(cfg: DenoiserConfig, k: int) -> DenoiserConfig:
    new = copy.deepcopy(cfg)
    new.inner_model.num_steps_conditioning = int(k)
    return new


def long_context_from_official(denoiser: Denoiser, k: int, seed: int = 0) -> Denoiser:
    """Official Denoiser with num_steps_conditioning = k, started from the weights of `denoiser` (see module doc)."""
    im = denoiser.cfg.inner_model
    n0, c = im.num_steps_conditioning, im.img_channels
    assert k > n0, f"--context must be larger than the official {n0} frames (leave it out for the official model)"
    assert im.cond_channels % k == 0, f"cond_channels {im.cond_channels} is not divisible by {k} (act_emb would not fill it)"
    m = Denoiser(cfg_with_context(denoiser.cfg, k)).to(denoiser.device)
    src, own = denoiser.state_dict(), m.state_dict()
    conv, emb = "inner_model.conv_in.weight", "inner_model.act_emb.0.weight"
    assert set(src) == set(own)
    assert sorted(name for name in src if src[name].shape != own[name].shape) == sorted((conv, emb))
    new = {name: v for name, v in src.items() if name not in (conv, emb)}
    w = torch.zeros_like(own[conv])
    w[:, -(n0 + 1) * c :] = src[conv]          # channel order: frames oldest -> newest, then the noisy frame
    new[conv] = w
    g = torch.Generator().manual_seed(seed)    # N(0, 1) = nn.Embedding's own initialisation
    new[emb] = torch.randn(own[emb].shape, generator=g).to(own[emb])
    m.load_state_dict(new)
    return m


# ---------------------------------------------------------------------------------------------------------
# 2. FramePack
# ---------------------------------------------------------------------------------------------------------
class FramePackInnerModel(InnerModel):
    def __init__(self, cfg: InnerModelConfig, schedule: Sequence[Sequence[int]] = FRAMEPACK_SCHEDULE) -> None:
        super().__init__(cfg)
        self.n_base, self.img_channels = cfg.num_steps_conditioning, cfg.img_channels
        self.schedule = tuple((int(f), int(k)) for f, k in schedule)
        assert len({k for _, k in self.schedule}) == len(self.schedule), "one projection per compression rate"
        for f, k in self.schedule:
            assert k > 1 and f % k == 0, (f, k)
            # f frames -> f / k time slots; each slot: k frames x (3k x 3k pixels, stride k) = the 3x3 base
            # projection on a k x k x k times coarser grid. One convolution over the concatenated frames.
            setattr(self, f"proj_{k}x", nn.Conv2d(f * cfg.img_channels, cfg.channels[0], kernel_size=3 * k, stride=k, padding=k, bias=False))
        self.context_len = self.n_base + sum(f for f, _ in self.schedule)

    @torch.no_grad()
    def init_packed(self, mode: str = "interp") -> None:
        """'interp': FramePack's rule, from the pretrained projection (call after the official weights are loaded).
        'zero': the packed frames start without effect."""
        assert mode in ("interp", "zero"), mode
        c = self.img_channels
        base = self.conv_in.weight[:, :c]      # (64, 3, 3, 3): DIAMOND's projection of its oldest context frame
        for f, k in self.schedule:
            w = getattr(self, f"proj_{k}x").weight          # (64, f * 3, 3k, 3k)
            if mode == "zero":
                w.zero_()
                continue
            big = base.repeat_interleave(k, dim=2).repeat_interleave(k, dim=3) / k**3   # repeat over k x k pixels and k frames
            w.copy_(big.repeat(1, f, 1, 1))

    def forward(self, noisy_next_obs: Tensor, c_noise: Tensor, obs: Tensor, act: Tensor) -> Tensor:
        """obs (B, context_len * 3, H, W), frames oldest -> newest;  act (B, context_len)."""
        c, n = self.img_channels, self.n_base
        assert obs.size(1) == self.context_len * c, (obs.shape, self.context_len)
        cond = self.cond_proj(self.noise_emb(c_noise) + self.act_emb(act[:, -n:]))
        x = self.conv_in(torch.cat((obs[:, -n * c :], noisy_next_obs), dim=1))     # the original input layer
        lo = 0
        for f, k in self.schedule:
            y = getattr(self, f"proj_{k}x")(obs[:, lo : lo + f * c])              # (B, 64, H / k, W / k)
            x = x + F.interpolate(y, scale_factor=k, mode="nearest")
            lo += f * c
        x, _, _ = self.unet(x, cond)
        return self.conv_out(F.silu(self.norm_out(x)))


class FramePackDenoiser(Denoiser):
    def __init__(self, cfg: DenoiserConfig, schedule: Sequence[Sequence[int]] = FRAMEPACK_SCHEDULE) -> None:
        super().__init__(cfg)
        self.inner_model = FramePackInnerModel(cfg.inner_model, schedule)

    @property
    def context_len(self) -> int:
        return self.inner_model.context_len

    @classmethod
    def from_official(cls, denoiser: Denoiser, schedule: Sequence[Sequence[int]] = FRAMEPACK_SCHEDULE, init: str = "interp") -> "FramePackDenoiser":
        m = cls(denoiser.cfg, schedule).to(denoiser.device)
        missing, unexpected = m.load_state_dict(denoiser.state_dict(), strict=False)
        assert not unexpected and missing and all(k.startswith("inner_model.proj_") for k in missing), (missing, unexpected)
        m.inner_model.init_packed(init)
        return m


def schedule_name(schedule: Sequence[Sequence[int]], n_base: int) -> str:
    return "".join(f"f{f}k{k}" for f, k in schedule) + f"f{n_base}k1"


# ---------------------------------------------------------------------------------------------------------

class FourActions(nn.Sequential):
    """Read exactly the final four actions, padding *features* for the width-matched ablation."""
    def forward(self, actions: Tensor) -> Tensor:
        recent = super().forward(actions[:, -4:])
        return F.pad(recent, (256 - recent.size(1), 0))


def action_control(denoiser, arm, seed):
    """Keep the ctx32 visual path. Match ft_none or ctx32 on the action side."""
    if arm not in ("ctx32_a4", "ctx32_mask4"):
        raise ValueError(arm)
    if denoiser.cfg.inner_model.cond_channels != 256 or context_len(denoiser) != 4:
        raise ValueError("Expected the released DIAMOND Atari architecture.")
    if arm == "ctx32_a4":
        # Extra construction must not move the original four-frame training noise stream.
        with torch.random.fork_rng(devices=[]):
            model = long_context_from_official(denoiser, 32, seed)
        embedding = copy.deepcopy(denoiser.inner_model.act_emb[0])
    else:
        # Same initialization and parameter count as historical ctx32. Only the last
        # 4 x 8 features are nonzero. Token 0 is a valid action and cannot act as padding.
        model = long_context_from_official(denoiser, 32, seed)
        embedding = model.inner_model.act_emb[0]
    model.inner_model.act_emb = FourActions(embedding, nn.Flatten())
    return model


def load_trained_denoiser(agent, path):
    """Load a checkpoint written by scripts/train_denoiser.py, whatever the arm. Returns (denoiser, meta)."""
    sd = torch.load(path, map_location=agent.device, weights_only=False)
    meta = sd.get("meta", {})
    if meta.get("arm") in ("ctx32_a4", "ctx32_mask4"):
        den = action_control(agent.denoiser, meta["arm"], meta["seed"])
    elif meta.get("context"):
        den = Denoiser(cfg_with_context(agent.denoiser.cfg, int(meta["context"]))).to(agent.device)
    elif meta.get("framepack"):
        den = FramePackDenoiser(agent.denoiser.cfg, meta.get("framepack_schedule") or FRAMEPACK_SCHEDULE).to(agent.device)
    else:
        return memcond.load_trained_denoiser(agent, path)   # official / memory-conditioned arms, as before
    den.load_state_dict(sd["denoiser"])
    den.eval()
    for p in den.parameters():
        p.requires_grad_(False)
    return den, meta
