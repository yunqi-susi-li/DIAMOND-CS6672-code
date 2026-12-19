"""Build the official DIAMOND agent and load weights (official HF checkpoint, a local file, or random init)."""
from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Optional, Tuple

import torch
from omegaconf import DictConfig, OmegaConf

from . import common
from .common import DIAMOND_REPO

from hydra.utils import instantiate  # noqa: E402
from agent import Agent  # noqa: E402  (official)
from models.diffusion import DiffusionSamplerConfig  # noqa: E402  (official)

if not OmegaConf.has_resolver("eval"):   # the resolver used by the official trainer.yaml
    with warnings.catch_warnings():      # (the call is spelled differently before / after omegaconf 2.4; this one works in both)
        warnings.simplefilter("ignore")
        OmegaConf.register_new_resolver("eval", eval)

HF_REPO = "eloialonso/diamond"
NUM_ACTIONS = {"Pong": 6, "Boxing": 18}  # minimal ALE action sets (checked against the emulator in tests)


def _hf(filename: str) -> Path:
    """Official file from the HF hub repo `eloialonso/diamond`. Order: a manual copy under
    $DX_RUNS/pretrained/<filename>, then the local HF cache (no network), then a download."""
    local = common.RUNS / "pretrained" / filename
    if local.is_file():
        return local
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo_id=HF_REPO, filename=filename, local_files_only=True))
    except Exception:
        return Path(hf_hub_download(repo_id=HF_REPO, filename=filename))


def load_cfg(game: str, use_hf_cfg: bool) -> DictConfig:
    """Trainer config with agent/env sub-configs, exactly as official play.py assembles it."""
    cfg = OmegaConf.load(DIAMOND_REPO / "config" / "trainer.yaml")
    cfg.pop("defaults", None)
    cfg.pop("hydra", None)
    if use_hf_cfg:
        cfg.agent = OmegaConf.load(_hf("atari_100k/config/agent/default.yaml"))
        cfg.env = OmegaConf.load(_hf("atari_100k/config/env/atari.yaml"))
    else:
        cfg.agent = OmegaConf.load(DIAMOND_REPO / "config" / "agent" / "default.yaml")
        cfg.env = OmegaConf.load(DIAMOND_REPO / "config" / "env" / "atari.yaml")
    cfg.env.train.id = f"{game}NoFrameskip-v4"
    return cfg


def num_actions(game: str) -> int:
    if game in NUM_ACTIONS:
        return NUM_ACTIONS[game]
    import ale_py  # noqa: F401
    import gymnasium

    env = gymnasium.make(f"{game}NoFrameskip-v4", full_action_space=False, frameskip=1)
    n = int(env.action_space.n)
    env.close()
    return n


def build_agent(game: str, ckpt: str = "pretrained", device: Optional[torch.device] = None) -> Tuple[Agent, DictConfig]:
    """ckpt: 'pretrained' (official Atari-100k weights from the HF hub), 'random' (untrained), or a path to an
    official-format agent checkpoint (.pt with denoiser.* / rew_end_model.* / actor_critic.* keys)."""
    device = device or common.get_device()
    cfg = load_cfg(game, use_hf_cfg=(ckpt == "pretrained"))
    agent = Agent(instantiate(cfg.agent, num_actions=num_actions(game))).to(device)
    if ckpt == "pretrained":
        _load_agent(agent, _hf(f"atari_100k/models/{game}.pt"))
    elif ckpt != "random":
        _load_agent(agent, Path(ckpt))
    agent.eval()
    for p in agent.parameters():
        p.requires_grad_(False)
    return agent, cfg


def _load_agent(agent: Agent, path: Path) -> None:
    """Official Agent.load. DIAMOND targets torch 2.4, where torch.load unpickles anything; torch >= 2.6 only
    accepts plain tensor checkpoints by default. The official checkpoints are plain state dicts, so the default
    works; if a file is not, fall back to the old behaviour (same trust as running the authors' code) and say so."""
    try:
        agent.load(path)
    except pickle.UnpicklingError as e:
        print(f"note: {path} is not a plain tensor checkpoint ({str(e).splitlines()[0]}); loading it as torch <= 2.5 did")
        sd = torch.load(Path(path), map_location=agent.device, weights_only=False)
        for name in ("denoiser", "rew_end_model", "actor_critic"):
            getattr(agent, name).load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith(name + ".")})


def sampler_cfg(cfg: DictConfig, **overrides) -> DiffusionSamplerConfig:
    """The inference sampler config used for imagination in DIAMOND (3 Euler steps, sigma_max 5)."""
    sc = instantiate(cfg.world_model_env.diffusion_sampler)
    for k, v in overrides.items():
        assert hasattr(sc, k), k
        setattr(sc, k, v)
    return sc


def load_denoiser_weights(agent: Agent, path: Path) -> dict:
    """Load a denoiser checkpoint written by scripts/train_denoiser.py into agent.denoiser. Returns its metadata."""
    sd = torch.load(Path(path), map_location=agent.device, weights_only=False)
    agent.denoiser.load_state_dict(sd["denoiser"])
    return sd.get("meta", {})
