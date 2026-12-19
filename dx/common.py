"""Shared plumbing: paths, device, seeding, uint8<->float conversion, small IO helpers.

Importing this module puts the official DIAMOND `src/` on sys.path, so that
`agent`, `models`, `envs`, `data`, `utils` (official code, unmodified) can be imported.
"""
from __future__ import annotations

import json
import os
import random
import sys
import warnings
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

warnings.filterwarnings("ignore", category=FutureWarning)

PKG_ROOT = Path(__file__).resolve().parent.parent
DIAMOND_REPO = Path(os.environ.get("DIAMOND_REPO", PKG_ROOT / "third_party" / "diamond")).resolve()
RUNS = Path(os.environ.get("DX_RUNS", PKG_ROOT / "runs")).resolve()

_src = str(DIAMOND_REPO / "src")
if not (DIAMOND_REPO / "src" / "agent.py").is_file():
    raise FileNotFoundError(
        f"Official DIAMOND code not found at {DIAMOND_REPO}. Follow README.md to install it or set DIAMOND_REPO."
    )
if _src not in sys.path:
    sys.path.insert(0, _src)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_float(frames_uint8) -> torch.Tensor:
    """uint8 frames (..., H, W, 3) -> float (..., 3, H, W) in [-1, 1].

    Same arithmetic as DIAMOND's TorchEnv._to_tensor (div 255, mul 2, sub 1).
    """
    x = torch.as_tensor(frames_uint8)
    assert x.dtype == torch.uint8 and x.shape[-1] == 3, (x.dtype, x.shape)
    x = x.movedim(-1, -3)
    return x.float().div(255).mul(2).sub(1).contiguous()


def to_uint8(frames_float: torch.Tensor) -> np.ndarray:
    """float (..., 3, H, W) in [-1, 1] -> uint8 numpy (..., H, W, 3).

    Rounds to the nearest level: sampler outputs already sit on the k/255 grid
    (Denoiser.wrap_model_output quantises), so rounding recovers k exactly.
    """
    x = frames_float.detach().clamp(-1, 1).add(1).div(2).mul(255).round().byte()
    return x.movedim(-3, -1).cpu().numpy()


def save_json(obj: Dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    tmp.replace(path)


def load_json(path: Path) -> Dict[str, Any]:
    with Path(path).open() as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def atomic_torch_save(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0, stat=np.mean):
    """Percentile bootstrap CI over the first axis (resampling independent units)."""
    values = np.asarray(values)
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    stats = np.array([stat(values[i]) for i in idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def parsed(args):
    """Call right after argparse. With DX_PARSE_ONLY=1 the script stops here: used by tests/check_runs.sh
    to verify that every command line in pipelines/ is accepted, without running anything."""
    if os.environ.get("DX_PARSE_ONLY") == "1":
        print("[parse-only] ok:", " ".join(sys.argv))
        sys.exit(0)
    return args
