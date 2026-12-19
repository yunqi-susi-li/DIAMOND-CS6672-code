"""Probes: can a quantity (elapsed frames since the point) be read out of a feature vector?

All probes are softmax classifiers over integer classes, trained on one set of episodes and evaluated on
disjoint episodes. `linear` = logistic regression on standardised features (the usual probing readout),
`mlp` = one hidden layer (gives low-dimensional features such as 4 paddle positions a fair chance),
`cnn` = small conv net on the raw 4-frame stack + actions (what is visible in the U-Net's own input).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VecProbe(nn.Module):
    def __init__(self, dim: int, n_classes: int, kind: str, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        if kind == "linear":
            self.net = nn.Linear(dim, n_classes)
        elif kind == "mlp":
            self.net = nn.Sequential(nn.Linear(dim, 256), nn.SiLU(), nn.Linear(256, n_classes))
        else:
            raise ValueError(kind)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(((x.float() - self.mean) / self.std).clamp(-8, 8))


class CnnProbe(nn.Module):
    def __init__(self, n_classes: int, n_frames: int, n_actions: int) -> None:
        super().__init__()
        chans = [3 * n_frames, 32, 64, 64, 64]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b), nn.SiLU()]
        self.conv = nn.Sequential(*layers)  # 64 -> 4
        self.act_emb = nn.Embedding(n_actions, 8)
        self.head = nn.Sequential(nn.Linear(64 * 16 + 8 * n_frames, 256), nn.SiLU(), nn.Linear(256, n_classes))

    def forward(self, frames_u8: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        # frames_u8: (B, n, 64, 64, 3) uint8; act: (B, n) long
        b, n = frames_u8.shape[:2]
        x = frames_u8.float().div(255).mul(2).sub(1).permute(0, 1, 4, 2, 3).reshape(b, n * 3, 64, 64)
        return self.head(torch.cat((self.conv(x).flatten(1), self.act_emb(act).flatten(1)), 1))


def _run_epochs(model, forward, n_train, y_tr, y_va, forward_va, device, lr, wd, epochs, bs, patience, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_sd, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_train, generator=g)
        for i in range(0, n_train, bs):
            idx = perm[i : i + bs].to(device)
            loss = F.cross_entropy(forward(idx), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = (forward_va().argmax(1) - y_va).abs().float().mean().item()
        if val < best - 1e-4:
            best, bad = val, 0
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_sd)
    return best


def fit_vec_probe(X_tr, y_tr, X_va, y_va, n_classes: int, kind: str, device, seed: int = 0,
                  wds=(1e-4, 1e-2, 1.0), epochs: int = 60, lr: float = 1e-3, bs: int = 1024) -> VecProbe:
    """Fit on (X_tr, y_tr); model selection (weight decay, early stopping) on (X_va, y_va)."""
    Xt = torch.as_tensor(np.asarray(X_tr, np.float32), device=device)
    Xv = torch.as_tensor(np.asarray(X_va, np.float32), device=device)
    yt = torch.as_tensor(np.asarray(y_tr, np.int64), device=device)
    yv = torch.as_tensor(np.asarray(y_va, np.int64), device=device)
    mean, std = Xt.mean(0), Xt.std(0).clamp_min(1e-3)
    best_model, best_val = None, float("inf")
    for wd in wds:
        torch.manual_seed(seed)
        m = VecProbe(Xt.size(1), n_classes, kind, mean, std).to(device)
        val = _run_epochs(m, lambda idx: m(Xt[idx]), Xt.size(0), yt, yv, lambda: m(Xv), device, lr, wd, epochs, bs, 6, seed)
        if val < best_val:
            best_model, best_val = m, val
    return best_model.eval()


def fit_cnn_probe(fr_tr, act_tr, y_tr, fr_va, act_va, y_va, n_classes: int, n_actions: int, device, seed: int = 0,
                  epochs: int = 20, lr: float = 3e-4, bs: int = 256) -> CnnProbe:
    torch.manual_seed(seed)
    ft, fv = torch.as_tensor(fr_tr), torch.as_tensor(fr_va)  # uint8 stays on CPU, batches move to device
    at, av = torch.as_tensor(np.asarray(act_tr, np.int64)), torch.as_tensor(np.asarray(act_va, np.int64))
    yt = torch.as_tensor(np.asarray(y_tr, np.int64), device=device)
    yv = torch.as_tensor(np.asarray(y_va, np.int64), device=device)
    m = CnnProbe(n_classes, ft.size(1), n_actions).to(device)

    def fwd(idx):
        i = idx.cpu()
        return m(ft[i].to(device), at[i].to(device))

    def fwd_va():
        return torch.cat([m(fv[i : i + 1024].to(device), av[i : i + 1024].to(device)) for i in range(0, fv.size(0), 1024)])

    _run_epochs(m, fwd, ft.size(0), yt, yv, fwd_va, device, lr, 1e-4, epochs, bs, 4, seed)
    return m.eval()


@torch.no_grad()
def predict_vec(model: VecProbe, X, device, bs: int = 4096) -> np.ndarray:
    out = []
    for i in range(0, len(X), bs):
        out.append(model(torch.as_tensor(np.asarray(X[i : i + bs], np.float32), device=device)).softmax(1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_cnn(model: CnnProbe, frames, act, device, bs: int = 1024) -> np.ndarray:
    out = []
    for i in range(0, len(frames), bs):
        f = torch.as_tensor(frames[i : i + bs]).to(device)
        a = torch.as_tensor(np.asarray(act[i : i + bs], np.int64)).to(device)
        out.append(model(f, a).softmax(1).cpu())
    return torch.cat(out).numpy()


def score(probs: np.ndarray, y: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Decoding quality of an elapsed-time probe on test samples (optionally a subset)."""
    if mask is not None:
        probs, y = probs[mask], y[mask]
    if len(y) == 0:
        return dict(n=0, mae=float("nan"), acc=float("nan"), acc1=float("nan"))
    pred = probs.argmax(1)
    err = np.abs(pred - y)
    return dict(n=int(len(y)), mae=float(err.mean()), acc=float((err == 0).mean()), acc1=float((err <= 1).mean()))


def mae_by_class(probs: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    pred = probs.argmax(1)
    return np.array([np.abs(pred[y == c] - c).mean() if (y == c).any() else np.nan for c in range(n_classes)])


def confusion(probs: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(cm, (y, probs.argmax(1)), 1)
    return cm
