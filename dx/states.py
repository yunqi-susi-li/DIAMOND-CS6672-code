"""Recurrent states of DIAMOND's two LSTMs on recorded (real) episodes.

Actor-critic (AC):  x_t -> CNN -> LSTMCell.           state_ac[t] has seen frames 0..t           (no actions)
Reward/end (RE):    (x_t, a_t, x_t+1) -> CNN -> LSTM.  state_re[t] has seen transitions 0..t-1,
                                                       i.e. frames 0..t and actions 0..t-1; state_re[0] = 0
Both are therefore available when the world model must draw frame t+1 from the context ending at frame t.

A state is the concatenation [h | c] (512 + 512). "full" = carried from the start of the episode;
"burn-in K" = zero-initialised and run over the last K frames only (K = 4 is exactly how DIAMOND
initialises both LSTMs at the start of an imagined trajectory).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from .common import to_float


class StateExtractor:
    def __init__(self, agent, device: torch.device, batch_size: int = 1024) -> None:
        self.ac = agent.actor_critic
        self.re = agent.rew_end_model
        self.device = device
        self.bs = batch_size
        self.dim = 2 * self.ac.lstm_dim

    # ---- per-episode encoder features (the expensive CNN part, done once per frame) ----
    @torch.no_grad()
    def episode_feats(self, ep: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        obs = to_float(torch.from_numpy(ep["obs"]))
        act = torch.from_numpy(ep["act"].astype(np.int64))
        ac_f, re_f = [], []
        T = obs.size(0)
        for i in range(0, T, self.bs):
            o = obs[i : i + self.bs].to(self.device)
            ac_f.append(self.ac.encoder(o).flatten(1).half().cpu())
        for i in range(0, T - 1, self.bs):
            j = min(T - 1, i + self.bs)
            o, o2, a = obs[i:j].to(self.device), obs[i + 1 : j + 1].to(self.device), act[i:j].to(self.device)
            re_f.append(self.re.encoder(torch.cat((o, o2), 1), self.re.act_emb(a)).flatten(1).half().cpu())
        return dict(ac=torch.cat(ac_f).numpy(), re=torch.cat(re_f).numpy() if re_f else np.zeros((0, 1), np.float16))

    # ---- states carried through the whole episode ----
    @torch.no_grad()
    def full_states(self, feats: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        d = self.ac.lstm_dim
        T = feats["ac"].shape[0]
        x = torch.from_numpy(feats["ac"]).float().to(self.device)
        h = torch.zeros(1, d, device=self.device)
        c = torch.zeros(1, d, device=self.device)
        ac = torch.empty(T, 2 * d)
        for t in range(T):
            h, c = self.ac.lstm(x[t : t + 1], (h, c))
            ac[t] = torch.cat((h, c), 1)[0].cpu()
        re = torch.zeros(T, 2 * d)
        if T > 1:
            y = torch.from_numpy(feats["re"]).float().to(self.device)
            hc = (torch.zeros(1, 1, d, device=self.device), torch.zeros(1, 1, d, device=self.device))
            for t in range(T - 1):
                _, hc = self.re.lstm(y[None, t : t + 1], hc)
                re[t + 1] = torch.cat((hc[0][0], hc[1][0]), 1)[0].cpu()
        return dict(ac=ac.half().numpy(), re=re.half().numpy())

    # ---- states that only saw the last K frames ----
    @torch.no_grad()
    def burnin_states(self, feats: List[Dict[str, np.ndarray]], ep_idx: np.ndarray, t: np.ndarray, K: int) -> Dict[str, np.ndarray]:
        """Zero-init states after the K frames t-K+1..t (clipped at the episode start)."""
        d = self.ac.lstm_dim
        out_ac, out_re = [], []
        order = np.arange(len(t))
        for i in range(0, len(t), self.bs):
            idx = order[i : i + self.bs]
            n = len(idx)
            xs = np.zeros((n, K, feats[0]["ac"].shape[1]), np.float16)
            ys = np.zeros((n, max(K - 1, 1), feats[0]["re"].shape[1]), np.float16)
            valid = np.zeros((n, K), bool)
            for j, k in enumerate(idx):
                e, tt = int(ep_idx[k]), int(t[k])
                lo = max(0, tt - K + 1)
                m = tt - lo + 1
                xs[j, K - m :] = feats[e]["ac"][lo : tt + 1]
                valid[j, K - m :] = True
                if m > 1:
                    ys[j, K - m :] = feats[e]["re"][lo:tt]
            x = torch.from_numpy(xs).float().to(self.device)
            v = torch.from_numpy(valid).to(self.device)
            h = torch.zeros(n, d, device=self.device)
            c = torch.zeros(n, d, device=self.device)
            for s in range(K):
                h2, c2 = self.ac.lstm(x[:, s], (h, c))
                m_ = v[:, s : s + 1]
                h, c = torch.where(m_, h2, h), torch.where(m_, c2, c)
            out_ac.append(torch.cat((h, c), 1).half().cpu())
            if K > 1:
                y = torch.from_numpy(ys).float().to(self.device)
                hr = torch.zeros(n, d, device=self.device)
                cr = torch.zeros(n, d, device=self.device)
                for s in range(K - 1):
                    _, (h2, c2) = self.re.lstm(y[:, s : s + 1], (hr[None], cr[None]))
                    m_ = v[:, s : s + 1]  # transition s is valid iff its first frame (window slot s) is valid
                    hr, cr = torch.where(m_, h2[0], hr), torch.where(m_, c2[0], cr)
                out_re.append(torch.cat((hr, cr), 1).half().cpu())
            else:
                out_re.append(torch.zeros(n, 2 * d).half())
        return dict(ac=torch.cat(out_ac).numpy(), re=torch.cat(out_re).numpy())
