"""Direction 2, diagnostic (no training): under which context regime do the boxers disappear?

From the same real start states, with the same replayed actions, generate H frames under

  gt             every frame sampled from noise given the REAL last 4 frames      (no feedback at all)
  recon_train    fed-back frames = one-step reconstructions of the real next frame, sigma ~ training
                 distribution: DIAMOND's training-time feedback, extended from 1 step to H steps
  recon_s<sig>   same with a fixed sigma. Small sigma ~ ground truth leaks through; large sigma ~ the
                 reconstruction is almost a one-step sample -> bridges training feedback and inference
  sampled        inference: sampled from noise, fed back (official sampler: 3 Euler steps)
  sampled_<v>    inference with a sampler variant (see dx/sampling.py VARIANTS), e.g. init_sigma, n10

and measure, per generated frame, how strongly each boxer is drawn (its "strength", a contrast-weighted pixel
count validated against the emulator in step 02) and where. A boxer "vanishes" at the first step where its
strength stays below the presence threshold (30% of the first percentile on real frames) for 3 consecutive frames.
The distance between the generated and the recorded boxer position is also tracked: it shows from which
rollout depth on a sampled context no longer matches the recorded next frame (relevant for self-rollout
training with recorded targets).

    python scripts/d2_10_diagnose_persistence.py --tag pretrained
    python scripts/d2_10_diagnose_persistence.py --tag ar7_sampled --denoiser-ckpt runs/train/<run>/ckpt_final.pt
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import agent_io, boxing, common, data, sampling  # noqa: E402

EXAMPLE_STEPS = [0, 4, 9, 14, 24, 47, 99, 149, 199, 299, 399]


def pick_starts(eps, n, horizon, mode, rng, den=None, opts=None, device=None):
    cand = [(i, t) for i, ep in enumerate(eps) for t in range(3, len(ep["act"]) - horizon - 1)]
    cand = np.array(cand)
    if len(cand) == 0:
        raise RuntimeError("episodes are shorter than the horizon; lower --horizon")
    if mode == "random":
        sel = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
    elif mode == "close":
        d = np.array([np.hypot(*(eps[i]["ram"][t, [boxing.RAM_OWN_X, boxing.RAM_OWN_Y]].astype(float) - eps[i]["ram"][t, [boxing.RAM_OPP_X, boxing.RAM_OPP_Y]].astype(float))) for i, t in cand])
        pool = np.nonzero(d <= np.quantile(d, 0.2))[0]
        sel = rng.choice(pool, size=min(n, len(pool)), replace=False)
    elif mode == "hard":  # largest one-step prediction error given real context (the hacker's selection), >= 30 frames apart
        sub = cand[rng.choice(len(cand), size=min(len(cand), 20 * n), replace=False)]
        err = []
        for i in range(0, len(sub), 512):
            e, t = sub[i : i + 512, 0], sub[i : i + 512, 1]
            ctx = data.gather_windows(eps, e, t, 4, device)
            act = data.gather_windows(eps, e, t, 4, device, key="act")
            nxt = data.gather_windows(eps, e, t + 1, 1, device)[:, 0]
            pred = sampling.sample_next(den, opts, ctx, act, generator=torch.Generator(device=device).manual_seed(0))
            err.append(((pred - nxt) ** 2).mean((1, 2, 3)).cpu().numpy())
        order = np.argsort(-np.concatenate(err))
        chosen = []
        for k in order:
            if all(not (sub[k, 0] == sub[c, 0] and abs(sub[k, 1] - sub[c, 1]) < 30) for c in chosen):
                chosen.append(k)
            if len(chosen) == n:
                break
        return sub[chosen, 0], sub[chosen, 1]
    else:
        raise ValueError(mode)
    return cand[sel, 0], cand[sel, 1]


def nanq(x, q, axis=0):
    """Quantile ignoring NaN; NaN (without a warning) where nothing is left."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanquantile(x, q, axis=axis)


def summarise(counts, real_counts, cent, real_cent, thr, horizon, n_boot=500, seed=0):
    """counts (N, R, H, 2) boxer strength, cent (N, R, H, 2, 2), real_counts (N, H, 2), real_cent (N, H, 2, 2)."""
    N, R, H, _ = counts.shape
    flat = counts.reshape(N * R, H, 2).astype(np.float32)
    van = boxing.persistence_summary(flat, thr)
    out = dict(n_rollouts=N * R, n_starts=N)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    for who, v in van.items():
        v = v.reshape(N, R)
        alive = (np.where(v < 0, H + 1, v)[:, :, None] > np.arange(H)[None, None, :]).mean(1)  # (N, H) per-start survival
        boots = alive[idx].mean(1)                                                               # (n_boot, H)
        out[f"survival_{who}"] = alive.mean(0)
        out[f"survival_{who}_lo"] = np.quantile(boots, 0.025, 0)
        out[f"survival_{who}_hi"] = np.quantile(boots, 0.975, 0)
        vf = v.reshape(-1)  # an event at step t means: absent on t, t+1, t+2
        out[f"vanished_{who}"] = {int(h): float(((vf >= 0) & (vf < h)).mean()) for h in sorted({15, 48, 100, 200, H}) if h <= H}
    # how strongly each boxer is drawn, relative to the real frames at the same step (median over rollouts)
    ref = np.maximum(np.median(real_counts, 0), 1)                                                # (H, 2)
    out["strength_ratio_median"] = np.median(flat, 0) / ref
    out["strength_ratio_q25"] = np.quantile(flat, 0.25, 0) / ref
    out["strength_ratio_q75"] = np.quantile(flat, 0.75, 0) / ref
    # where each boxer is drawn, relative to the recording: distance in 64x64 pixels (NaN once a boxer is gone)
    off = np.linalg.norm(cent.astype(np.float32) - real_cent[:, None].astype(np.float32), axis=-1).reshape(N * R, H, 2)
    out["position_error_median"] = nanq(off, 0.5)
    out["position_error_q25"] = nanq(off, 0.25)
    out["position_error_q75"] = nanq(off, 0.75)
    out["position_error_gt2px_frac"] = np.where(np.isnan(off).all(0), np.nan, (np.nan_to_num(off, nan=np.inf) > 2.0).mean(0))
    # what precedes a vanish event: distance between the boxers, and how fast the strength falls
    c = cent.reshape(N * R, H, 2, 2).astype(np.float32)
    dist = np.linalg.norm(c[:, :, 0] - c[:, :, 1], axis=-1)                                       # (NR, H); NaN if one is gone
    base = dist[~np.isnan(dist)]
    out["boxer_distance_all_frames_quantiles"] = np.quantile(base, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(base) else [np.nan] * 5
    pre, fade = [], {n: [] for n in boxing.NAMES}
    first = {n: 0 for n in boxing.NAMES}
    for k in range(N * R):
        v = van["any"][k]
        if v < 0:
            continue
        which = "white" if (van["white"][k] == v) else "black"
        first[which] += 1
        if v >= 5 and not np.isnan(dist[k, v - 5 : v]).all():
            pre.append(float(np.nanmean(dist[k, v - 5 : v])))
        if v >= 20:
            col = boxing.NAMES.index(which)
            seg = flat[k, v - 20 : v + 3, col].astype(np.float32)
            fade[which].append(seg / max(seg[0], 1))
    out["pre_onset_distance"] = pre
    out["first_to_vanish"] = first
    out["fade_profile"] = {n: (np.mean(f, 0) if len(f) else None) for n, f in fade.items()}
    out["fade_profile_n"] = {n: len(f) for n, f in fade.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="Boxing")
    ap.add_argument("--tag", required=True, help="name of this evaluation (output folder)")
    ap.add_argument("--ckpt", default="pretrained", help="agent weights: pretrained | random | path")
    ap.add_argument("--denoiser-ckpt", default=None, help="denoiser trained with scripts/train_denoiser.py (replaces the denoiser)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--starts", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--modes", default="gt,recon,sampled")
    ap.add_argument("--sampled-variants", default="official,init_sigma,n10,n1")
    ap.add_argument("--recon-sigmas", default="train,0.3,1,5,20")
    ap.add_argument("--starts-mode", default="random", choices=["random", "close", "hard"])
    ap.add_argument("--actions", default="replay", choices=["replay", "policy"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=None)
    args = common.parsed(ap.parse_args())

    device = common.get_device()
    common.seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    agent, cfg = agent_io.build_agent(args.game, args.ckpt, device)
    meta = {}
    if args.denoiser_ckpt:
        meta = agent_io.load_denoiser_weights(agent, args.denoiser_ckpt)
        assert meta.get("mem", "none") == "none", "memory-conditioned denoisers are evaluated with d1_20"
    den = agent.denoiser
    base = sampling.SamplerOpts.from_official(agent_io.sampler_cfg(cfg))
    sd = cfg.denoiser.sigma_distribution
    sigma_dist = sampling.SigmaDist(sd.loc, sd.scale, sd.sigma_min, sd.sigma_max)
    eps = data.load_episodes(args.game, args.split, args.max_episodes)
    det = common.RUNS / "detectors" / f"{args.game}.json"
    thr = common.load_json(det)["thresholds"] if det.is_file() else dict(boxing.DEFAULT_THR)
    H = args.horizon
    e, s = pick_starts(eps, args.starts, H, args.starts_mode, rng, den, base, device)
    N, R = len(e), args.seeds
    print(f"{N} start states ({args.starts_mode}), {R} noise seeds each, horizon {H}, thresholds {thr}, actions: {args.actions}")

    conditions = []
    modes = args.modes.split(",")
    if "gt" in modes:
        conditions.append(("gt", "gt", base, None))
    if "recon" in modes:
        for sg in args.recon_sigmas.split(","):
            conditions.append((f"recon_{'train' if sg == 'train' else 's' + sg}", "recon", base, sg))
    if "sampled" in modes:
        for v in args.sampled_variants.split(","):
            o = sampling.SamplerOpts(**{**base.__dict__, **sampling.VARIANTS[v]})
            conditions.append(("sampled" if v == "official" else f"sampled_{v}", "sampled", o, None))

    real_counts, real_cent, _ = boxing.boxer_stats(np.stack([eps[i]["obs"][t + 1 : t + 1 + H] for i, t in zip(e, s)]))  # (N, H, 2), (N, H, 2, 2)
    ex_steps = [k for k in EXAMPLE_STEPS if k < H]
    n_ex = min(6, N)
    arrays = dict(start_ep=e, start_t=s, real_strength=real_counts.astype(np.float16), example_steps=np.array(ex_steps),
                  examples_real=np.stack([eps[i]["obs"][t + 1 : t + 1 + H][ex_steps] for i, t in zip(e[:n_ex], s[:n_ex])]))
    results = dict(meta=dict(game=args.game, tag=args.tag, eval_seed=args.seed, eval_batch=args.batch, ckpt=args.ckpt, denoiser_ckpt=args.denoiser_ckpt, train_meta=meta, split=args.split,
                             starts=N, seeds=R, horizon=H, starts_mode=args.starts_mode, actions=args.actions, thresholds=thr,
                             conditions=[c[0] for c in conditions]), conditions={})
    out_dir = common.RUNS / "d2" / "diag" / args.tag
    for name, mode, opts, rs in conditions:
        t0 = time.time()
        counts = np.zeros((N, R, H, 2), np.float16)
        cent = np.zeros((N, R, H, 2, 2), np.float16)
        fg = np.zeros((N, R, H), np.float16)
        okf = np.zeros((N, R, H), bool)
        ex = None
        for r in range(R):
            for i in range(0, N, args.batch):
                ee, ss = e[i : i + args.batch], s[i : i + args.batch]
                ctx = data.gather_windows(eps, ee, ss, 4, device)
                acts = data.gather_windows(eps, ee, ss + H - 1, H + 3, device, key="act")
                fut = data.gather_windows(eps, ee, ss + H, H, device) if mode != "sampled" else None
                fr = sampling.rollout(den, opts, ctx, acts, H, mode=mode, gt_future=fut, recon_sigma=rs if rs in (None, "train") else float(rs),
                                      sigma_dist=sigma_dist, seed=args.seed * 100003 + r * 1009 + i,
                                      policy=agent.actor_critic if (args.actions == "policy" and mode == "sampled") else None)
                u8 = common.to_uint8(fr)
                counts[i : i + len(ee), r], cent[i : i + len(ee), r], okf[i : i + len(ee), r] = boxing.boxer_stats(u8)
                fg[i : i + len(ee), r] = boxing.foreground_energy(u8)
                if r == 0 and i == 0:
                    ex = u8[:n_ex][:, ex_steps]
                del fr, u8
        res = summarise(counts, real_counts, cent, real_cent, thr, H, seed=args.seed)
        res["foreground_energy_mean"] = fg.reshape(N * R, H).astype(np.float32).mean(0)
        res["canvas_ok_frac"] = okf.reshape(N * R, H).mean(0)   # frames that are still a recognisable ring (not noise / garbage)
        results["conditions"][name] = res
        arrays[f"strength_{name}"] = counts
        arrays[f"examples_{name}"] = ex
        v = res["vanished_any"]
        print(f"{name:>22s}: either boxer vanished by step " + ", ".join(f"{h}: {100 * p:5.1f}%" for h, p in v.items())
              + f"   [{time.time() - t0:.0f}s]", flush=True)
    results["real"] = dict(foreground_energy_mean=np.stack([boxing.foreground_energy(eps[i]["obs"][t + 1 : t + 1 + H]) for i, t in zip(e, s)]).mean(0))
    common.save_json(results, out_dir / "results.json")
    np.savez_compressed(out_dir / "arrays.npz", **arrays)
    print("->", out_dir / "results.json")


if __name__ == "__main__":
    main()
