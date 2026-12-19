"""Direction 2, mechanism test (no training): what does the model do with a boxer that is already faint or
missing in its context?

A boxer can only disappear for good if imperfections feed on themselves. This script measures that directly,
one step at a time, with controlled edits of REAL contexts (the same logic as moving the opponent's paddle in
the Pong hacker project). For a real 4-frame context it changes only how strongly ONE boxer is drawn:

  fade a     the boxer is drawn at contrast a in all 4 context frames (a = 1 is the unedited control)
  erase j    the boxer is removed from the j most recent context frames (j = 4: it is in none of them)

then samples the next frame and measures the boxer's strength in it, relative to the real next frame.

  Return map (fade): output contrast as a function of input contrast.
    on the diagonal   the model copies whatever contrast it is given: an error, once made, stays
    below it          a faint boxer comes out fainter still: fading compounds, the boxer is lost
    above it          the model restores the boxer: errors are corrected
  Erase: can the model redraw a boxer that is missing from its latest frame(s) but visible in older ones?

All conditions of one start state use the same initial noise, so differences are due to the edit alone.

    python scripts/d2_15_context_interventions.py --tag pretrained
    python scripts/d2_15_context_interventions.py --tag sampled_k7 --denoiser-ckpt runs/train/Boxing/sampled_k7/ckpt_final.pt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import agent_io, boxing, common, data, sampling  # noqa: E402


def cond_name(kind, who, value):
    return "none" if kind == "none" else f"{kind}_{who}_{value:g}"


def pick_starts(eps, n, thr, rng):
    """Random (episode, t) with both boxers clearly drawn in the context frames t-3..t and in the real next frame."""
    cand = []
    for i, ep in enumerate(eps):
        s = boxing.boxer_strength(ep["obs"])
        ok = (s[:, 0] >= 2 * thr["white"]) & (s[:, 1] >= 2 * thr["black"])
        run = ok.copy()
        for k in range(1, 5):                      # run[t]: ok on t-3..t+1
            run[:-k] &= ok[k:]
        t = np.nonzero(run[: len(ok) - 4])[0] + 3  # run index u covers frames u..u+4 -> last context frame t = u+3
        cand += [(i, int(x)) for x in t]
    cand = np.array(cand)
    if len(cand) == 0:
        raise RuntimeError("no start state with both boxers visible in 5 consecutive frames")
    sel = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
    return cand[sel, 0], cand[sel, 1], len(cand)


def boot_median(x, n_boot, rng):
    """Median over start states with a percentile-bootstrap 95% interval. x: (N,)."""
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(median=float("nan"), lo=float("nan"), hi=float("nan"), q25=float("nan"), q75=float("nan"), n=0)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    b = np.median(x[idx], 1)
    return dict(median=float(np.median(x)), lo=float(np.quantile(b, 0.025)), hi=float(np.quantile(b, 0.975)),
                q25=float(np.quantile(x, 0.25)), q75=float(np.quantile(x, 0.75)), n=int(len(x)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="Boxing")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="pretrained", help="agent weights: pretrained | random | path")
    ap.add_argument("--denoiser-ckpt", default=None, help="denoiser trained with scripts/train_denoiser.py")
    ap.add_argument("--split", default="test")
    ap.add_argument("--starts", type=int, default=512)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--alphas", default="1,0.85,0.7,0.55,0.4,0.25")
    ap.add_argument("--variants", default="official,init_sigma")
    ap.add_argument("--batch", type=int, default=512)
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
        assert meta.get("mem", "none") == "none", "memory-conditioned denoisers are not supported here"
    den = agent.denoiser
    base = sampling.SamplerOpts.from_official(agent_io.sampler_cfg(cfg))
    eps = data.load_episodes(args.game, args.split, args.max_episodes)
    det = common.RUNS / "detectors" / f"{args.game}.json"
    thr = common.load_json(det)["thresholds"] if det.is_file() else dict(boxing.DEFAULT_THR)
    e, s, n_cand = pick_starts(eps, args.starts, thr, rng)
    N, R = len(e), args.seeds
    alphas = sorted({float(a) for a in args.alphas.split(",")} - {1.0}, reverse=True)

    ctx_u8 = np.stack([eps[i]["obs"][t - 3 : t + 1] for i, t in zip(e, s)])          # (N, 4, 64, 64, 3) real context
    nxt_u8 = np.stack([eps[i]["obs"][t + 1] for i, t in zip(e, s)])                  # (N, 64, 64, 3) real next frame
    acts = torch.from_numpy(np.stack([eps[i]["act"][t - 3 : t + 1] for i, t in zip(e, s)]).astype(np.int64)).to(device)
    real_next_s, real_next_c, _ = boxing.boxer_stats(nxt_u8)                         # (N, 2), (N, 2, 2)
    real_last_s = boxing.boxer_strength(ctx_u8[:, -1])

    conds = [("none", None, 1.0)]
    conds += [("fade", w, a) for w in boxing.NAMES for a in alphas]
    conds += [("erase", w, float(j)) for w in boxing.NAMES for j in (1, 2, 3, 4)]
    print(f"{N} start states (of {n_cand} candidates), {R} noise seeds, {len(conds)} conditions, thresholds {thr}")

    def edited(kind, who, value):
        if kind == "none":
            return ctx_u8
        c = ctx_u8.copy()
        if kind == "fade":
            c[:] = boxing.scale_contrast(c, who, value)
        else:
            j = int(value)
            c[:, 4 - j :] = boxing.scale_contrast(c[:, 4 - j :], who, 0.0)
        return c

    results = dict(meta=dict(game=args.game, tag=args.tag, ckpt=args.ckpt, denoiser_ckpt=args.denoiser_ckpt, train_meta=meta, split=args.split,
                             starts=N, seeds=R, alphas=[1.0] + alphas, thresholds=thr, variants=args.variants.split(","),
                             conditions=[cond_name(*c) for c in conds]), variants={})
    arrays = dict(start_ep=e, start_t=s, real_next=nxt_u8[:4], real_context_last=ctx_u8[:4, -1])
    for variant in args.variants.split(","):
        opts = sampling.SamplerOpts(**{**base.__dict__, **sampling.VARIANTS[variant]})
        V = {}
        t0 = time.time()
        for kind, who, value in conds:
            name = cond_name(kind, who, value)
            c_u8 = edited(kind, who, value)
            out_s = np.zeros((N, R, 2), np.float32)
            out_c = np.zeros((N, R, 2, 2), np.float32)
            out_ok = np.zeros((N, R), bool)
            for r in range(R):
                for i in range(0, N, args.batch):
                    g = torch.Generator(device=device).manual_seed(args.seed * 100003 + r * 1009 + i)   # same noise for every condition
                    ctx = common.to_float(torch.from_numpy(c_u8[i : i + args.batch]).to(device))
                    x = sampling.sample_next(den, opts, ctx, acts[i : i + args.batch], generator=g)
                    u8 = common.to_uint8(x)
                    out_s[i : i + len(u8), r], out_c[i : i + len(u8), r], out_ok[i : i + len(u8), r] = boxing.boxer_stats(u8)
                    if r == 0 and i == 0:
                        arrays[f"ex_{variant}_{name}_context_last"] = c_u8[:4, -1]
                        arrays[f"ex_{variant}_{name}_generated"] = u8[:4]
            ratio = out_s / np.maximum(real_next_s[:, None], 1e-6)                          # (N, R, 2)
            pos = np.linalg.norm(out_c - real_next_c[:, None], axis=-1)                     # (N, R, 2), NaN if not drawn
            in_ratio = boxing.boxer_strength(c_u8[:, -1]) / np.maximum(real_last_s, 1e-6)   # (N, 2) measured contrast of the last context frame
            rec = dict(kind=kind, who=who, value=value, out={}, input_ratio_median={}, vanished_frac={}, canvas_ok_frac=float(out_ok.mean()))
            for k, w in enumerate(boxing.NAMES):
                rec["out"][w] = boot_median(ratio[:, :, k].mean(1), 1000, np.random.default_rng(args.seed + 17))
                rec["out"][w]["position_error_median"] = float(np.nanmedian(pos[:, :, k])) if np.isfinite(pos[:, :, k]).any() else float("nan")
                rec["input_ratio_median"][w] = float(np.median(in_ratio[:, k]))
                rec["vanished_frac"][w] = float((out_s[:, :, k] < thr[w]).mean())
            V[name] = rec
            arrays[f"ratio_{variant}_{name}"] = ratio.astype(np.float16)
            if kind == "none":
                print(f"[{variant}] no edit: output strength / real = white {rec['out']['white']['median']:.2f}, black {rec['out']['black']['median']:.2f}", flush=True)
            else:
                o = rec["out"][who]
                print(f"[{variant}] {kind:5s} {who:5s} {value:4g}: input {rec['input_ratio_median'][who]:.2f} -> output {o['median']:.2f} "
                      f"[{o['lo']:.2f}, {o['hi']:.2f}]   other boxer {rec['out'][boxing.NAMES[1 - boxing.NAMES.index(who)]]['median']:.2f}", flush=True)
        results["variants"][variant] = V
        print(f"[{variant}] done in {time.time() - t0:.0f}s")
    out_dir = common.RUNS / "d2" / "interv" / args.tag
    common.save_json(results, out_dir / "results.json")
    np.savez_compressed(out_dir / "arrays.npz", **arrays)
    print("->", out_dir / "results.json")


if __name__ == "__main__":
    main()
