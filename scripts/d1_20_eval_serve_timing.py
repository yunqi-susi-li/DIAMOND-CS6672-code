"""Direction 1, behavioural test: does the dream serve the ball on time?

For every serve pause in the held-out recordings: start a dream from 4 real frames inside the pause
(`--offsets`: how many frames after the point the dream starts), replay the recorded actions, generate
`--horizon` frames, and find the first generated frame in which the ball is back. Compare with the real game.

  on time = ball back as many frames after the scoring step as in the real game. The window is measured on
            the recordings themselves (every delay that occurs in >= 5% of the real pauses; 16-17 expected,
            since the emulator's serve timer runs for ~63 raw frames = 15.75 agent steps);
  early / late / never (within the horizon) otherwise.  `exact` = same frame as in this very recording.

Memory signal fed to a memory-conditioned denoiser (trained with scripts/train_denoiser.py --mem ...):
  model trained with --mem tau :   oracle clock (default)  |  --decode ac|re|acre : clock decoded from that
                                   LSTM's state by the linear probe of d1_10 (LSTM-decoded time)
  model trained with --mem ac|re|acre :  the LSTM state itself, updated on the frames the dream generates
  --mem-init full   LSTM state carried through the real episode up to the dream start (default)
  --mem-init burn4  LSTM state from a zero-init burn-in on the 4 context frames (DIAMOND's imagination init)
  --mem-init burn<K>  the same with the last K real frames, e.g. burn16 (follow-up of 2026-11-30)
Interventions (`--shift D`): clock + D, or the LSTM state taken from D frames later/earlier in the same
recording, while the 4 context frames stay untouched. If the model reads the memory as its clock, the serve
moves by -D frames.

Context baselines (2026-12-10, dx/ctxcond.py: --context K or --framepack in training): the dream starts from as
many real frames as the model takes (8 / 16 / 32, or 22 for FramePack) instead of 4. The pauses, the start
frames, the replayed actions and the noise seeds are the ones used for every other model. Where the longer
context reaches before the first frame of a recording it is filled as in training (zero frames, action 0);
`n_padded_context` in results.json counts those starts.

    python scripts/d1_20_eval_serve_timing.py --tag pretrained
    python scripts/d1_20_eval_serve_timing.py --tag tau_oracle --denoiser-ckpt runs/train/Pong/mem_tau/ckpt_final.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import agent_io, common, ctxcond, data, memcond, pong, sampling, states  # noqa: E402


def on_time_window(real_delays):
    """[lo, hi] spanning every serve delay that occurs in at least 5% of the real pauses."""
    vals, cnts = np.unique(np.asarray(real_delays), return_counts=True)
    keep = vals[cnts / cnts.sum() >= 0.05]
    return int(keep.min()), int(keep.max())


def outcome_table(delay_true, delay_dream, window, mask=None):
    """delay = frames between the scoring step and the serve; delay_dream = -1 if the ball never came back."""
    if mask is not None:
        delay_true, delay_dream = delay_true[mask], delay_dream[mask]
    n = len(delay_true)
    if n == 0:
        return dict(n=0)
    lo, hi = window
    never = delay_dream < 0
    on = (delay_dream >= lo) & (delay_dream <= hi)
    early = (~never) & (delay_dream < lo)
    late = (~never) & (delay_dream > hi)
    err = (delay_dream - delay_true)[~never]
    return dict(n=int(n), on_time=float(on.mean()), early=float(early.mean()), late=float(late.mean()), never=float(never.mean()),
                exact=float((delay_dream == delay_true).mean()),
                median_error=float(np.median(err)) if len(err) else float("nan"),
                mean_abs_error=float(np.abs(err).mean()) if len(err) else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="Pong")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="pretrained")
    ap.add_argument("--denoiser-ckpt", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--offsets", default="0,6,12")
    ap.add_argument("--dreams", type=int, default=16, help="dreams (noise seeds) per start")
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--mem-init", default="full", help="full | burn<K> (burn4, burn8, ...): zero-init LSTMs burnt in on the last K real frames")
    ap.add_argument("--decode", default=None, choices=[None, "ac", "re", "acre"])
    ap.add_argument("--shift", type=int, default=0)
    ap.add_argument("--variant", default="official", choices=list(sampling.VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=None)
    args = common.parsed(ap.parse_args())
    assert args.mem_init == "full" or (args.mem_init.startswith("burn") and args.mem_init[4:].isdigit()), args.mem_init
    burn_k = None if args.mem_init == "full" else int(args.mem_init[4:])   # follow-up 11-30: any burn-in length, not only 4

    device = common.get_device()
    common.seed_all(args.seed)
    agent, cfg = agent_io.build_agent(args.game, args.ckpt, device)
    den, meta = (agent.denoiser, {}) if args.denoiser_ckpt is None else ctxcond.load_trained_denoiser(agent, args.denoiser_ckpt)
    L = ctxcond.context_len(den)   # real frames the dream starts from: 4 = official; K for --context K; 22 for --framepack
    mem_src = meta.get("mem", "none")
    assert not (args.decode and mem_src != "tau"), "--decode needs a denoiser trained with --mem tau"
    opts = sampling.SamplerOpts(**{**sampling.SamplerOpts.from_official(agent_io.sampler_cfg(cfg)).__dict__, **sampling.VARIANTS[args.variant]})
    eps = data.load_episodes(args.game, args.split, args.max_episodes)
    H, R = args.horizon, args.dreams
    need_states = mem_src in ("ac", "re", "acre") or args.decode is not None
    lstm_src = args.decode or mem_src
    decoder = None
    if args.decode:
        decoder, src = memcond.load_clock_decoder(common.RUNS / "d1" / "probe" / f"clock_{args.decode}.pt", device)
        assert src == args.decode

    labels, pauses, cue_lag = [], [], []
    for ep in eps:
        present = pong.ball_present(ep["obs"])  # same pixel detector for the real game and for the dreams
        labels.append(pong.frame_labels(ep["rew"], present, clip=memcond.NUM_BINS - 1))
        ps = pong.find_pauses(ep["rew"], present)
        pauses.append(ps)
        _, cnt = pong.opp_paddle(ep["obs"])
        lags = []
        for pa in ps:  # frames between the last sighting of the opponent paddle and the serve
            vis = np.nonzero(cnt[pa.p + 1 : pa.r] > 0)[0]
            lags.append(pa.r - (pa.p + 1 + vis[-1]) if len(vis) else pa.r - pa.p)
        cue_lag.append(lags)
    real_delays = [pa.delay for ps in pauses for pa in ps]
    if not real_delays:
        raise RuntimeError("no serve pause found in the recordings")
    window = on_time_window(real_delays)
    hist = {int(k): int(v) for k, v in zip(*np.unique(real_delays, return_counts=True))}
    print(f"real serve delays (frames after the scoring step): {hist}  ->  on time = {window[0]}..{window[1]}", flush=True)
    ex = states.StateExtractor(agent, device) if need_states else None
    feats = [ex.episode_feats(ep) for ep in eps] if need_states else None
    full = [ex.full_states(f) for f in feats] if need_states else None

    results = dict(meta=dict(game=args.game, tag=args.tag, eval_seed=args.seed, eval_batch=args.batch, denoiser_ckpt=args.denoiser_ckpt, train_meta=meta, mem=mem_src, mem_init=args.mem_init,
                             decode=args.decode, shift=args.shift, variant=args.variant, dreams=R, horizon=H, split=args.split,
                             on_time_window=list(window), real_delay_hist=hist, context_len=L), offsets={})

    # ---- one-step check with REAL context (and real memory): is the ball drawn exactly at the real serve frame? ----
    def mem_at(ee, ff):
        if mem_src == "none":
            return None
        if not need_states:
            return torch.tensor([int(labels[a]["since"][b]) for a, b in zip(ee, ff)], device=device)
        cat = lambda a, b: full[a][lstm_src][b] if lstm_src != "acre" else np.concatenate((full[a]["ac"][b], full[a]["re"][b]))  # noqa: E731
        st = torch.from_numpy(np.stack([cat(a, b) for a, b in zip(ee, ff)]).astype(np.float32)).to(device)
        return st if decoder is None else decoder(st).argmax(1)

    pr = np.array([(i, pa.r) for i, ps in enumerate(pauses) for pa in ps if pa.r >= 6])
    if len(pr):
        g = torch.Generator(device=device).manual_seed(args.seed)
        one = {}
        for name, tgt in (("ball_drawn_at_real_serve_frame", pr[:, 1]), ("ball_drawn_one_frame_too_early", pr[:, 1] - 1)):
            hit = []
            for i in range(0, len(pr), 512):
                ee, tt = pr[i : i + 512, 0], tgt[i : i + 512]
                x = sampling.sample_next(den, opts, data.gather_windows(eps, ee, tt - 1, L, device, pad=True), data.gather_windows(eps, ee, tt - 1, L, device, key="act", pad=True),
                                         mem=mem_at(ee, tt - 1), generator=g)
                hit.append(pong.ball_present(common.to_uint8(x)))
            one[name] = float(np.concatenate(hit).mean())
        one["n"] = int(len(pr))
        results["one_step_real_context"] = one
        print(f"one step from real context: ball drawn at the real serve frame {100 * one['ball_drawn_at_real_serve_frame']:.1f}%, "
              f"one frame too early {100 * one['ball_drawn_one_frame_too_early']:.1f}%  (n = {one['n']})", flush=True)
    arrays = {}
    for off in [int(o) for o in args.offsets.split(",")]:
        rows = []
        for i, ep in enumerate(eps):
            T = len(ep["act"])
            for k, pa in enumerate(pauses[i]):
                s = pa.p + 1 + off
                if s >= pa.r or s < 3 or s + H >= T or not (0 <= s + args.shift < T):
                    continue
                rows.append((i, s, pa.p, pa.r, float(ep["eps"]), cue_lag[i][k], pa.scorer))
        if not rows:
            continue
        rows = np.array(rows)
        e, s, p, r = (rows[:, j].astype(int) for j in range(4))
        N = len(e)
        dream_serve = np.zeros((N, R), int)
        first = max(0, 1 - off)  # ignore the frame right after the point (it can still show the leaving ball)
        chunk = max(1, args.batch // R)
        for i in range(0, N, chunk):
            ee, ss = e[i : i + chunk], s[i : i + chunk]
            rep = lambda x: x.repeat_interleave(R, 0)  # noqa: E731
            ctx = rep(data.gather_windows(eps, ee, ss, L, device, pad=True))
            acts = rep(data.gather_windows(eps, ee, ss + H - 1, H + L - 1, device, key="act", pad=True))
            provider = None
            if mem_src != "none":
                if need_states:
                    sm = ss + args.shift
                    if args.mem_init == "full":
                        ac0 = np.stack([full[a]["ac"][b] for a, b in zip(ee, sm)]); re0 = np.stack([full[a]["re"][b] for a, b in zip(ee, sm)])
                    else:
                        st = ex.burnin_states(feats, ee, sm, burn_k)
                        ac0, re0 = st["ac"], st["re"]
                    to = lambda x: rep(torch.from_numpy(x.astype(np.float32)).to(device))  # noqa: E731
                    provider = memcond.LstmProvider(agent, lstm_src, to(ac0), to(re0), decode=decoder)
                else:
                    tau0 = torch.tensor([int(labels[a]["since"][b]) for a, b in zip(ee, ss)], device=device)
                    provider = memcond.TauProvider(rep(tau0), shift=args.shift)
            fr = sampling.rollout(den, opts, ctx, acts, H, mode="sampled", seed=args.seed * 100003 + off * 1009 + i, mem_provider=provider)
            idx = pong.serve_frame(common.to_uint8(fr), first=first)        # index among generated frames, -1 = never
            dream_serve[i : i + len(ee)] = np.where(idx >= 0, np.repeat(ss, R) + 1 + idx, -1).reshape(len(ee), R)
        delay_true = np.repeat(r - p, R)
        delay_dream = np.where(dream_serve >= 0, dream_serve - p[:, None], -1).reshape(-1)
        eps_r, lag_r = np.repeat(rows[:, 4], R), np.repeat(rows[:, 5], R)
        normal = eps_r <= 0.05
        res = dict(
            n_pauses=N, all=outcome_table(delay_true, delay_dream, window), normal=outcome_table(delay_true, delay_dream, window, normal),
            perturbed=outcome_table(delay_true, delay_dream, window, ~normal),
            normal_cue_inside=outcome_table(delay_true, delay_dream, window, normal & (lag_r <= 3)),
            normal_cue_outside=outcome_table(delay_true, delay_dream, window, normal & (lag_r >= 5)),
            perturbed_cue_inside=outcome_table(delay_true, delay_dream, window, (~normal) & (lag_r <= 3)),
            perturbed_cue_outside=outcome_table(delay_true, delay_dream, window, (~normal) & (lag_r >= 5)),
        )
        err = (delay_dream - delay_true)[delay_dream >= 0]
        res["error_hist"] = {int(k): int((err == k).sum()) for k in range(-16, 25)}
        res["n_padded_context"] = int((s < L - 1).sum())   # starts whose context reaches before the recording (0 for 4-frame models)
        results["offsets"][off] = res
        arrays[f"off{off}_episode"] = e
        arrays[f"off{off}_score_step"] = p
        arrays[f"off{off}_delay_true"] = (r - p).astype(np.int16)
        arrays[f"off{off}_delay_dream"] = np.where(dream_serve >= 0, dream_serve - p[:, None], -1).astype(np.int16)
        arrays[f"off{off}_eps"] = rows[:, 4].astype(np.float32)
        arrays[f"off{off}_cue_lag"] = rows[:, 5].astype(np.int16)
        a = res["all"]
        print(f"start {off:2d} frames after the point: {N} pauses x {R} dreams | on time {100 * a['on_time']:.1f}%  early {100 * a['early']:.1f}%  "
              f"late {100 * a['late']:.1f}%  never {100 * a['never']:.1f}% | normal {100 * res['normal'].get('on_time', float('nan')):.1f}%  "
              f"perturbed {100 * res['perturbed'].get('on_time', float('nan')):.1f}% | median error {a['median_error']:+.1f}", flush=True)
    out = common.RUNS / "d1" / "serve" / args.tag
    common.save_json(results, out / "results.json")
    np.savez_compressed(out / "arrays.npz", **arrays)
    print("->", out / "results.json")


if __name__ == "__main__":
    main()
