"""Direction 1, follow-up of 2026-11-30 (no training): is the clock still readable from the LSTM state INSIDE the dream?

On real frames the linear decoder of d1_10 reads "frames since the last point" out of the LSTM state almost
exactly. A denoiser conditioned on that state (--mem re) still serves on time in ~72% of its seed-0 dreams
(94.8% with an oracle clock). In a dream the LSTM runs on the frames the model generates. This script repeats
the dreams of d1_20 (same pauses, same seeds, same batches) and, at every dream step, applies the SAME decoder
to the state the denoiser is conditioned on at that step:

  read[j] = clock decoded from the state at dream frame s+j   (frames up to s are real, later ones generated)
  true[j] = off + j                                          (frames since the scoring step; s = p + 1 + off)

  read stays right, serve still wrong  ->  consistent with imperfect downstream use of a decodable signal
  read goes wrong before the serve     ->  consistent with drift in the decoded clock

Per start offset it reports the decoding error on real frames and in the dream (pause frames only; in a dream
only up to its own serve, because a drawn ball changes what the state means), and, for the dreams that serve
early / late / never, what the decoder read at the decisive step.

    python scripts/d1_30_dream_state_probe.py --tag mem_re --denoiser-ckpt $DX_BASE/train/Pong/mem_re/ckpt_final.pt \
        --decoder $DX_BASE/d1/probe/clock_re.pt --check-against $DX_BASE/d1/serve/mem_re/arrays.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import agent_io, common, data, memcond, pong, sampling, states  # noqa: E402

N_TAU = 18  # clock values 0..17 are reported one by one (a pause lasts 15-16 frames)


class Recorder:
    """Stands between the rollout and the dream's memory provider: passes everything through and keeps, for every
    step, the clock that the decoder reads out of the state the denoiser is about to be conditioned on."""

    def __init__(self, provider, decoder) -> None:
        self.provider, self.decoder, self.read = provider, decoder, []

    @torch.no_grad()
    def current(self):
        m = self.provider.current()
        self.read.append(self.decoder(m).argmax(1).to(torch.int16).cpu())
        return m

    def step(self, prev, act, new) -> None:
        self.provider.step(prev, act, new)


def on_time_window(real_delays):
    """As in d1_20: [lo, hi] spanning every serve delay that occurs in at least 5% of the real pauses."""
    vals, cnts = np.unique(np.asarray(real_delays), return_counts=True)
    keep = vals[cnts / cnts.sum() >= 0.05]
    return int(keep.min()), int(keep.max())


def _mean(x, m):
    return float(x[m].mean()) if m.any() else float("nan")


def analyse(off, delay_true, idx, read_dream, read_real, window):
    """delay_true (N,) real serve delay; idx (N, R) dream step that drew the ball (-1 = never);
    read_dream (N, R, H) and read_real (N, H): decoded clock at each step's state."""
    N, R, H = read_dream.shape
    lo, hi = window
    j = np.arange(H)
    tau = np.minimum(off + j, memcond.NUM_BINS - 1)            # true clock at each step's state
    due = np.clip(delay_true - 2 - off, 0, H - 1)              # the step whose state has to trigger the real serve
    in_pause = j[None, :] <= due[:, None]                      # (N, H) states up to that one
    before_serve = (idx[:, :, None] < 0) | (j[None, None, :] <= idx[:, :, None])
    m_dream = in_pause[:, None, :] & before_serve              # (N, R, H) pause states of a dream, up to its own serve
    err_real = np.abs(read_real.astype(int) - tau[None, :])
    sgn_dream = read_dream.astype(int) - tau[None, None, :]
    err_dream = np.abs(sgn_dream)

    delay_dream = np.where(idx >= 0, off + idx + 2, -1)        # same definition as d1_20
    never = idx < 0
    on = (delay_dream >= lo) & (delay_dream <= hi)
    early = (~never) & (delay_dream < lo)
    late = (~never) & (delay_dream > hi)
    groups = dict(all=np.ones_like(never), on_time=on, early=early, late=late, never=never)

    out = dict(n_pauses=int(N), n_dreams=int(N * R), outcomes={g: float(m.mean()) for g, m in groups.items() if g != "all"},
               clock_mae_real=_mean(err_real, in_pause), clock_exact_real=_mean(err_real == 0, in_pause),
               clock_mae_dream=_mean(err_dream, m_dream), clock_exact_dream=_mean(err_dream == 0, m_dream),
               clock_bias_dream=_mean(sgn_dream, m_dream),
               clock_mae_dream_by_outcome={g: _mean(err_dream, m_dream & m[:, :, None]) for g, m in groups.items()},
               clock_bias_dream_by_outcome={g: _mean(sgn_dream, m_dream & m[:, :, None]) for g, m in groups.items()})

    # the same errors, one true clock value at a time (clock value t belongs to step t - off)
    bt = dict(tau=list(range(N_TAU)), real=[], n_real=[], dream=[], n_dream=[], dream_bias=[],
              dream_bias_by_outcome={g: [] for g in groups})
    for t in range(N_TAU):
        k = t - off
        if not 0 <= k < H:
            for key in ("real", "dream", "dream_bias"):
                bt[key].append(float("nan"))
            bt["n_real"].append(0); bt["n_dream"].append(0)
            for g in groups:
                bt["dream_bias_by_outcome"][g].append(float("nan"))
            continue
        bt["real"].append(_mean(err_real[:, k], in_pause[:, k])); bt["n_real"].append(int(in_pause[:, k].sum()))
        bt["dream"].append(_mean(err_dream[:, :, k], m_dream[:, :, k])); bt["n_dream"].append(int(m_dream[:, :, k].sum()))
        bt["dream_bias"].append(_mean(sgn_dream[:, :, k], m_dream[:, :, k]))
        for g, m in groups.items():
            bt["dream_bias_by_outcome"][g].append(_mean(sgn_dream[:, :, k], m_dream[:, :, k] & m))
    out["by_true_clock"] = bt

    # the decisive steps. The real game serves when the clock is delay - 2, i.e. in [lo - 2, hi - 2].
    def where(read):
        read = np.asarray(read)
        if len(read) == 0:
            return dict(n=0)
        return dict(n=int(len(read)), serve_time=float(((read >= lo - 2) & (read <= hi - 2)).mean()),
                    earlier=float((read < lo - 2).mean()), later=float((read > hi - 2).mean()), mean_read=float(read.mean()))

    rows = np.arange(N)
    out["real_at_due_step"] = where(read_real[rows, due])       # reference: real frames, the state that triggers the real serve
    at_serve = {}                                              # dreams with a serve: the state that drew the ball
    for g in ("on_time", "early", "late"):
        nn, rr = np.nonzero(groups[g])
        d = where(read_dream[nn, rr, idx[nn, rr]])
        d["mean_true"] = float(tau[idx[nn, rr]].mean()) if len(nn) else float("nan")
        at_serve[g] = d
    out["dream_at_serve_step"] = at_serve
    read_due = read_dream[rows[:, None], np.arange(R)[None, :], due[:, None]]   # (N, R)
    at_due = {}                                                # dreams without a ball yet at the step the real game serves
    for g in ("late", "never"):
        d = where(read_due[groups[g]])
        d["mean_true"] = float(np.broadcast_to((delay_true - 2)[:, None], (N, R))[groups[g]].mean()) if groups[g].any() else float("nan")
        at_due[g] = d
    out["dream_at_due_step"] = at_due
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="Pong")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="pretrained")
    ap.add_argument("--denoiser-ckpt", required=True, help="denoiser trained with --mem ac | re | acre")
    ap.add_argument("--decoder", required=True, help="clock decoder of d1_10 for the same LSTM (clock_<source>.pt)")
    ap.add_argument("--check-against", default=None, help="arrays.npz of d1_20 for the same denoiser: are these the same dreams?")
    ap.add_argument("--split", default="test")
    ap.add_argument("--offsets", default="0,6,12")
    ap.add_argument("--dreams", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--mem-init", default="full", help="full | burn<K>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=None)
    args = common.parsed(ap.parse_args())
    assert args.mem_init == "full" or (args.mem_init.startswith("burn") and args.mem_init[4:].isdigit()), args.mem_init
    burn_k = None if args.mem_init == "full" else int(args.mem_init[4:])

    device = common.get_device()
    common.seed_all(args.seed)
    agent, cfg = agent_io.build_agent(args.game, args.ckpt, device)
    den, meta = memcond.load_trained_denoiser(agent, args.denoiser_ckpt)
    src = meta.get("mem", "none")
    assert src in ("ac", "re", "acre"), f"needs a denoiser conditioned on an LSTM state, this one has --mem {src}"
    decoder, dec_src = memcond.load_clock_decoder(args.decoder, device)
    assert dec_src == src, f"decoder is for '{dec_src}', the denoiser reads '{src}'"
    opts = sampling.SamplerOpts.from_official(agent_io.sampler_cfg(cfg))
    eps = data.load_episodes(args.game, args.split, args.max_episodes)
    H, R = args.horizon, args.dreams

    pauses = [pong.find_pauses(ep["rew"], pong.ball_present(ep["obs"])) for ep in eps]
    real_delays = [pa.delay for ps in pauses for pa in ps]
    if not real_delays:
        raise RuntimeError("no serve pause found in the recordings")
    window = on_time_window(real_delays)
    print(f"on time = serve {window[0]}..{window[1]} frames after the scoring step, i.e. the real game serves at clock {window[0] - 2}..{window[1] - 2}", flush=True)
    ex = states.StateExtractor(agent, device)
    feats = [ex.episode_feats(ep) for ep in eps]
    full = [ex.full_states(f) for f in feats]
    vec = lambda a, b: full[a][src][b] if src != "acre" else np.concatenate((full[a]["ac"][b], full[a]["re"][b]))  # noqa: E731

    results = dict(meta=dict(game=args.game, tag=args.tag, denoiser_ckpt=args.denoiser_ckpt, decoder=args.decoder, train_meta=meta, mem=src,
                             mem_init=args.mem_init, dreams=R, horizon=H, split=args.split, on_time_window=list(window)), offsets={})
    check = np.load(args.check_against) if args.check_against else None
    arrays = {}
    for off in [int(o) for o in args.offsets.split(",")]:
        rows = []
        for i, ep in enumerate(eps):  # same selection and order as d1_20
            T = len(ep["act"])
            for pa in pauses[i]:
                s = pa.p + 1 + off
                if s >= pa.r or s < 3 or s + H >= T:
                    continue
                rows.append((i, s, pa.p, pa.r, float(ep["eps"])))
        if not rows:
            continue
        rows = np.array(rows)
        e, s, p, r = (rows[:, k].astype(int) for k in range(4))
        N = len(e)
        idx = np.zeros((N, R), int)
        read_dream = np.zeros((N, R, H), np.int16)
        read_real = np.zeros((N, H), np.int16)
        first = max(0, 1 - off)
        chunk = max(1, args.batch // R)
        for i in range(0, N, chunk):
            ee, ss = e[i : i + chunk], s[i : i + chunk]
            rep = lambda x: x.repeat_interleave(R, 0)  # noqa: E731
            ctx = rep(data.gather_windows(eps, ee, ss, 4, device))
            acts = rep(data.gather_windows(eps, ee, ss + H - 1, H + 3, device, key="act"))
            if burn_k is None:
                ac0 = np.stack([full[a]["ac"][b] for a, b in zip(ee, ss)]); re0 = np.stack([full[a]["re"][b] for a, b in zip(ee, ss)])
            else:
                st = ex.burnin_states(feats, ee, ss, burn_k)
                ac0, re0 = st["ac"], st["re"]
            to = lambda x: rep(torch.from_numpy(x.astype(np.float32)).to(device))  # noqa: E731
            rec = Recorder(memcond.LstmProvider(agent, src, to(ac0), to(re0)), decoder)
            fr = sampling.rollout(den, opts, ctx, acts, H, mode="sampled", seed=args.seed * 100003 + off * 1009 + i, mem_provider=rec)
            idx[i : i + len(ee)] = pong.serve_frame(common.to_uint8(fr), first=first).reshape(len(ee), R)
            read_dream[i : i + len(ee)] = torch.stack(rec.read, 1).numpy().reshape(len(ee), R, H)
            real_states = torch.from_numpy(np.stack([np.stack([vec(a, b + k) for k in range(H)]) for a, b in zip(ee, ss)]).astype(np.float32)).to(device)
            with torch.no_grad():
                read_real[i : i + len(ee)] = decoder(real_states.reshape(len(ee) * H, -1)).argmax(1).reshape(len(ee), H).cpu().numpy()
            del fr
        delay_true = r - p
        res = analyse(off, delay_true, idx, read_dream, read_real, window)
        delay_dream = np.where(idx >= 0, off + idx + 2, -1).astype(np.int16)
        if check is not None and f"off{off}_delay_dream" in check.files:
            ref = check[f"off{off}_delay_dream"]
            res["same_dreams_as_d1_20"] = float((ref == delay_dream).mean()) if ref.shape == delay_dream.shape else float("nan")
        results["offsets"][off] = res
        arrays[f"off{off}_delay_true"] = delay_true.astype(np.int16)
        arrays[f"off{off}_delay_dream"] = delay_dream
        arrays[f"off{off}_read_dream"] = read_dream.astype(np.int8)
        arrays[f"off{off}_read_real"] = read_real.astype(np.int8)
        arrays[f"off{off}_eps"] = rows[:, 4].astype(np.float32)

        o, pct = res["outcomes"], lambda x: f"{100 * x:.1f}%"  # noqa: E731
        bo = res["clock_mae_dream_by_outcome"]
        print(f"start {off:2d} frames after the point: {N} pauses x {R} dreams | on time {pct(o['on_time'])}  early {pct(o['early'])}  "
              f"late {pct(o['late'])}  never {pct(o['never'])}"
              + (f" | serve delays identical to d1_20 in {pct(res['same_dreams_as_d1_20'])} of the dreams" if "same_dreams_as_d1_20" in res else ""), flush=True)
        print(f"   decoded clock, mean |error| in frames, pause frames: real {res['clock_mae_real']:.2f} | dream {res['clock_mae_dream']:.2f} "
              f"(mean signed error {res['clock_bias_dream']:+.2f}) | dream by outcome: on time {bo['on_time']:.2f}, early {bo['early']:.2f}, "
              f"late {bo['late']:.2f}, never {bo['never']:.2f}", flush=True)
        rd = res["real_at_due_step"]
        print(f"   real frames, state that triggers the real serve: decoder reads a serve-time clock in {pct(rd['serve_time'])}", flush=True)
        for g, d in res["dream_at_serve_step"].items():
            if d["n"]:
                print(f"   {g:>7s} dreams ({d['n']}), state that drew the ball: decoder reads a serve-time clock in {pct(d['serve_time'])}, "
                      f"an earlier clock in {pct(d['earlier'])}, a later clock in {pct(d['later'])}  (mean read {d['mean_read']:.1f}, mean true {d['mean_true']:.1f})", flush=True)
        for g, d in res["dream_at_due_step"].items():
            if d["n"]:
                print(f"   {g:>7s} dreams ({d['n']}), step at which the real game serves: decoder reads a serve-time clock in {pct(d['serve_time'])}, "
                      f"an earlier clock in {pct(d['earlier'])}, a later clock in {pct(d['later'])}  (mean read {d['mean_read']:.1f}, mean true {d['mean_true']:.1f})", flush=True)
    out = common.RUNS / "d1" / "dream_probe" / args.tag
    common.save_json(results, out / "results.json")
    np.savez_compressed(out / "arrays.npz", **arrays)
    print("->", out / "results.json")


if __name__ == "__main__":
    main()
