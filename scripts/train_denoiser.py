"""Train / fine-tune DIAMOND's diffusion world model (denoiser only) on the fixed recorded dataset, with a
selectable training-time context regime and optional memory conditioning. One script, both directions.

Direction 2 arms (Boxing): what is fed back into the context during training
    --feedback none    --ar-steps K   pure teacher forcing (ground-truth contexts), K+1 targets per segment
    --feedback recon   --ar-steps 1   DIAMOND's original strategy (official loss, verified bit-equal)
    --feedback recon   --ar-steps K   extended reconstruction feedback (K > 1)
    --feedback sampled --ar-steps K   self-rollout: inference-style samples fed back, denoising loss kept
  follow-up of 2026-11-30:
    --feedback mixed   --ar-steps K --mix-p P   per segment: self-rollout with probability P, else teacher forcing
    --feedback none    --ar-steps K --ctx-noise-max S   teacher forcing with Gaussian noise on the context frames,
                                      level ~ U(0, S) per sample (noise augmentation after GameNGen)
Direction 1 arms (Pong): extra conditioning signal
    --mem none | tau | ac | re | acre     [--mem-shuffle: same signal, permuted within the batch = control]
Context baselines without memory input (2026-12-10, dx/ctxcond.py), compared with --mem re:
    --context K     the original with K = 8 / 16 / 32 conditioning frames instead of 4 (num_steps_conditioning = K)
    --framepack     FramePack (NeurIPS 2025) frame packing in the input layer: 16 frames at kernel 4, 2 frames at
                    kernel 2, DIAMOND's own 4 frames at full resolution; everything else as in the original

By default the batch size is 64 // (ar_steps + 1), so every arm sees the same number of target frames per
optimisation step (the official setting is batch 32 x 2 targets). Everything else follows the official
config: AdamW lr 1e-4, weight decay 1e-2, eps 1e-8, 100 warm-up steps, grad-norm clip 1.0.
Interrupted training resumes from ckpt_last.pt.

    python scripts/train_denoiser.py --game Boxing --tag ar7_sampled --feedback sampled --ar-steps 7 --steps 20000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import agent_io, common, ctxcond, data, memcond, pong, sampling, states, train  # noqa: E402

from hydra.utils import instantiate  # noqa: E402
from models.diffusion import Denoiser  # noqa: E402  (official)
from utils import configure_opt, get_lr_sched  # noqa: E402  (official)


def build_membank(args, agent, eps, device):
    since = [pong.frame_labels(ep["rew"], ep["nat"][:, 0] > 0, clip=memcond.NUM_BINS - 1)["since"] for ep in eps] if args.game == "Pong" else None
    st = None
    if args.mem != "tau":
        ex = states.StateExtractor(agent, device)
        st = []
        for i, ep in enumerate(eps):
            st.append(ex.full_states(ex.episode_feats(ep)))
            if (i + 1) % 10 == 0 or i + 1 == len(eps):
                print(f"  LSTM states for memory conditioning: episode {i + 1}/{len(eps)}", flush=True)
    return memcond.MemBank(args.mem, since, st, device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--init", default="pretrained", help="pretrained | scratch (denoiser re-initialised)")
    ap.add_argument("--ckpt", default="pretrained", help="agent weights used for init and for the LSTMs: pretrained | random | path")
    ap.add_argument("--feedback", default="recon", choices=train.FEEDBACKS)
    ap.add_argument("--ar-steps", type=int, default=1)
    ap.add_argument("--mix-p", type=float, default=0.5, help="--feedback mixed: share of segments trained with sampled feedback")
    ap.add_argument("--ctx-noise-max", type=float, default=0.0, help="noise augmentation: context noise level ~ U(0, this), frame units; 0 = off")
    ap.add_argument("--mem", default="none", choices=("none",) + memcond.MEM_SOURCES)
    ap.add_argument("--mem-shuffle", action="store_true")
    ap.add_argument("--context", type=int, default=None, help="number of conditioning frames (official: 4); 8 / 16 / 32 = the longer-context baseline")
    ap.add_argument("--framepack", action="store_true", help="FramePack frame packing in the input layer (dx/ctxcond.py)")
    ap.add_argument("--fp-init", default="interp", choices=("interp", "zero"), help="--framepack: interp = FramePack's rule (from the pretrained projection); zero = no effect at step 0")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--max-episodes", type=int, default=None)
    args = common.parsed(ap.parse_args())

    device = common.get_device()
    common.seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True  # as in the official Trainer
    run_dir = common.RUNS / "train" / args.game / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "ckpt_final.pt").is_file():
        print(f"[skip] {run_dir} is finished")
        return
    bs = args.batch_size or max(1, 64 // (args.ar_steps + 1))

    agent, cfg = agent_io.build_agent(args.game, args.ckpt, device)
    if args.init == "scratch":
        torch.manual_seed(args.seed)
        den = Denoiser(agent.denoiser.cfg).to(device)
    else:
        den = agent.denoiser
    eps_tr = data.load_episodes(args.game, "train", args.max_episodes)
    eps_te = data.load_episodes(args.game, "test", args.max_episodes)
    bank = bank_te = None
    assert not (args.mem == "tau" and args.game != "Pong"), "the clock signal (--mem tau) is defined for Pong only"
    if args.mem != "none":
        kind, dim = memcond.mem_kind_dim(args.mem, 2 * agent.actor_critic.lstm_dim)
        den = memcond.MemDenoiser.from_official(den, kind, dim)
        bank, bank_te = build_membank(args, agent, eps_tr, device), build_membank(args, agent, eps_te, device)
        if kind == "vec":
            m, s = bank.stats(seed=args.seed)
            den.inner_model.mem_mean.copy_(m)
            den.inner_model.mem_std.copy_(s)
    n0 = agent.denoiser.cfg.inner_model.num_steps_conditioning   # the official context length (4)
    if args.context or args.framepack:
        assert not (args.context and args.framepack), "--context and --framepack are two different baselines"
        assert args.mem == "none" and args.init == "pretrained", "the context baselines take no memory input and start from the given weights"
        if args.context:
            den = ctxcond.long_context_from_official(den, args.context, seed=args.seed)
        else:
            den = ctxcond.FramePackDenoiser.from_official(den, init=args.fp_init)
    den.setup_training(instantiate(cfg.denoiser.sigma_distribution))
    for p in den.parameters():
        p.requires_grad_(True)
    den.train()
    oc = cfg.denoiser.optimizer
    opt = configure_opt(den, args.lr, oc.weight_decay, oc.eps)
    sched = get_lr_sched(opt, cfg.denoiser.training.lr_warmup_steps)
    opts = sampling.SamplerOpts.from_official(agent_io.sampler_cfg(cfg))
    n = ctxcond.context_len(den)   # 4 = official; K for --context K; 22 for --framepack
    seq_len = n + 1 + args.ar_steps
    sampler = data.SegmentSampler(eps_tr, device, seed=args.seed)

    # fixed held-out batches: one-step loss with ground-truth contexts (comparable across all arms)
    ev = data.SegmentSampler(eps_te, device, seed=999)
    eval_sb = [ev.sample(64, n0 + 1) for _ in range(8)]
    if n != n0:   # the same held-out target frames (and noise) as for every 4-frame arm; the window only reaches further back
        eval_sb = [ev.make(sb.ep_idx, sb.starts - (n - n0), n + 1) for sb in eval_sb]
    eval_mem = None
    if bank_te is not None:
        eval_mem = [(lambda sb: (lambda i: bank_te.get(sb.ep_idx, sb.starts + n + i - 1)))(sb) for sb in eval_sb]

    step, log_path = 0, run_dir / "log.jsonl"
    last = run_dir / "ckpt_last.pt"
    if last.is_file():
        sd = torch.load(last, map_location=device, weights_only=False)
        den.load_state_dict(sd["denoiser"]); opt.load_state_dict(sd["opt"]); sched.load_state_dict(sd["sched"])
        step = sd["step"]
        sampler.rng = np.random.default_rng(args.seed + step)
        torch.manual_seed(args.seed + step)
        print(f"resumed from step {step}")
    meta = dict(vars(args), batch_size=bs, seq_len=seq_len, targets_per_step=bs * (args.ar_steps + 1), num_params=sum(p.numel() for p in den.parameters()))
    if args.context or args.framepack:   # keys added only for the context baselines; the other arms' records stay as they were
        meta["context_len"] = n
    if args.framepack:
        meta["framepack_schedule"] = [list(x) for x in den.inner_model.schedule]
        meta["framepack_name"] = ctxcond.schedule_name(den.inner_model.schedule, n0)
    common.save_json(meta, run_dir / "args.json")
    print(json.dumps(meta))

    def save(path):
        common.atomic_torch_save(dict(denoiser=den.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, meta=meta), path)

    def evaluate():
        den.eval()
        v = train.eval_tf_loss(den, [sb.batch for sb in eval_sb], eval_mem)
        den.train()
        return v

    t0, run_loss, run_n = time.time(), 0.0, 0
    if step == 0:
        with log_path.open("a") as f:
            f.write(json.dumps(dict(step=0, val_tf_loss=evaluate())) + "\n")
    while step < args.steps:
        sb = sampler.sample(bs, seq_len)
        mem_fn = None
        if bank is not None:
            perm = torch.randperm(bs, device=device) if args.mem_shuffle else None

            def mem_fn(i, sb=sb, perm=perm):
                m = bank.get(sb.ep_idx, sb.starts + n + i - 1)   # memory available at the last context frame
                return m[perm] if perm is not None else m

        loss, logs = train.denoiser_loss(den, sb.batch, args.feedback, opts, mem_fn, ctx_noise_max=args.ctx_noise_max, mix_p=args.mix_p)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(den.parameters(), cfg.denoiser.training.max_grad_norm)
        opt.step()
        sched.step()
        step += 1
        run_loss += loss.item(); run_n += 1
        if step % 100 == 0:
            print(f"step {step:6d}/{args.steps}  loss {run_loss / run_n:.5f}  grad {float(gn):.3f}  {run_n / (time.time() - t0):.1f} it/s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            rec = dict(step=step, train_loss=run_loss / run_n, val_tf_loss=evaluate(), lr=sched.get_last_lr()[0],
                       loss_per_step=logs["loss_per_step"].tolist())
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print("eval:", rec, flush=True)
            run_loss, run_n, t0 = 0.0, 0, time.time()
        if step % args.save_every == 0:
            save(last)
    save(run_dir / "ckpt_final.pt")
    print("->", run_dir / "ckpt_final.pt")


if __name__ == "__main__":
    main()
