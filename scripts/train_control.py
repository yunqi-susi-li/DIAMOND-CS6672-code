"""Paired input controls for Pong and Boxing. Reuses the historical denoising loss and optimizer."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dx import agent_io, alignment, common, ctxcond, data, train
from utils import configure_opt, get_lr_sched

PONG = ("ctx32_a4", "ctx32_mask4")
BOXING = ("clean", "aligned", "mismatch")


def sample_segment(sampler, batch_size, arm):
    if arm == "ctx32_mask4":
        return sampler.sample(batch_size, 34)
    short = sampler.sample(batch_size, 6)
    if arm == "ctx32_a4":
        # Draw exactly the same target indices as ft_none, then prepend 28 images.
        return sampler.make(short.ep_idx, short.starts - 28, 34)
    return short


def train_control(args):
    arm, seed = args.arm, args.seed
    game = "Pong" if arm in PONG else "Boxing"
    if game == "Boxing" and not (0 < args.edit_prob <= 1 and 1 <= args.pixels <= 8):
        raise ValueError("Invalid edit settings")
    if not (args.steps > 0 and args.batch > 0 and args.interval > 0 and seed >= 0):
        raise ValueError("Invalid training settings")
    tag = arm + ("_s" + str(seed) if seed else "")
    run = common.RUNS / "train" / game / tag
    run.mkdir(exist_ok=True, parents=True)
    config = dict(
        game=game,
        tag=tag,
        arm=arm,
        seed=seed,
        ckpt=args.ckpt,
        steps=args.steps,
        batch_size=args.batch,
        lr=1e-4,
        targets_per_step=2 * args.batch,
        ar_steps=1,
        init="pretrained" if args.ckpt == "pretrained" else args.ckpt,
        mem="none",
        feedback="recon" if game == "Pong" else "none",
        context=32 if game == "Pong" else None,
        context_len=32 if game == "Pong" else 4,
        action_len=4,
        framepack=False,
        seq_len=34 if game == "Pong" else 6,
        pixels=args.pixels if game == "Boxing" else 0,
        edit_prob=args.edit_prob if game == "Boxing" else 0,
        max_episodes=args.max_episodes,
        interval=args.interval,
        protocol="controls-v1",
    )
    final, last, log = run / "ckpt_final.pt", run / "ckpt_last.pt", run / "log.jsonl"
    if (run / "args.json").is_file():
        old = common.load_json(run / "args.json")
        if any(old.get(k) != v for k, v in config.items()):
            raise RuntimeError(f"Existing run has different settings. Use a fresh output root: {run}")
        if final.is_file():
            print("Already trained", tag)
            return
    elif any(p.exists() for p in (last, log, final)):
        raise RuntimeError(f"Orphaned run files in {run}")
    device = common.get_device()
    common.seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    agent, cfg = agent_io.build_agent(game, args.ckpt, device)
    episodes = data.load_episodes(game, "train", args.max_episodes)
    test = data.load_episodes(game, "test", args.max_episodes)
    den = ctxcond.action_control(agent.denoiser, arm, seed) if game == "Pong" else agent.denoiser
    den.setup_training(instantiate(cfg.denoiser.sigma_distribution))
    den.requires_grad_(True).train()
    oc = cfg.denoiser.optimizer
    opt = configure_opt(den, config["lr"], oc.weight_decay, oc.eps)
    sched = get_lr_sched(opt, cfg.denoiser.training.lr_warmup_steps)
    sampler = data.SegmentSampler(episodes, device, seed)
    # Monitor only. No model selection on the test recordings.
    ev = data.SegmentSampler(test, device, seed=999)
    batches = []
    for _ in range(8 if not args.max_episodes else 1):
        b = ev.sample(64 if not args.max_episodes else 2, 5)
        if game == "Pong":
            b = ev.make(b.ep_idx, b.starts - 28, 33)
        batches.append(b.batch)

    tables = None
    if game == "Boxing":
        tables = alignment.valid_windows(episodes, 6, args.pixels)
        valid = sum(int(a.any(1).sum()) for a in tables)
        if not valid:
            raise ValueError("No safe six-frame translations in training data")
        config.update(eligible_windows=valid, windows=sum(map(len, tables)))
    config["num_params"] = sum(p.numel() for p in den.parameters())
    common.save_json(config, run / "args.json")
    print(json.dumps(config))
    step = 0
    counts = np.zeros(6, dtype=np.int64)  # all, eligible, right, left, down, up
    digest = bytes(32)
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state["meta"] != config:
            raise ValueError("Resume checkpoint does not match this run")
        step = state["step"]
        den.load_state_dict(state["denoiser"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        sampler.rng.bit_generator.state = state["segments"]
        torch.set_rng_state(state["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        counts, digest = state["counts"], state["digest"]
        print("Resuming", tag, "from", step)
        del state

    def checkpoint(path):
        common.atomic_torch_save(
            dict(
                step=step,
                meta=config,
                denoiser=den.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                segments=sampler.rng.bit_generator.state,
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                counts=counts,
                digest=digest,
            ),
            path,
        )

    def evaluate(loss=None):
        den.eval()
        value = train.eval_tf_loss(den, batches)
        den.train()
        if not np.isfinite(value) or (loss is not None and not np.isfinite(loss)):
            raise FloatingPointError(f"Non-finite loss at {step}")
        rec = dict(
            step=step,
            val_tf_loss=value,
            train_loss=loss,
            plan_sha256=digest.hex(),
            segments=int(counts[0]),
            eligible=int(counts[1]),
            planned=int(counts[2:].sum()),
            edited=int(counts[2:].sum()) if arm in ("aligned", "mismatch") else 0,
            directions=counts[2:].tolist(),
        )
        print(json.dumps(rec), flush=True)
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    # A requeued job may have logged before saving its most recent atomic checkpoint.
    lines = log.read_text().splitlines() if log.exists() else []
    retained = []
    for line in lines:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if step and r["step"] <= step:
            retained.append(line + "\n")
    if lines:
        tmp = log.with_suffix(".tmp")
        tmp.write_text("".join(retained))
        tmp.replace(log)
    if step == 0:
        evaluate()

    total = torch.zeros((), device=device)
    iterations = 0
    while step < args.steps:
        sb = sample_segment(sampler, args.batch, arm)
        inputs = {}
        counts[0] += args.batch
        trace = sb.ep_idx.tobytes() + sb.starts.tobytes()
        if tables is not None:
            delta, keep = alignment.plan(
                tables, sb.ep_idx, sb.starts, args.pixels, seed, step, args.edit_prob
            )
            counts[1] += keep.sum()
            counts[2:] += (delta[:, None] == alignment.directions(args.pixels)[None]).all(-1).sum(0)
            trace += delta.tobytes()
            x, y = alignment.training_pair(sb.batch.obs, delta, arm)
            inputs = dict(context_obs=x, target_obs=y)
        digest = hashlib.sha256(digest + trace).digest()
        loss, _ = train.denoiser_loss(den, sb.batch, config["feedback"], **inputs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(den.parameters(), cfg.denoiser.training.max_grad_norm)
        opt.step()
        sched.step()
        total += loss.detach()
        step += 1
        iterations += 1
        if step % 100 == 0:
            print(f"{tag} {step}/{args.steps} loss={total.item() / iterations:.6g}", flush=True)
        if step % args.interval == 0 or step == args.steps:
            evaluate(total.item() / iterations)
            total.zero_()
            iterations = 0
            checkpoint(last)
    if arm in ("mismatch", "aligned") and not counts[2:].sum():
        raise ValueError("No edits applied. Increase the number of training examples.")
    checkpoint(final)
    print(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=PONG + BOXING, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--interval", type=int, default=1000)
    parser.add_argument("--pixels", type=int, default=2)
    parser.add_argument("--edit-prob", type=float, default=1.0)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--ckpt", default="pretrained")
    train_control(common.parsed(parser.parse_args()))
