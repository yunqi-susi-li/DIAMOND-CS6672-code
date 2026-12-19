"""Record the official pretrained agent playing the REAL game (emulator), with RAM ground truth.

Each episode is a full game. Per episode an epsilon is drawn from --eps-mix: with that probability each
action is replaced by a uniform random one ('normal' play = 0.01, DIAMOND's own collection epsilon;
'perturbed' play = 0.5, as in the hacker project). The actor-critic LSTM state is carried through the
whole episode, exactly as in DIAMOND's collector.

    python scripts/01_collect.py --game Pong --split train --steps 100000 --eps-mix 0.01:0.5,0.5:0.5 --seed 0
    python scripts/01_collect.py --game Pong --split test  --steps 30000  --eps-mix 0.01:0.5,0.5:0.5 --seed 10000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions.categorical import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import agent_io, boxing, common, data, pong  # noqa: E402
from dx.envs import RamAtari  # noqa: E402

GAME_MODULES = {"Pong": pong, "Boxing": boxing}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--steps", type=int, required=True, help="stop after the episode that crosses this many steps")
    ap.add_argument("--eps-mix", default="0.01:1.0", help="comma list of epsilon:probability")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="pretrained", help="pretrained | random | path to an agent .pt")
    ap.add_argument("--max-episode-steps", type=int, default=20000)
    ap.add_argument("--overwrite", action="store_true")
    args = common.parsed(ap.parse_args())

    out = data.data_dir(args.game, args.split)
    if (out / "index.json").is_file() and not args.overwrite:
        print(f"[skip] {out} already collected (use --overwrite to redo)")
        return
    for f in out.glob("ep_*.npz"):
        f.unlink()

    common.seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    device = common.get_device()
    agent, _ = agent_io.build_agent(args.game, args.ckpt, device)
    ac = agent.actor_critic
    gm = GAME_MODULES.get(args.game)
    eps_values, eps_probs = zip(*[tuple(map(float, x.split(":"))) for x in args.eps_mix.split(",")])
    eps_probs = np.array(eps_probs) / sum(eps_probs)

    env = RamAtari(args.game, args.num_envs, seed=args.seed)
    n = args.num_envs
    obs, ram, native = env.reset()
    hx = torch.zeros(n, ac.lstm_dim, device=device)
    cx = torch.zeros(n, ac.lstm_dim, device=device)
    eps = rng.choice(eps_values, size=n, p=eps_probs)
    buf = [dict(obs=[], act=[], rew=[], end=[], trunc=[], ram=[], nat=[], is_random=[]) for _ in range(n)]
    index, total, ep_id, t0 = [], 0, 0, time.time()

    while total < args.steps:
        with torch.no_grad():
            logits, _, (hx, cx) = ac.predict_act_value(common.to_float(obs).to(device), (hx, cx))
            act = Categorical(logits=logits).sample().cpu().numpy()
        rnd = rng.random(n) < eps
        act = np.where(rnd, rng.integers(0, env.num_actions, size=n), act)
        for i in range(n):
            b = buf[i]
            b["obs"].append(obs[i]); b["act"].append(act[i]); b["ram"].append(ram[i]); b["is_random"].append(rnd[i])
            b["nat"].append(gm.native_stats(native[i]) if gm else np.zeros(0, np.int16))
        obs, rew, end, trunc, ram, native, final = env.step(act)
        for i in range(n):
            b = buf[i]
            b["rew"].append(rew[i]); b["end"].append(end[i]); b["trunc"].append(trunc[i])
            too_long = len(b["act"]) >= args.max_episode_steps
            if final[i] is not None or too_long:
                if final[i] is not None and total < args.steps:
                    ep = dict(
                        obs=np.stack(b["obs"]), act=np.asarray(b["act"], np.int16), rew=np.asarray(b["rew"], np.float32),
                        end=np.asarray(b["end"], np.uint8), trunc=np.asarray(b["trunc"], np.uint8),
                        ram=np.stack(b["ram"]), nat=np.stack(b["nat"]), is_random=np.asarray(b["is_random"], bool),
                        final_obs=final[i][0], eps=np.float32(eps[i]),
                    )
                    data.save_episode(out, ep_id, ep)
                    index.append(dict(id=ep_id, length=len(ep["act"]), eps=float(eps[i]), ret=float(ep["rew"].sum())))
                    total += len(ep["act"])
                    print(f"episode {ep_id:4d}  eps={eps[i]:.2f}  len={len(ep['act']):5d}  return={ep['rew'].sum():+.0f}  "
                          f"total={total}  ({total / (time.time() - t0):.0f} steps/s)", flush=True)
                    ep_id += 1
                buf[i] = dict(obs=[], act=[], rew=[], end=[], trunc=[], ram=[], nat=[], is_random=[])
                hx[i] = 0
                cx[i] = 0
                eps[i] = rng.choice(eps_values, p=eps_probs)
                if too_long and final[i] is None:  # pathological never-ending game: drop it and restart this env
                    o, info = env.envs[i].reset()
                    obs[i], ram[i], native[i] = o, env._ram(i), info["original_obs"].copy()
    env.close()
    by_eps = {}
    for e in index:
        by_eps.setdefault(e["eps"], []).append(e["ret"])
    summary = {f"{k:g}": dict(episodes=len(v), mean_return=float(np.mean(v))) for k, v in sorted(by_eps.items())}
    common.save_json(dict(game=args.game, split=args.split, ckpt=args.ckpt, seed=args.seed, total_steps=total,
                          native_stat_names=getattr(gm, "NATIVE_STAT_NAMES", []), by_eps=summary, episodes=index),
                     out / "index.json")
    print("done:", total, "steps,", len(index), "episodes ->", out)
    print("mean return by epsilon:", summary)


if __name__ == "__main__":
    main()
