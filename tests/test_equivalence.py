"""Checks that this package computes exactly what the official DIAMOND code computes where it claims to.

    python tests/test_equivalence.py            # CPU is fine, ~1 minute, no pretrained weights needed

1. sample_next                      == official DiffusionSampler.sample           (same noise -> same frame)
2. denoiser_loss(feedback='recon')  == official Denoiser.forward                  (same RNG -> same loss)
3. MemDenoiser.from_official        == official denoiser at initialisation        (zero-init memory path)
4. SegmentSampler.make              == official make_segment + collate            (padding / mask conventions)
5. burn-in over the whole episode   == state carried through the episode          (both LSTMs)
6. rollout('sampled')               == official WorldModelEnv-style loop          (buffer roll, action indexing)
7. minimal action-set sizes used in agent_io match the emulator
8. Boxing: the boxer-strength measure and the contrast edit behave as documented on real frames
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import agent_io, boxing, common, data, memcond, sampling, states, train  # noqa: E402
from dx.envs import RamAtari  # noqa: E402

from data import Episode, SegmentId, collate_segments_to_batch, make_segment  # noqa: E402  (official)
from hydra.utils import instantiate  # noqa: E402
from models.diffusion import DiffusionSampler  # noqa: E402  (official)


def random_episode(game: str, steps: int, seed: int = 0):
    env = RamAtari(game, 1, seed=seed)
    rng = np.random.default_rng(seed)
    obs, ram, _ = env.reset()
    ep = dict(obs=[], act=[], rew=[], end=[], trunc=[], ram=[])
    for _ in range(steps):
        a = rng.integers(0, env.num_actions, size=1)
        ep["obs"].append(obs[0]); ep["act"].append(a[0]); ep["ram"].append(ram[0])
        obs, rew, end, trunc, ram, _, final = env.step(a)
        ep["rew"].append(rew[0]); ep["end"].append(end[0]); ep["trunc"].append(trunc[0])
        if final[0] is not None:
            break
    n_act = env.num_actions
    env.close()
    return {k: np.asarray(v) for k, v in ep.items()}, n_act


def main() -> None:
    torch.set_num_threads(2)
    device = torch.device("cpu")
    common.seed_all(0)
    agent, cfg = agent_io.build_agent("Pong", "random", device)
    den = agent.denoiser
    # an untrained DIAMOND denoiser has zero-initialised convs (every ResBlock is the identity, the output is 0);
    # give them non-trivial weights so the comparisons below are not vacuous
    for name, p in den.named_parameters():
        if p.ndim > 1 and float(p.abs().sum()) == 0:
            torch.nn.init.normal_(p, std=0.05)
    den.setup_training(instantiate(cfg.denoiser.sigma_distribution))
    ep, n_act = random_episode("Pong", 300)
    assert n_act == agent_io.NUM_ACTIONS["Pong"], n_act
    T = len(ep["act"])

    # 1. sampler ------------------------------------------------------------------------------------
    sc = agent_io.sampler_cfg(cfg)
    obs = common.to_float(torch.from_numpy(ep["obs"][10:14]))[None].repeat(3, 1, 1, 1, 1)
    act = torch.from_numpy(ep["act"][10:14].astype(np.int64))[None].repeat(3, 1)
    torch.manual_seed(7)
    ref, _ = DiffusionSampler(den, sc).sample(obs, act)
    torch.manual_seed(7)
    mine = sampling.sample_next(den, sampling.SamplerOpts.from_official(sc), obs, act)
    assert torch.equal(ref, mine), (ref - mine).abs().max()
    print("1 ok  sample_next == official DiffusionSampler.sample")

    # 2. loss ---------------------------------------------------------------------------------------
    smp = data.SegmentSampler([ep], device, seed=0)
    n = den.cfg.inner_model.num_steps_conditioning
    sb = smp.sample(8, n + 1 + cfg.denoiser.training.num_autoregressive_steps)
    torch.manual_seed(3)
    ref_loss, _ = den(sb.batch)
    torch.manual_seed(3)
    my_loss, _ = train.denoiser_loss(den, sb.batch, feedback="recon")
    assert torch.allclose(ref_loss, my_loss, rtol=0, atol=0), (ref_loss.item(), my_loss.item())
    torch.manual_seed(3)
    tf_loss, _ = train.denoiser_loss(den, sb.batch, feedback="none")
    torch.manual_seed(3)
    sf_loss, logs = train.denoiser_loss(den, sb.batch, feedback="sampled")
    assert torch.isfinite(tf_loss) and torch.isfinite(sf_loss) and logs["loss_per_step"].numel() == 2
    print(f"2 ok  denoiser_loss('recon') == official Denoiser.forward  (loss {ref_loss.item():.6f}; none {tf_loss.item():.6f}, sampled {sf_loss.item():.6f})")

    # 3. memory-conditioned denoiser at init --------------------------------------------------------
    for src in ("tau", "ac", "acre"):
        kind, dim = memcond.mem_kind_dim(src)
        md = memcond.MemDenoiser.from_official(den, kind, dim)
        mem = torch.randint(0, 32, (3,)) if kind == "tau" else torch.randn(3, dim)
        x = torch.randn(3, 3, 64, 64)
        sig = torch.tensor([0.1, 1.0, 5.0])
        a = den.denoise(x, sig, obs.reshape(3, -1, 64, 64), act)
        assert torch.equal(a, md.denoise(x, sig, obs.reshape(3, -1, 64, 64), act))
        assert torch.equal(a, md.denoise(x, sig, obs.reshape(3, -1, 64, 64), act, mem=mem))
        # and the new path receives gradient
        md.setup_training(instantiate(cfg.denoiser.sigma_distribution))
        for p in md.parameters():
            p.requires_grad_(True)
        loss, _ = train.denoiser_loss(md, sb.batch, feedback="recon", mem_fn=lambda i: (torch.randint(0, 32, (8,)) if kind == "tau" else torch.randn(8, dim)))
        loss.backward()
        g = md.inner_model.mem_emb.weight.grad if kind == "tau" else md.inner_model.mem_proj.weight.grad
        assert g is not None and g.abs().sum() > 0
    print("3 ok  MemDenoiser == official denoiser at init; memory path gets gradient")

    # 4. segments -----------------------------------------------------------------------------------
    off_ep = Episode(common.to_float(torch.from_numpy(ep["obs"])), torch.from_numpy(ep["act"].astype(np.int64)),
                     torch.from_numpy(ep["rew"]), torch.from_numpy(ep["end"]), torch.from_numpy(ep["trunc"]), {})
    starts = np.array([-3, 0, 5, T - 6])
    mine_b = smp.make(np.zeros(4, int), starts, 6).batch
    ref_b = collate_segments_to_batch([make_segment(off_ep, SegmentId(0, int(s), int(s) + 6), should_pad=True) for s in starts])
    assert torch.equal(mine_b.obs, ref_b.obs) and torch.equal(mine_b.act, ref_b.act)
    assert torch.equal(mine_b.mask_padding, ref_b.mask_padding)
    print("4 ok  SegmentSampler.make == official make_segment (incl. left padding)")

    # 5. states -------------------------------------------------------------------------------------
    ex = states.StateExtractor(agent, device, batch_size=128)
    feats = ex.episode_feats(ep)
    full = ex.full_states(feats)
    ts = np.array([0, 1, 5, 40, T - 1])
    burn = ex.burnin_states([feats], np.zeros(len(ts), int), ts, K=T)
    for k in ("ac", "re"):
        d = np.abs(full[k][ts].astype(np.float32) - burn[k].astype(np.float32)).max()
        assert d < 2e-2, (k, d)  # float16 storage of features and states
    # official API cross-check for the RE state: predict_rew_end over the first 6 transitions
    o = common.to_float(torch.from_numpy(ep["obs"][:7]))[None]
    a = torch.from_numpy(ep["act"][:6].astype(np.int64))[None]
    with torch.no_grad():
        _, _, (h, c) = agent.rew_end_model.predict_rew_end(o[:, :-1], a, o[:, 1:])
        hx = torch.zeros(1, 512); cx = torch.zeros(1, 512)
        for i in range(7):
            _, _, (hx, cx) = agent.actor_critic.predict_act_value(o[0, i : i + 1], (hx, cx))
    assert np.abs(torch.cat((h[0], c[0]), 1)[0].numpy() - full["re"][6].astype(np.float32)).max() < 2e-2
    assert np.abs(torch.cat((hx, cx), 1)[0].numpy() - full["ac"][6].astype(np.float32)).max() < 2e-2
    b4 = ex.burnin_states([feats], np.zeros(1, int), np.array([40]), K=4)
    with torch.no_grad():  # DIAMOND's imagination init: 3 transitions inside the 4 context frames
        o4 = common.to_float(torch.from_numpy(ep["obs"][37:41]))[None]
        a4 = torch.from_numpy(ep["act"][37:41].astype(np.int64))[None]
        _, _, (h, c) = agent.rew_end_model.predict_rew_end(o4[:, :-1], a4[:, :-1], o4[:, 1:])
    assert np.abs(torch.cat((h[0], c[0]), 1)[0].numpy() - b4["re"][0].astype(np.float32)).max() < 2e-2
    print("5 ok  LSTM states: full carry, burn-in, and official predict_* APIs agree")

    # 6. rollout ------------------------------------------------------------------------------------
    H = 3
    ctx = common.to_float(torch.from_numpy(ep["obs"][20:24]))[None]
    acts = torch.from_numpy(ep["act"][20 : 24 + H - 1].astype(np.int64))[None]
    opts = sampling.SamplerOpts.from_official(sc)
    mine = sampling.rollout(den, opts, ctx, acts, H, mode="sampled", seed=5)
    g = torch.Generator().manual_seed(5)
    obs_buffer, act_buffer = ctx.clone(), acts[:, :4].clone()
    ref = []
    for j in range(H):  # the loop of official WorldModelEnv.step, with replayed actions
        act_buffer[:, -1] = acts[:, 3 + j]
        nxt = sampling.sample_next(den, opts, obs_buffer, act_buffer, generator=g)
        ref.append(nxt)
        obs_buffer = obs_buffer.roll(-1, dims=1)
        act_buffer = act_buffer.roll(-1, dims=1)
        obs_buffer[:, -1] = nxt
    assert torch.equal(mine, torch.stack(ref, 1))
    fut = common.to_float(torch.from_numpy(ep["obs"][24 : 24 + H]))[None]
    for mode in ("gt", "recon"):
        out = sampling.rollout(den, opts, ctx, acts, H, mode=mode, gt_future=fut, seed=5)
        assert out.shape == (1, H, 3, 64, 64)
    print("6 ok  rollout('sampled') == WorldModelEnv-style loop; 'gt' and 'recon' run")

    env = RamAtari("Boxing", 1)
    assert env.num_actions == agent_io.NUM_ACTIONS["Boxing"]
    env.close()
    print("7 ok  action-set sizes")

    # 8. Boxing measure + edit, on real frames -------------------------------------------------------
    bx, _ = random_episode("Boxing", 400, seed=3)
    fr = bx["obs"][20:]
    s0, c0, ok0 = boxing.boxer_stats(fr)
    assert ok0.all() and (s0 > 12).all() and not np.isnan(c0).any(), "real frames: both boxers must register"
    assert (boxing.scale_contrast(fr, "white", 1.0) == fr).all() and (boxing.scale_contrast(fr, "black", 1.0) == fr).all()
    for i, who in enumerate(boxing.NAMES):
        for a in (0.7, 0.4, 0.0):
            ed = boxing.scale_contrast(fr, who, a)
            s1 = boxing.boxer_strength(ed)
            r, other = np.median(s1[:, i] / s0[:, i]), s1[:, 1 - i] / s0[:, 1 - i]
            assert a - 0.08 <= r <= a + 0.02, (who, a, r)                 # strength follows the requested contrast
            assert np.abs(other - 1).max() < 0.03, (who, a, other.min(), other.max())  # the other boxer is left alone
            outside = ed.astype(int) - fr.astype(int)
            outside[:, boxing.ROWS, boxing.COLS] = 0
            assert not outside.any()                                      # nothing changes outside the ring
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, size=(4, 64, 64, 3), dtype=np.uint8)
    assert (boxing.boxer_strength(noise) == 0).all() and not boxing.boxer_stats(noise)[2].any()   # noise is not a boxer
    speck = np.clip(fr[:50].astype(np.float32) + rng.normal(0, 10, fr[:50].shape), 0, 255).astype(np.uint8)
    assert np.abs(np.median(boxing.boxer_strength(speck) / s0[:50], 0) - 1).max() < 0.03          # robust to mild speckle
    gone = boxing.scale_contrast(fr[:60], "black", 0.0)
    v = boxing.persistence_summary(boxing.boxer_strength(gone)[None], boxing.DEFAULT_THR)
    assert v["black"][0] == 0 and v["white"][0] == -1 and v["any"][0] == 0
    v = boxing.persistence_summary(s0[None], boxing.DEFAULT_THR)
    assert v["any"][0] == -1                                              # a real game has no vanish event
    print("8 ok  Boxing: strength follows contrast, edit is local, noise is rejected, real frames never 'vanish'")
    print("ALL EQUIVALENCE CHECKS PASSED")


if __name__ == "__main__":
    main()
