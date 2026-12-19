"""Checks for the two context baselines of 2026-12-10 (dx/ctxcond.py). CPU, about a minute, no pretrained
weights, no emulator (a synthetic episode of random frames is enough: only the plumbing is checked).

    python tests/test_context.py

1. --context K (8 / 16 / 32): every unchanged tensor is the official one; with the action embeddings silenced the
   model gives the official output (the older frames have no effect at step 0); the new channels and the new
   action embedding receive gradient; the official optimiser set-up accepts the model.
2. --framepack: with zero-initialised packed projections the model gives the official output on the last 4
   frames and actions; FramePack's initialisation is the pretrained projection applied to the averaged frames;
   the packed frames change the output and receive gradient; the official optimiser set-up accepts the model.
3. Loss, sampling and rollout run with the longer contexts; windows that start before the recording are padded
   exactly like training segments; the held-out batches keep the target frames of the 4-frame arms.
4. A saved checkpoint of either baseline is rebuilt by ctxcond.load_trained_denoiser with identical outputs;
   checkpoints of the earlier arms still go through memcond.load_trained_denoiser.
"""
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import agent_io, common, ctxcond, data, memcond, sampling, train  # noqa: E402

from hydra.utils import instantiate  # noqa: E402
from utils import configure_opt  # noqa: E402  (official)


def synthetic_episode(steps: int, n_act: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return dict(obs=rng.integers(0, 256, size=(steps, 64, 64, 3), dtype=np.uint8), act=rng.integers(0, n_act, size=steps).astype(np.int16),
                rew=np.zeros(steps, np.float32), end=np.zeros(steps, np.uint8), trunc=np.zeros(steps, np.uint8))


def trainable(m, cfg):
    m.setup_training(instantiate(cfg.denoiser.sigma_distribution))
    for p in m.parameters():
        p.requires_grad_(True)
    return m


def main() -> None:
    torch.set_num_threads(2)
    device = torch.device("cpu")
    common.seed_all(0)
    agent, cfg = agent_io.build_agent("Pong", "random", device)
    den = agent.denoiser
    for _, p in den.named_parameters():   # untrained DIAMOND convs are zero-initialised: make the comparisons non-trivial
        if p.ndim > 1 and float(p.abs().sum()) == 0:
            torch.nn.init.normal_(p, std=0.05)
    n0 = den.cfg.inner_model.num_steps_conditioning
    assert n0 == 4 and ctxcond.context_len(den) == 4
    ep = synthetic_episode(120, agent_io.NUM_ACTIONS["Pong"])
    smp = data.SegmentSampler([ep], device, seed=0)
    B = 3
    x = torch.randn(B, 3, 64, 64)
    sig = torch.tensor([0.1, 1.0, 5.0])
    oc = cfg.denoiser.optimizer

    def window(L):   # real frames / actions 60-L+1 .. 60 for B different end points
        t = np.array([60, 80, 100])
        return data.gather_windows([ep], np.zeros(B, int), t, L, device), data.gather_windows([ep], np.zeros(B, int), t, L, device, key="act")

    obs4, act4 = window(4)
    ref = den.denoise(x, sig, obs4.reshape(B, -1, 64, 64), act4)

    # 1. the original with K conditioning frames -------------------------------------------------------
    silent = copy.deepcopy(den)
    with torch.no_grad():
        silent.inner_model.act_emb[0].weight.zero_()
    ref_silent = silent.denoise(x, sig, obs4.reshape(B, -1, 64, 64), act4)
    for K in (8, 16, 32):
        m = ctxcond.long_context_from_official(den, K, seed=0)
        assert ctxcond.context_len(m) == K and den.cfg.inner_model.num_steps_conditioning == 4   # the official config is not touched
        src, own = den.state_dict(), m.state_dict()
        same = [k for k in src if src[k].shape == own[k].shape]
        assert len(same) == len(src) - 2 and all(torch.equal(src[k], own[k]) for k in same)
        w = own["inner_model.conv_in.weight"]
        assert w.shape[1] == (K + 1) * 3 and torch.equal(w[:, -15:], src["inner_model.conv_in.weight"]) and float(w[:, :-15].abs().sum()) == 0
        e = own["inner_model.act_emb.0.weight"]
        assert e.shape == (6, 256 // K) and 0.7 < float(e.std()) < 1.3
        assert torch.equal(e, ctxcond.long_context_from_official(den, K, seed=0).state_dict()["inner_model.act_emb.0.weight"])   # reproducible
        obsK, actK = window(K)
        assert torch.equal(obsK[:, -4:], obs4) and torch.equal(actK[:, -4:], act4)
        ms = copy.deepcopy(m)
        with torch.no_grad():
            ms.inner_model.act_emb[0].weight.zero_()
        out = ms.denoise(x, sig, obsK.reshape(B, -1, 64, 64), actK)
        # The upstream denoiser maps uint8 to [-1,1]. One intensity level is 2/255.
        # Convolution kernels of different widths can round differently at a bin edge.
        delta = (out - ref_silent).abs()
        fraction = (delta != 0).float().mean().item()
        print(f"  context={K} max difference={delta.max().item():.8f}, fraction changed={fraction:.6f}")
        assert delta.max() <= 2 / 255 + 1e-6 and fraction < 1e-3
        with torch.no_grad():
            old = obsK.clone()
            old[:, :-4] = -old[:, :-4]
            assert torch.equal(ms.denoise(x, sig, old.reshape(B, -1, 64, 64), actK), out)
        trainable(m, cfg)
        loss, logs = train.denoiser_loss(m, smp.sample(4, K + 2).batch, feedback="recon")
        loss.backward()
        g = m.inner_model.conv_in.weight.grad
        assert float(g[:, :-15].abs().sum()) > 0 and float(m.inner_model.act_emb[0].weight.grad.abs().sum()) > 0 and logs["loss_per_step"].numel() == 2
        configure_opt(m, 1e-4, oc.weight_decay, oc.eps)
        m.eval()
        fr = sampling.rollout(m, sampling.SamplerOpts(), obsK[:2], data.gather_windows([ep], np.zeros(2, int), np.array([62, 82]), K + 2, device, key="act"), 3, seed=1)
        assert fr.shape == (2, 3, 3, 64, 64)
    print("1 ok  --context 8 / 16 / 32: official weights kept, older frames silent at step 0, new parts get gradient, loss and rollout run")

    # 2. FramePack -------------------------------------------------------------------------------------
    L = 22
    obsL, actL = window(L)
    fz = ctxcond.FramePackDenoiser.from_official(den, init="zero")
    assert ctxcond.context_len(fz) == L and ctxcond.schedule_name(fz.inner_model.schedule, n0) == "f16k4f2k2f4k1"
    assert torch.equal(fz.denoise(x, sig, obsL.reshape(B, -1, 64, 64), actL), ref)   # zero-init: exactly the official model on the last 4 frames
    fp = ctxcond.FramePackDenoiser.from_official(den, init="interp")
    src, own = den.state_dict(), fp.state_dict()
    assert all(torch.equal(src[k], own[k]) for k in src) and sorted(set(own) - set(src)) == ["inner_model.proj_2x.weight", "inner_model.proj_4x.weight"]
    base = den.inner_model.conv_in.weight[:, :3]
    frames = torch.randn(2, 16, 3, 64, 64)
    for f, k in fp.inner_model.schedule:   # FramePack's rule: packed projection == pretrained projection of the (k frames, k x k pixels) average
        fr = frames[:, :f]
        got = getattr(fp.inner_model, f"proj_{k}x")(fr.reshape(2, f * 3, 64, 64))
        want = sum(F.conv2d(F.avg_pool2d(fr[:, s * k : (s + 1) * k].mean(1), k), base, padding=1) for s in range(f // k))
        assert got.shape == (2, 64, 64 // k, 64 // k) and torch.allclose(got, want, atol=2e-5), (k, (got - want).abs().max())
    out = fp.denoise(x, sig, obsL.reshape(B, -1, 64, 64), actL)
    assert not torch.equal(out, ref)                                   # the packed frames are used
    older = obsL.clone()
    older[:, :18] = torch.randn_like(older[:, :18])
    assert not torch.equal(fp.denoise(x, sig, older.reshape(B, -1, 64, 64), actL), out)
    acts2 = actL.clone()
    acts2[:, :18] = (acts2[:, :18] + 1) % 6
    assert torch.equal(fp.denoise(x, sig, obsL.reshape(B, -1, 64, 64), acts2), out)   # only the last 4 actions are read, as in the original
    trainable(fp, cfg)
    loss, logs = train.denoiser_loss(fp, smp.sample(4, L + 2).batch, feedback="recon")
    loss.backward()
    assert all(float(getattr(fp.inner_model, f"proj_{k}x").weight.grad.abs().sum()) > 0 for _, k in fp.inner_model.schedule)
    configure_opt(fp, 1e-4, oc.weight_decay, oc.eps)
    fp.eval()
    fr = sampling.rollout(fp, sampling.SamplerOpts(), obsL[:2], data.gather_windows([ep], np.zeros(2, int), np.array([62, 82]), L + 2, device, key="act"), 3, seed=1)
    assert fr.shape == (2, 3, 3, 64, 64)
    n_new = sum(p.numel() for p in fp.parameters()) - sum(p.numel() for p in den.parameters())
    assert n_new == 64 * 48 * 144 + 64 * 6 * 36
    print(f"2 ok  --framepack: zero-init == official model, FramePack init == pretrained projection of averaged frames, {n_new:,} new weights get gradient")

    # 3. padding and held-out batches ------------------------------------------------------------------
    ends = np.array([2, 5, 21, 40])
    for Lw in (4, 8, 22, 32):
        if Lw == 4:
            ends_ok = ends[ends >= 3]
            a = data.gather_windows([ep], np.zeros(len(ends_ok), int), ends_ok, 4, device, pad=True)
            assert torch.equal(a, data.gather_windows([ep], np.zeros(len(ends_ok), int), ends_ok, 4, device))   # no padding: unchanged
        got_o = data.gather_windows([ep], np.zeros(4, int), ends, Lw, device, pad=True)
        got_a = data.gather_windows([ep], np.zeros(4, int), ends, Lw, device, key="act", pad=True)
        want = smp.make(np.zeros(4, int), ends - Lw + 1, Lw).batch     # training segments (official padding, checked in test_equivalence 4)
        assert torch.equal(got_o, want.obs) and torch.equal(got_a, want.act)
    ev = data.SegmentSampler([ep], device, seed=999)
    sb4 = ev.sample(16, n0 + 1)
    for n in (8, 16, 22, 32):
        sb = ev.make(sb4.ep_idx, sb4.starts - (n - n0), n + 1)
        assert torch.equal(sb.batch.obs[:, -5:], sb4.batch.obs) and torch.equal(sb.batch.act[:, -5:], sb4.batch.act)
        assert torch.equal(sb.batch.mask_padding[:, -1], sb4.batch.mask_padding[:, -1]) and bool(sb.batch.mask_padding[:, -1].all())
    print("3 ok  windows before the recording are padded like training segments; held-out targets are those of the 4-frame arms")

    # 4. checkpoints -----------------------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        m8 = ctxcond.long_context_from_official(den, 8, seed=0)
        obs8, act8 = window(8)
        cases = [("ctx8", m8, dict(mem="none", context=8, framepack=False), obs8, act8),
                 ("framepack", fp, dict(mem="none", context=None, framepack=True, framepack_schedule=[[16, 4], [2, 2]]), obsL, actL),
                 ("official", den, dict(mem="none"), obs4, act4)]
        for name, m, meta, o, a in cases:
            want = m.denoise(x, sig, o.reshape(B, -1, 64, 64), a)
            path = Path(tmp) / f"{name}.pt"
            torch.save(dict(denoiser=m.state_dict(), meta=meta), path)
            ag, _ = agent_io.build_agent("Pong", "random", device)
            got_m, got_meta = ctxcond.load_trained_denoiser(ag, path)
            assert got_meta == meta and ctxcond.context_len(got_m) == o.size(1)
            assert torch.equal(got_m.denoise(x, sig, o.reshape(B, -1, 64, 64), a), want), name
        md = memcond.MemDenoiser.from_official(den, *memcond.mem_kind_dim("re", 2 * agent.actor_critic.lstm_dim))
        path = Path(tmp) / "mem.pt"
        torch.save(dict(denoiser=md.state_dict(), meta=dict(mem="re")), path)
        ag, _ = agent_io.build_agent("Pong", "random", device)
        got_m, _ = ctxcond.load_trained_denoiser(ag, path)
        assert isinstance(got_m, memcond.MemDenoiser) and ctxcond.context_len(got_m) == 4
    print("4 ok  checkpoints of both baselines, of the official model and of a memory arm load with the right class")
    print("ALL CONTEXT CHECKS PASSED")


if __name__ == "__main__":
    main()
