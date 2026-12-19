"""Paired one-step response to translating the black fighter in held-out real histories."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dx import agent_io, alignment, boxing, common, data, sampling


def metrics(clean, edited, reference, delta, visible):
    """Centroids use (row, col). Missing outputs count as failures in follows_all."""
    joint = visible.all(-1)
    r = ((edited - clean) * delta).sum(-1) / (delta**2).sum(-1)
    d0 = np.linalg.norm(edited - reference, axis=-1)
    d1 = np.linalg.norm(edited - reference - delta, axis=-1)
    return dict(
        joint_visible=float(joint.mean()),
        n_visible=int(joint.sum()),
        response_median=float(np.median(r[joint])) if joint.any() else None,
        follows_all=float((visible[:, 1] & (d1 < d0)).mean()),
        edited_visible=float(visible[:, 1].mean()),
        clean_visible=float(visible[:, 0].mean()),
    )


@torch.no_grad()
def evaluate(a):
    if min(a.starts, a.draws, a.batch) <= 0:
        raise ValueError("Need positive starts, draws and batch")
    common.seed_all(a.seed)
    device = common.get_device()
    agent, cfg = agent_io.build_agent("Boxing", a.ckpt, device)
    meta = agent_io.load_denoiser_weights(agent, a.denoiser_ckpt)
    if meta["pixels"] != a.pixels or meta["game"] != "Boxing":
        raise ValueError("Check game and intervention size")
    opts = sampling.SamplerOpts.from_official(agent_io.sampler_cfg(cfg))
    thr = common.load_json(common.RUNS / "detectors/Boxing.json")["thresholds"]["black"]
    episodes = data.load_episodes("Boxing", "test", a.max_episodes)
    tables = alignment.valid_windows(episodes, 5, a.pixels)
    choices = np.array([(i, t) for i, ok in enumerate(tables) for t in np.flatnonzero(ok.any(1))])
    if len(choices) < a.starts:
        raise ValueError(f"Only {len(choices)} eligible clips in test split")
    ep, start = choices[np.random.default_rng(a.seed).choice(len(choices), a.starts, replace=False)].T
    delta, keep = alignment.plan(tables, ep, start, a.pixels, a.seed, 1234567, 1.0)
    assert keep.all()
    # Each adjacent group of draws uses the same context and the same translation.
    e, s, d = [np.repeat(v, a.draws, axis=0) for v in (ep, start, delta)]
    strengths, centers, refs = [], [], []
    for i in range(0, len(e), a.batch):
        sl = slice(i, i + a.batch)
        frames = data.gather_windows(episodes, e[sl], s[sl] + 4, 5, device)
        acts = data.gather_windows(episodes, e[sl], s[sl] + 3, 4, device, key="act")
        moved = alignment.translate(frames, d[sl])
        ref = boxing.boxer_centroids(common.to_uint8(frames[:, 4]))
        ref2 = boxing.boxer_centroids(common.to_uint8(moved[:, 4]))
        np.testing.assert_allclose(ref2[:, 1] - ref[:, 1], d[sl], atol=1e-4)
        np.testing.assert_allclose(ref2[:, 0], ref[:, 0], atol=1e-4)
        refs.append(ref[:, 1])

        def prediction(x, acts=acts, i=i):
            # Re-create the generator, including any stochastic steps after initial noise.
            g = torch.Generator(device=device).manual_seed(a.seed * 1000003 + i)
            return common.to_uint8(sampling.sample_next(agent.denoiser, opts, x[:, :4], acts, generator=g))

        pred = np.stack([prediction(frames), prediction(moved)], axis=1)
        strength, cent, _ = boxing.boxer_stats(pred)
        strengths.append(strength[:, :, 1])
        centers.append(cent[:, :, 1])
        if i == 0:
            examples = dict(
                real=common.to_uint8(frames[:6]), translated=common.to_uint8(moved[:6]), predicted=pred[:6]
            )
    centers = np.concatenate(centers)
    strengths = np.concatenate(strengths)
    refs = np.concatenate(refs)
    response = metrics(centers[:, 0], centers[:, 1], refs, d, strengths >= thr)
    out = common.RUNS / "d2/response" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "arrays.npz",
        start_ep=ep,
        start_t=start,
        delta=delta,
        reference=refs,
        centroids=centers,
        strength=strengths,
        **examples,
    )
    common.save_json(
        dict(meta=dict(**vars(a), threshold=thr, eligible=len(choices), train_meta=meta), metrics=response),
        out / "results.json",
    )
    print(a.tag, response)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--denoiser-ckpt", required=True)
    p.add_argument("--ckpt", default="pretrained")
    p.add_argument("--starts", type=int, default=512)
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--pixels", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--max-episodes", type=int)
    evaluate(common.parsed(p.parse_args()))
