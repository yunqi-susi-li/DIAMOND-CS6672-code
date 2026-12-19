"""Direction 1, diagnostics A + B (no world-model training): where does "frames since the point" live?

Setting: Pong serve pause. After a point the ball is gone for 15-16 frames and then served. To draw the
serve on time the world model must know how long the pause has lasted. For every pause frame f of the real
recordings we ask how well the elapsed time (f - first frame after the point) can be decoded from:

  pix4_cnn      the U-Net's own input: last 4 frames + 4 actions (small CNN, trained end to end)
  opp4 / own4   the opponent's / the agent's paddle position in the last 4 frames (pixel detector)
  ac_enc4       actor-critic CNN features of the last 4 frames, no recurrence (same encoder as ac_full)
  re_enc3       reward/end CNN features of the 3 transitions inside the 4-frame window, no recurrence
  ac_full       actor-critic LSTM state [h|c], carried through the whole episode
  re_full       reward/end   LSTM state [h|c], carried through the whole episode
  *_rand_full   the same two networks with UNTRAINED weights (reservoir control: what any recurrent net
                keeps by integration alone, without having been trained)
  (A) probing:  all of the above
  (B) history:  ac/re states after a zero-init burn-in on only the last K frames, K in --ks
                (K = 4 is DIAMOND's imagination initialisation). A window of K frames still contains the
                moment the ball left iff K >= elapsed + 2.

Probes are fitted on the train split and scored on the test split (disjoint Pong episodes). Also fits and saves
the clock decoders (LSTM state -> frames since last point, on ALL frames) used later by d1_20.

    python scripts/d1_10_probe_elapsed.py --ckpt pretrained
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import agent_io, common, data, memcond, pong, probes, states  # noqa: E402

N_CLASSES = 18  # elapsed 0..17


def build_split(eps, ex, ex_rand, tag):
    """Encoder features, full states and pause-frame sample table for one split."""
    feats, feats_r, full, full_r, labels = [], [], [], [], []
    rows = []
    t0 = time.time()
    for i, ep in enumerate(eps):
        present = ep["nat"][:, 0] > 0  # emulator ground truth for "ball visible"
        lab = pong.frame_labels(ep["rew"], present, clip=memcond.NUM_BINS - 1)
        f = ex.episode_feats(ep); fr = ex_rand.episode_feats(ep)
        feats.append(f); feats_r.append(fr); full.append(ex.full_states(f)); full_r.append(ex_rand.full_states(fr)); labels.append(lab)
        oy, oc = pong.opp_paddle(ep["obs"]); py, pc = pong.own_paddle(ep["obs"])
        ep["_opp"] = np.stack([np.where(oc > 0, oy / 64.0, -1.0), (oc > 0).astype(np.float32)], 1).astype(np.float32)
        ep["_own"] = np.stack([np.where(pc > 0, py / 64.0, -1.0), (pc > 0).astype(np.float32)], 1).astype(np.float32)
        for fidx in np.nonzero(lab["in_pause"] & (lab["elapsed"] < N_CLASSES))[0]:
            if fidx >= 3:
                rows.append((i, fidx, lab["elapsed"][fidx], lab["tts"][fidx], float(ep["eps"])))
        print(f"[{tag}] episode {i + 1}/{len(eps)} done ({time.time() - t0:.0f}s)", flush=True)
    rows = np.array(rows, dtype=np.float64)
    tab = dict(ep=rows[:, 0].astype(int), f=rows[:, 1].astype(int), elapsed=rows[:, 2].astype(int), tts=rows[:, 3].astype(int), eps=rows[:, 4])
    tab["cue_visible"] = np.array([eps[e]["_opp"][f - 3 : f + 1, 1].any() for e, f in zip(tab["ep"], tab["f"])])
    return dict(eps=eps, feats=feats, feats_r=feats_r, full=full, full_r=full_r, labels=labels, tab=tab)


def feature(S, name: str) -> np.ndarray:
    tab, eps = S["tab"], S["eps"]
    e, f = tab["ep"], tab["f"]
    win = lambda arr_of, lo, hi: np.stack([arr_of(i)[j + lo : j + hi].reshape(-1) for i, j in zip(e, f)])  # noqa: E731
    if name == "opp4":
        return win(lambda i: eps[i]["_opp"], -3, 1)
    if name == "own4":
        return win(lambda i: eps[i]["_own"], -3, 1)
    if name == "ac_enc4":
        return win(lambda i: S["feats"][i]["ac"], -3, 1)
    if name == "re_enc3":
        return win(lambda i: S["feats"][i]["re"], -3, 0)
    key, src = {"ac_full": ("ac", "full"), "re_full": ("re", "full"), "ac_rand_full": ("ac", "full_r"), "re_rand_full": ("re", "full_r")}[name]
    return np.stack([S[src][i][key][j] for i, j in zip(e, f)])


def subsets(tab):
    normal = tab["eps"] <= 0.05
    return {"all": None, "normal": normal, "perturbed": ~normal, "cue_visible": tab["cue_visible"], "cue_hidden": ~tab["cue_visible"],
            "late": tab["tts"] <= 4}


def report(p, tab):
    y = tab["elapsed"]
    out = {k: probes.score(p, y, m) for k, m in subsets(tab).items()}
    out["mae_by_elapsed"] = probes.mae_by_class(p, y, N_CLASSES)
    for reg, m in (("normal", tab["eps"] <= 0.05), ("perturbed", tab["eps"] > 0.05)):
        out[f"mae_by_elapsed_{reg}"] = probes.mae_by_class(p[m], y[m], N_CLASSES) if m.any() else np.full(N_CLASSES, np.nan)
    out["confusion"] = probes.confusion(p, y, N_CLASSES)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="Pong")
    ap.add_argument("--ckpt", default="pretrained")
    ap.add_argument("--ks", default="4,8,12,16,19,24,32,64")
    ap.add_argument("--kinds", default="linear,mlp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--skip-cnn", action="store_true")
    args = common.parsed(ap.parse_args())
    device = common.get_device()
    common.seed_all(args.seed)
    out_dir = common.RUNS / "d1" / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    kinds = args.kinds.split(",")
    ks = [int(k) for k in args.ks.split(",")]

    agent, _ = agent_io.build_agent(args.game, args.ckpt, device)
    torch.manual_seed(12345)
    agent_rand, _ = agent_io.build_agent(args.game, "random", device)
    ex, ex_rand = states.StateExtractor(agent, device), states.StateExtractor(agent_rand, device)
    S_tr = build_split(data.load_episodes(args.game, "train", args.max_episodes), ex, ex_rand, "train")
    S_te = build_split(data.load_episodes(args.game, "test", args.max_episodes), ex, ex_rand, "test")
    tab_tr, tab_te = S_tr["tab"], S_te["tab"]
    val_eps = set(range(0, len(S_tr["eps"]), 6)) if len(S_tr["eps"]) >= 6 else {len(S_tr["eps"]) - 1}
    is_val = np.array([e in val_eps for e in tab_tr["ep"]])
    y_tr, y_te = tab_tr["elapsed"], tab_te["elapsed"]
    print(f"pause frames: fit {int((~is_val).sum())}, val {int(is_val.sum())}, test {len(y_te)}; "
          f"test normal {int((tab_te['eps'] <= 0.05).sum())}, perturbed {int((tab_te['eps'] > 0.05).sum())}")
    med = int(np.median(y_tr))
    res = dict(meta=dict(game=args.game, ckpt=args.ckpt, n_fit=int((~is_val).sum()), n_val=int(is_val.sum()), n_test=int(len(y_te)),
                         n_classes=N_CLASSES, ks=ks, kinds=kinds,
                         chance=dict(mae=float(np.abs(y_te - med).mean()), acc=float((y_te == med).mean()), acc1=float((np.abs(y_te - med) <= 1).mean()))),
               probe={}, history={})
    preds = {}

    def fit_eval(name, X_tr, X_te, kind):
        m = probes.fit_vec_probe(X_tr[~is_val], y_tr[~is_val], X_tr[is_val], y_tr[is_val], N_CLASSES, kind, device, args.seed)
        p = probes.predict_vec(m, X_te, device)
        r = report(p, tab_te)
        print(f"  {name:>14s} [{kind:6s}] test MAE {r['all']['mae']:.2f}  normal {r['normal']['mae']:.2f}  perturbed {r['perturbed']['mae']:.2f}  "
              f"exact {r['all']['acc']:.2f}", flush=True)
        return m, p, r

    # ---- (A) probing -----------------------------------------------------------------------------
    print("(A) probing elapsed time")
    for name in ("opp4", "own4", "ac_enc4", "re_enc3", "ac_full", "re_full", "ac_rand_full", "re_rand_full"):
        X_tr, X_te = feature(S_tr, name), feature(S_te, name)
        res["probe"][name] = {}
        for kind in kinds:
            _, p, r = fit_eval(name, X_tr, X_te, kind)
            res["probe"][name][kind] = r
            preds[f"{name}__{kind}"] = p.argmax(1).astype(np.int8)
        del X_tr, X_te
    if not args.skip_cnn:
        fr = lambda S: np.stack([S["eps"][i]["obs"][j - 3 : j + 1] for i, j in zip(S["tab"]["ep"], S["tab"]["f"])])  # noqa: E731
        ac_ = lambda S: np.stack([S["eps"][i]["act"][j - 3 : j + 1] for i, j in zip(S["tab"]["ep"], S["tab"]["f"])])  # noqa: E731
        F_tr, A_tr, F_te, A_te = fr(S_tr), ac_(S_tr), fr(S_te), ac_(S_te)
        m = probes.fit_cnn_probe(F_tr[~is_val], A_tr[~is_val], y_tr[~is_val], F_tr[is_val], A_tr[is_val], y_tr[is_val],
                                 N_CLASSES, agent_io.num_actions(args.game), device, args.seed)
        p = probes.predict_cnn(m, F_te, A_te, device)
        res["probe"]["pix4_cnn"] = {"cnn": report(p, tab_te)}
        preds["pix4_cnn__cnn"] = p.argmax(1).astype(np.int8)
        r = res["probe"]["pix4_cnn"]["cnn"]
        print(f"  {'pix4_cnn':>14s} [cnn   ] test MAE {r['all']['mae']:.2f}  normal {r['normal']['mae']:.2f}  perturbed {r['perturbed']['mae']:.2f}  exact {r['all']['acc']:.2f}")
        del F_tr, F_te

    # ---- (B) history dependency ------------------------------------------------------------------
    print("(B) history dependency: burn-in on the last K frames only")
    full_probe, X_full_te = {}, {}
    for key in ("ac", "re"):
        X_tr, X_full_te[key] = feature(S_tr, f"{key}_full"), feature(S_te, f"{key}_full")
        full_probe[key] = probes.fit_vec_probe(X_tr[~is_val], y_tr[~is_val], X_tr[is_val], y_tr[is_val], N_CLASSES, "linear", device, args.seed)
        res["history"][key] = dict(own_probe={}, full_probe={}, rel_dist={}, mae_grid=[])
    for K in ks:
        B_tr = ex.burnin_states(S_tr["feats"], tab_tr["ep"], tab_tr["f"], K)
        B_te = ex.burnin_states(S_te["feats"], tab_te["ep"], tab_te["f"], K)
        for key in ("ac", "re"):
            _, p, r = fit_eval(f"{key}_burn{K}", B_tr[key], B_te[key], "linear")
            H = res["history"][key]
            H["own_probe"][K] = {k: r[k] for k in ("all", "normal", "perturbed")}
            H["mae_grid"].append(r["mae_by_elapsed"])
            # event still inside the K-frame window  <=>  K >= elapsed + 2
            inside = K >= y_te + 2
            H["own_probe"][K]["event_in_window"] = probes.score(p, y_te, inside)
            H["own_probe"][K]["event_out_of_window"] = probes.score(p, y_te, ~inside)
            H["full_probe"][K] = probes.score(probes.predict_vec(full_probe[key], B_te[key], device), y_te)
            a, b = B_te[key].astype(np.float32), X_full_te[key].astype(np.float32)
            H["rel_dist"][K] = float(np.mean(np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-6)))
            preds[f"{key}_burn{K}__linear"] = p.argmax(1).astype(np.int8)
    for key in ("ac", "re"):
        res["history"][key]["full"] = {k: res["probe"][f"{key}_full"]["linear"][k] for k in ("all", "normal", "perturbed")}

    # ---- clock decoders for d1_20 (state -> frames since last point, all frames, 32 bins) -----------
    print("clock decoders (all frames)")
    res["clock"] = {}
    rng = np.random.default_rng(args.seed)
    for src in ("ac", "re", "acre"):
        def allframes(S, n_max):
            e = np.concatenate([np.full(len(l["since"]), i) for i, l in enumerate(S["labels"])])
            f = np.concatenate([np.arange(len(l["since"])) for l in S["labels"]])
            y = np.concatenate([l["since"] for l in S["labels"]])
            keep = np.nonzero((y < memcond.NUM_BINS - 1) | (rng.random(len(y)) < 0.1))[0]   # thin out the dominant "long ago" class
            keep = rng.permutation(keep)[:n_max]
            cat = lambda i, j: (S["full"][i][src][j] if src != "acre" else np.concatenate((S["full"][i]["ac"][j], S["full"][i]["re"][j])))  # noqa: E731
            return np.stack([cat(i, j) for i, j in zip(e[keep], f[keep])]), y[keep], e[keep]
        X, y, e = allframes(S_tr, 60000)
        v = np.array([i in val_eps for i in e])
        m = probes.fit_vec_probe(X[~v], y[~v], X[v], y[v], memcond.NUM_BINS, "linear", device, args.seed)
        Xt, yt, _ = allframes(S_te, 30000)
        p = probes.predict_vec(m, Xt, device)
        in_pause = yt < 16
        res["clock"][src] = dict(all=probes.score(p, yt), in_pause=probes.score(p, yt, in_pause))
        torch.save(dict(state_dict=m.state_dict(), dim=X.shape[1], n_classes=memcond.NUM_BINS, kind="linear", source=src), out_dir / f"clock_{src}.pt")
        print(f"  clock decoder {src}: in-pause MAE {res['clock'][src]['in_pause']['mae']:.2f}, exact {res['clock'][src]['in_pause']['acc']:.2f}")

    common.save_json(res, out_dir / "results.json")
    np.savez_compressed(out_dir / "preds.npz", elapsed=y_te, eps=tab_te["eps"], tts=tab_te["tts"], cue_visible=tab_te["cue_visible"], **preds)
    print("->", out_dir / "results.json")


if __name__ == "__main__":
    main()
