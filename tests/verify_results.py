"""Recompute experiment metrics and paired comparisons from the saved outcomes."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPECTED = json.loads((DATA / "expected_metrics.json").read_text())
Z = np.load(DATA / "events.npz", allow_pickle=False)
REPEATS = ("", "_s1", "_s2")
HISTORIES = ("ft_none", "mem_re", "framepack", "ctx32", "ctx32_a4", "ctx32_mask4")
BOXING = (
    "pretrained",
    "tf_k1",
    "tf_noise35_k1",
    "recon_k1",
    "recon_k3",
    "recon_k7",
    "sampled_k1",
    "sampled_k3",
    "sampled_k7",
    "mix50_k1",
    "mix50_k3",
)


def csv_rows(name):
    with (DATA / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def check_table(name, computed):
    """Compare a group of rounded metrics with the frozen release values."""
    reference = EXPECTED[name]
    assert len(computed) == len(reference), (name, len(computed), len(reference))
    for i, (row, expected) in enumerate(zip(computed, reference), start=1):
        assert row == expected, (name, i, row, expected)
    print(f"PASS  {name:12} {len(computed):2} rows")


def rounded(values):
    return [f"{v:.1f}" for v in values]


def seeds(values):
    a = np.array(values, dtype=float)
    return rounded(a) + [f"{a.mean():.1f}±{a.std(ddof=1):.1f}"]


def pong(tag, offset=0):
    delay = Z[f"off{offset}_{tag}"]
    truth = Z[f"off{offset}_delay_true"]
    standard = Z[f"off{offset}_eps"] <= 0.05
    on = np.isin(delay, (16, 17))
    exact = delay == truth[:, None]
    balanced = np.mean([exact[truth == k].mean() for k in (16, 17)])
    return 100 * np.array(
        [
            on.mean(),
            exact.mean(),
            balanced,
            ((delay >= 0) & (delay < 16)).mean(),
            (delay > 17).mean(),
            (delay < 0).mean(),
            on[standard].mean(),
            on[~standard].mean(),
        ]
    )


def failed(tag, mode="sampled", step=200):
    t = Z[f"box_{tag}_{mode}"]
    assert t.shape == (256, 4, 2)
    return ((t > 0) & (t <= step)).any(-1)


def rate(tag, mode="sampled", step=200):
    return 100 * failed(tag, mode, step).mean()


def horizons(tag, mode="sampled"):
    return rounded([rate(tag, mode, h) for h in (15, 48, 100, 200)])


def tables():
    assert __debug__, "Run without -O"
    logs = {r["tag"]: r for r in csv_rows("training")}
    assert len(logs) == 47 and all(r["step"] == "20000" for r in logs.values())
    assert len(EXPECTED) == 10 and sum(map(len, EXPECTED.values())) == 65
    check_table(
        "data",
        [[r["standard"], r["perturbed"], r["steps"]] for r in csv_rows("episodes")],
    )
    inputs = (
        "opp4",
        "pix4_cnn",
        "ac_enc4",
        "re_enc3",
        "ac_rand_full",
        "re_rand_full",
        "ac_full",
        "re_full",
    )
    probes = []
    for source in inputs:
        models = ("linear", "cnn" if source == "pix4_cnn" else "mlp")
        keys = [f"mae_{source}__{model}" for model in models]
        probes.append([f"{Z[k].mean():.2f}" if k in Z else "--" for k in keys])
    check_table("probe", probes)
    runs = {t: np.stack([pong(t + s) for s in REPEATS]) for t in HISTORIES}
    check_table("seeds", [seeds(v[:, 0]) for v in runs.values()])
    check_table("history", [rounded(v.mean(0)[1:6]) for v in runs.values()])
    def offset_row(model):
        def metric(offset,col):
            vals = [pong(model+s,offset)[col] for s in REPEATS]
            return np.mean(vals)
        return rounded([metric(o,0) for o in (0,6,12)]+[metric(0,6),metric(0,7)])
    check_table("offsets",[offset_row(t) for t in ("ft_none","ctx32","ctx32_a4","ctx32_mask4")])
    signals = (
        "pretrained",
        "ft_none",
        "mem_acre_shuf",
        "mem_ac",
        "mem_re",
        "mem_acre",
        "mem_tau__dec_ac",
        "mem_tau__dec_re",
        "mem_tau__dec_acre",
        "mem_tau",
    )
    check_table("signal", [rounded(pong(tag)[[0, 6, 7]]) for tag in signals])
    diagnosis = [horizons("pretrained", x) for x in ("gt", "recon_train", "sampled")]
    diagnosis += [horizons("pretrained__steps", x) for x in ("sampled_n1", "sampled_n10")]
    check_table("diagnosis", diagnosis + [horizons("pretrained__policy")])
    full = []
    for tag in BOXING:
        base = tag == "pretrained"
        loss = float(logs["tf_k1"]["initial"] if base else logs[tag]["final"])
        full.append(
            ["--" if base else tag[-1]]
            + horizons(tag)
            + rounded([rate(tag + "__policy"), rate(tag, "gt")])
            + [f"{1000 * loss:.3f}"]
        )
    check_table("boxing", full)
    repeat = [
        seeds([rate(t + s + suffix) for s in REPEATS])
        for suffix in ("", "__policy")
        for t in ("tf_k1", "tf_noise35_k1")
    ]
    check_table("repeat", repeat)
    alignment = [
        seeds([100 * (Z[f"ctrl_{arm}{seed}_{mode}"] > 0).any(-1).mean() for seed in REPEATS])
        for mode in ("replay", "policy")
        for arm in ("clean", "aligned", "mismatch")
    ]
    check_table("aligned", alignment)
    print("Pong mean on-time, exact, balanced, early, late, miss, standard, perturbed (%)")
    for tag, v in runs.items():
        print(f"{tag:12}", *rounded(v.mean(0)))


def paired_checks():
    assert int(Z["parameters_mem_re"] - Z["parameters_ft_none"]) == 262400
    assert list(np.unique(Z["off0_delay_true"], return_counts=True)[1]) == [193, 390]
    y = np.concatenate([Z["off0_mem_re" + s][Z["off0_ft_none" + s] < 0] for s in REPEATS])
    counts = [
        np.isin(y, [16, 17]).sum(),
        (y > 17).sum(),
        ((y >= 0) & (y < 16)).sum(),
        (y < 0).sum(),
    ]
    assert len(y) == 6873 and counts == [1777, 3980, 736, 380]
    gain = np.array([pong("mem_re" + s)[0] - pong("ft_none" + s)[0] for s in REPEATS])
    print(f"RE gain {gain.mean():.2f} points, SD {gain.std(ddof=1):.2f}")
    for suffix in ("", "__policy"):
        diffs = [rate("tf_noise35_k1" + s + suffix) - rate("tf_k1" + s + suffix) for s in REPEATS]
        print("Noise minus TF (points)", suffix or "replay", *rounded(diffs))
    diff = failed("tf_noise35_k1").astype(float) - failed("tf_k1")
    assert ((diff < 0).sum(), (diff > 0).sum()) == (264, 168)
    ep = Z["start_ep"]
    ids = np.unique(ep)
    assert len(ids) == 28
    nums = np.array([diff[ep == i].sum() for i in ids])
    den = np.array([diff[ep == i].size for i in ids])
    idx = np.random.default_rng(6672).integers(len(ids), size=(10000, len(ids)))
    bounds = np.percentile(100 * nums[idx].sum(1) / den[idx].sum(1), [2.5, 97.5])
    np.testing.assert_array_equal(bounds.round(2), [-12.92, -5.73])
    assert rate("pretrained") == 100 * 968 / 1024
    reference = Z["box_pretrained_sampled"]
    white, black = reference[..., 0], reference[..., 1]
    assert ((black > 0) & ((white == 0) | (black < white))).sum() == 937
    for scale, duration, expected in (
        (0.8, 3, [70.5, 60.5]),
        (1.2, 3, [70.6, 61.3]),
        (1, 5, [69.9, 59.9]),
    ):
        vals = [
            100 * (Z[f"sensitivity_{t}_{scale}_{duration}"] > 0).any(-1).mean()
            for t in ("tf_k1", "tf_noise35_k1")
        ]
        assert rounded(vals) == rounded(expected)
    edits = csv_rows("interventions")
    assert len(edits) == 114
    for r in edits:
        ratio = Z["ratio_" + r["tag"] + "_" + r["condition"]]
        idx = int(r["boxer"] == "black")
        estimate = np.median(ratio[:, :, idx].astype(np.float32).mean(1))
        assert abs(estimate - float(r["median"])) < 0.001
    erased = [r for r in edits if r["condition"].startswith("erase_" + r["boxer"])]
    assert len(erased) == 24 and all(float(r["median"]) == 0 for r in erased)
    hits = [
        int(r["draws"]) - int(r["below_threshold"])
        for r in erased
        if r["condition"] == "erase_white_1"
    ]
    assert hits == [2, 8, 0]
    d = json.loads((DATA / "diagnostics.json").read_text())
    assert d["pong"]["serve_delay_hist"] == {"16": 196, "17": 394}
    assert d["boxing"]["real_windows_flagged_vanished"] == 0
    print("PASS  paired comparisons, episode bootstrap, detector checks and edits")


def first_weak_frame():
    """Secondary analysis. A first weak frame can recover before the three-step criterion."""
    for tag, expected in (("tf_k1", (2146, 2078)), ("tf_noise35_k1", (1536, 1444))):
        totals = np.zeros(2, dtype=int)
        for seed in REPEATS:
            name = tag + seed
            weak = np.unpackbits(Z["weak_" + name], axis=2).astype(bool)
            assert weak.shape == (256, 4, 200, 2)
            sustained = weak[:, :, :-2] & weak[:, :, 1:-1] & weak[:, :, 2:]
            onset = np.where(sustained.any(2), sustained.argmax(2) + 1, 0)
            np.testing.assert_array_equal(onset, Z["box_" + name + "_sampled"])
            # Only consider initial dips with two subsequent observations available.
            black = weak[:, :, :198, 1]
            dip = black.any(2)
            first = black.argmax(2) + 1
            persists = dip & (first == onset[:, :, 1])
            totals += [dip.sum(), persists.sum()]
            print(f"{name:20} {dip.sum():3} first dips, {persists.sum():3} immediately sustained")
        assert tuple(totals) == expected
        print(
            f"{tag} black boxer replay: {100 * totals[0] / 3072:.1f}% dip, "
            f"{100 * totals[1] / totals[0]:.1f}% sustained given a dip"
        )


def controls():
    """Reconstruct new claims from per-trial delays, first event times and paired positions."""
    checks = csv_rows("checkpoints")
    assert len(set(r["checkpoint_sha256"] for r in checks)) == len(checks) == 15
    for r in checks:
        assert (r["steps"],r["records"]) == ("20000","21")
    for s in ("0","1","2"):
        matched = [r for r in checks if r["game"]=="Boxing" and r["seed"]==s]
        assert len(matched)==3 and len(set(r["plan_sha256"] for r in matched))==1
    run = {name: np.stack([pong(name + s) for s in REPEATS]) for name in HISTORIES}
    assert (Z["off0_eps"] <= .05).sum() == 302
    assert Z["off0_delay_true"].size == 583
    dv = run["ctx32_a4"] - run["ft_none"]
    da = run["ctx32"] - run["ctx32_mask4"]
    def stats(a, mean, sd):
        assert (round(a.mean(),2), round(a.std(ddof=1),2)) == (mean,sd)
    stats(dv[:,0], 14.42, 1.55)
    stats(da[:,0], .73, 2.64)
    assert rounded(dv.mean(0)[-2:]) == ["5.1","24.4"]
    assert rounded(da[:,0]) == ["-2.3","2.3","2.2"]
    for o in (0,6,12):
        assert all(pong("ctx32_a4"+s,o)[0] > pong("ft_none"+s,o)[0] for s in REPEATS)
    rates = [np.mean([100*(Z["off0_ctx32"+s][Z["off0_delay_true"]==k]==k).mean()
                      for s in REPEATS]) for k in (16,17)]
    assert rounded(rates)==["75.9","62.9"]
    print("PASS  15 checkpoint records, paired Pong changes and delay-specific accuracy")

    R = np.load(DATA/"response.npz",allow_pickle=False)
    assert len(set(zip(R["start_ep"],R["start_t"]))) == 512
    assert len(set(zip(Z["start_ep"],Z["start_t"]))) == 256
    delta = R["delta"].repeat(4,axis=0)
    assert delta.shape==(2048,2) and np.all((delta**2).sum(1)==4)
    rows = csv_rows("boxing_per_seed")
    response, hist = {}, {}
    arms = ("clean","aligned","mismatch")
    for arm in arms:
        med = []
        for i,s in enumerate(REPEATS):
            row = next(r for r in rows if r["arm"]==arm and r["seed"]==str(i))
            tag = arm+s
            p = R[tag+"_centroids"]
            vis = R[tag+"_strength"] >= 8.08
            ok = vis.all(1)
            movement = ((p[:,1]-p[:,0])*delta).sum(1)/4
            diff = p[:,1]-R["reference"]
            follows = vis[:,1] & (np.linalg.norm(diff-delta,axis=1)<np.linalg.norm(diff,axis=1))
            val = np.array([np.median(movement[ok]),100*ok.mean(),100*follows.mean()])
            np.testing.assert_allclose(val,[float(row[k]) for k in
                ("response","joint_visible_pct","follows_pct")],atol=1e-6)
            med.append(val)
        response[arm] = np.mean(med,axis=0)
        for mode in ("gt","policy","replay"):
            t = np.stack([Z[f"ctrl_{arm}{s}_{mode}"] for s in REPEATS])
            assert t.shape==(3,256,4,2)
            if mode=="gt":
                assert not t.any()
            hist[arm,mode] = t
    np.testing.assert_array_equal(np.stack(list(response.values()))[:,0].round(3),[.997,.998,.647])
    assert rounded([response[a][1] for a in arms]) == ["100.0","100.0","99.8"]
    assert rounded([response[a][2] for a in arms]) == ["93.5","94.0","55.2"]
    edits = [float(r["edit_pct"]) for r in rows if r["arm"]=="aligned"]
    assert round(np.mean(edits),2)==30.74
    print("PASS  9 paired shift tests, visibility, centroids and mean response")
    for mode in ("replay","policy"):
        clean, aligned, mismatch = [(hist[a,mode]>0).any(-1) for a in arms]
        def pct(t):
            return t.mean((1,2))*100
        assert np.all(pct(clean)>pct(aligned))
        diff = pct(mismatch)-pct(aligned)
        counts = mismatch.sum((0,2))-aligned.sum((0,2))
        assert (counts>=0).all()
        if mode=="replay":
            stats(diff,45.12,16.96)
            assert rounded(diff)==["62.5","44.2","28.6"]
            assert (counts>0).sum()==247
            assert [mismatch.sum(),aligned.sum()]==[3069,1683]
            assert [(hist[a,mode][...,1]>0).sum() for a in arms[1:]]==[1618,3069]
            assert rounded([100*((hist[a,mode]>0)&(hist[a,mode]<=48)).any(-1).mean()
                            for a in arms[1:]]) == ["12.2","82.5"]
            stats(pct(clean)-pct(aligned),17.48,16.17)
        else:
            stats(diff,76.69,12.72)
            assert (counts>0).sum()==256
    for arm, exp in (("aligned",["54.6","55.1","54.0"]),("mismatch",["99.9"]*3)):
        vals = [np.mean([float(r["failure_pct"]) for r in csv_rows("sensitivity")
               if r["model"]==arm and r["protocol"]=="replay"
               and float(r["threshold_factor"])==factor and int(r["run_length"])==k])
               for factor,k in ((.8,3),(1.2,3),(1,5))]
        assert rounded(vals)==exp
    print("PASS  replay and policy seed differences, per-start counts, fighter identity and sensitivity summaries")


def text_checks():
    records = csv_rows("training")
    assert all(float(r["lr"]) == 1e-4 and int(r["targets_per_step"]) == 64 for r in records)
    assert [sum(r["game"]==x for r in records) for x in ("Pong","Boxing")] == [24,23]
    assert Z["parameters_ft_none"]==4406083
    assert Z["parameters_ctx32_a4"]-Z["parameters_ft_none"]==48384
    assert Z["parameters_ctx32"]==Z["parameters_ctx32_mask4"]==4454131
    d=json.loads((DATA/"diagnostics.json").read_text())
    assert [d["probe"][k] for k in ("n_fit","n_val","n_test")]==[20280,4231,9244]
    assert round(d["probe"]["chance"]["mae"],2)==3.92
    assert round(100*d["pong"]["ball_recall"],2)==99.93 and d["pong"]["ball_false_positive_rate"]==0
    assert set(d["pong"]["serve_frame_agreement_with_emulator"].values())=={1.0}
    assert [round(d["history"]["own_probe"][k]["all"]["mae"],2) for k in ("4","16")]==[1.42,.39]
    assert [round(d["history"]["full_probe"][k]["mae"],2) for k in ("4","16")]==[4.31,.67]
    assert d["boxing"]["thresholds"]=={"white":13.8, "black":8.08}
    assert d["boxing"]["real_windows"]==189
    for off,n in ((0,583),(6,583),(12,580)):
        assert len(set(zip(Z[f"off{off}_episode"],Z[f"off{off}_score_step"])))==n
        for t in HISTORIES:
            for s in REPEATS:
                assert Z[f"off{off}_{t}{s}"].shape==(n,16)
    paddles = {x["edit"]:float(x["median"]) for x in csv_rows("paddle")}
    assert [paddles[k] for k in ("control","opp_d+4","agent_d+4","opp_d-3")]==[17,13,17,20]
    shifts = [Z["off6_mem_re"+("__shift"+str(k) if k else "")] for k in (-4,-2,0,2,4)]
    assert all(a.min()>=0 and np.median(a-Z["off6_delay_true"][:,None])==0 for a in shifts)
    assert [round(a.mean(),2) for a in shifts]==[18.13,17.26,16.48,15.64,14.83]
    assert rounded([pong(t,12)[0] for t in ("mem_re","mem_re__burn4","ft_none","mem_re__burn16",
                                            "mem_re__burn32")])==["75.1","23.1","58.5","66.8","73.6"]
    assert rounded([pong(t)[0] for t in ("mem_re__burn4","ctx8","ctx16")])==["65.7","54.8","57.8"]
    pos={r["mode"]:float(r["opponent"]) for r in csv_rows("positions")}
    assert [round(pos[k],2) for k in ("sampled","gt")]==[6.55,.45]
    fades = {r["tag"]:float(r["median"]) for r in csv_rows("interventions")
             if r["boxer"]=="black" and r["condition"]=="fade_black_0.55"}
    assert [round(fades[k],2) for k in ("tf_k1","tf_noise35_k1")]==[.77,0.]
    print("PASS  training metadata, offsets, detectors, edit and burn-in estimates, position and recovery")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required. Re-run without -O.")
    tables()
    paired_checks()
    first_weak_frame()
    controls()
    text_checks()
