"""Score only complete, matched sets of arms and report per-training-seed differences."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PONG = ("ctx32_a4", "ctx32_mask4")
BOX = ("clean", "aligned", "mismatch")
OFFSETS = (0, 6, 12)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def saved(out):
    return all((out / file).is_file() for file in (".done", "arrays.npz", "results.json"))


def read(path):
    return json.loads(path.read_text())


def tag(arm, seed):
    return arm + (f"_s{seed}" if seed else "")


def match(store, key, value):
    prior = store.setdefault(key, value)
    np.testing.assert_array_equal(prior, value, err_msg=f"Mismatched {key}")


def inputs(out, arm, seed, smoke):
    r = read(out / "results.json")
    m = r["meta"]
    train = m["train_meta"]
    require(
        train["arm"] == arm and train["seed"] == seed and train["tag"] == tag(arm, seed),
        f"Wrong checkpoint at {out}",
    )
    if not smoke:
        require(
            train["protocol"] == "controls-v1"
            and train["steps"] == 20000
            and train["batch_size"] == 32
            and train["ckpt"] == "pretrained"
            and train["max_episodes"] is None
            and train["lr"] == 1e-4
            and train["feedback"] == ("recon" if arm in PONG else "none")
            and train["action_len"] == 4
            and train["ar_steps"] == 1,
            f"Training settings changed at {out}",
        )
        if arm in BOX:
            require(train["pixels"] == 2 and train["edit_prob"] == 1.0, f"Wrong intervention: {out}")
        if "eval_seed" in m:
            require(m["eval_seed"] == 0 and m["split"] == "test", f"Wrong evaluation at {out}")
    return r


def score_pong(y, p):
    require(p.shape[0] == len(y) and p.ndim == 2, "Pong axes disagree")
    hit = p == y[:, None]
    return dict(
        on_time_pct=100 * np.isin(p, [16, 17]).mean(),
        exact_pct=100 * hit.mean(),
        balanced_exact_pct=100 * np.mean([hit[y == v].mean() for v in (16, 17) if (y == v).any()]),
        early_pct=100 * ((p >= 0) & (p < 16)).mean(),
        late_pct=100 * (p > 17).mean(),
        miss_pct=100 * (p < 0).mean(),
    )


def add(rows, game, seed, arm, metrics, offset=""):
    for k, v in metrics.items():
        rows.append(dict(game=game, seed=seed, arm=arm, offset=offset, metric=k, value=v))


def pong(root, seed, store, rows, smoke):
    paths = {a: root / "d1/serve" / tag(a, seed) for a in PONG}
    if not all(saved(p) for p in paths.values()):
        return False
    ref_dir = os.environ.get("DX_CONTROL_REFERENCE")
    baseline = Path(ref_dir) / "pong.npz" if ref_dir else ROOT / "data" / "events.npz"
    with np.load(baseline) as ref:
        for a, out in paths.items():
            r = inputs(out, a, seed, smoke)
            m = r["meta"]
            if not smoke:
                require(
                    (
                        m["dreams"],
                        m["horizon"],
                        m["eval_batch"],
                        m["context_len"],
                        m["on_time_window"],
                        m["variant"],
                    )
                    == (16, 40, 1024, 32, [16, 17], "official"),
                    "Pong evaluation changed",
                )
            with np.load(out / "arrays.npz") as z:
                for off in OFFSETS:
                    pre = f"off{off}_"
                    for name in ("episode", "score_step", "delay_true", "eps", "cue_lag"):
                        match(store, pre + name, z[pre + name])
                        if not smoke:
                            np.testing.assert_array_equal(z[pre + name], ref[pre + name])
                    y, p = z[pre + "delay_true"], z[pre + "delay_dream"]
                    metrics = score_pong(y, p)
                    if not smoke:
                        require(p.shape == ref[pre + "ctx32"].shape, "Wrong dream count")
                        np.testing.assert_allclose(
                            metrics["on_time_pct"], 100 * r["offsets"][str(off)]["all"]["on_time"]
                        )
                    add(rows, "Pong", seed, a, metrics, off)
        if not smoke:
            for off in OFFSETS:
                pre = f"off{off}_"
                for a in ("ft_none", "ctx32"):
                    add(
                        rows,
                        "Pong",
                        seed,
                        a,
                        score_pong(ref[pre + "delay_true"], ref[pre + tag(a, seed)]),
                        off,
                    )
    return True


def boxing(root, seed, store, rows, smoke):
    folders = {
        arm: [
            root / "d2/response" / tag(arm, seed),
            root / "d2/diag" / tag(arm, seed),
            root / "d2/diag" / (tag(arm, seed) + "__policy"),
        ]
        for arm in BOX
    }
    if not all(saved(path) for group in folders.values() for path in group):
        return False
    for arm, (response, replay, policy) in folders.items():
        log = root / "train/Boxing" / tag(arm, seed) / "log.jsonl"
        rec = json.loads(log.read_text().splitlines()[-1])
        require(
            rec["step"] == (2 if smoke else 20000)
            and rec["planned"] > 0
            and rec["edited"] == (0 if arm == "clean" else rec["planned"]),
            f"Incomplete edits in {log}",
        )
        for key in ("plan_sha256", "segments", "eligible", "directions"):
            match(store, f"plan_{seed}_{key}", rec[key])
        res = inputs(response, arm, seed, smoke)
        m = res["meta"]
        if not smoke:
            require(
                (m["starts"], m["draws"], m["seed"], m["pixels"], m["batch"]) == (512, 4, 0, 2, 128),
                "Response settings changed",
            )
        with np.load(response / "arrays.npz") as z:
            for name in ("start_ep", "start_t", "delta", "reference"):
                match(store, "response_" + name, z[name])
        probe = res["metrics"]
        metrics = dict(
            response=probe["response_median"],
            joint_visible_pct=100 * probe["joint_visible"],
            follows_pct=100 * probe["follows_all"],
            edit_pct=100 * rec["edited"] / rec["segments"],
        )
        for path, actions in ((replay, "replay"), (policy, "policy")):
            r = inputs(path, arm, seed, smoke)
            m = r["meta"]
            require(m["actions"] == actions, "Action protocol mismatch")
            require(m["thresholds"]["black"] == res["meta"]["threshold"], "Inconsistent detector")
            if not smoke:
                require(
                    (m["starts"], m["seeds"], m["horizon"], m["eval_batch"], m["starts_mode"])
                    == (256, 4, 200, 256, "random"),
                    "Boxing evaluation changed",
                )
            with np.load(path / "arrays.npz") as z:
                for name in ("start_ep", "start_t"):
                    match(store, "rollout_" + name, z[name])
                for cond in ("gt", "sampled") if actions == "replay" else ("sampled",):
                    st = z["strength_" + cond].astype(np.float32)
                    weak = st < np.array([m["thresholds"]["white"], m["thresholds"]["black"]])
                    v = (weak[:, :, :-2] & weak[:, :, 1:-1] & weak[:, :, 2:]).any(axis=2)
                    for who, vals in (("any", v.any(-1)), ("black", v[:, :, 1])):
                        rate = r["conditions"][cond]["vanished_" + who][str(m["horizon"])]
                        np.testing.assert_allclose(rate, vals.mean())
                        label = "gt" if cond == "gt" else actions
                        metrics[f"{label}_{who}_pct"] = 100 * rate
        add(rows, "Boxing", seed, arm, metrics)
    return True


def export(rows, out, smoke):
    out.mkdir(exist_ok=True, parents=True)
    lookup = {(r["game"], r["seed"], r["arm"], r["offset"], r["metric"]): r["value"] for r in rows}
    diff = []
    # A minus B. Do not treat repeated dreams as independent training seeds.
    pairs = [
        ("ctx32_a4", "ft_none"),
        ("ctx32", "ctx32_mask4"),
        ("mismatch", "aligned"),
        ("aligned", "clean"),
        ("mismatch", "clean"),
    ]
    for a, b in pairs:
        for (game, seed, arm, offset, k), v in lookup.items():
            other = (game, seed, b, offset, k)
            if arm != a or other not in lookup or k == "edit_pct":
                continue
            base = lookup[other]
            val = None if v is None or base is None else v - base
            add(diff, game, seed, a + " - " + b, {k.replace("_pct", "_pp"): val}, offset)

    def write_csv(name, data):
        if not data:
            return
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    write_csv("per_seed.csv", rows)
    write_csv("paired.csv", diff)
    text = [
        "# " + ("SMOKE TEST ONLY" if smoke else "DIAMOND controls"),
        "",
        "Values are means across complete training seeds. SD uses n−1. Deltas are computed within seed. Rates use %, differences use percentage points. A missing response means that no paired prediction passed the visibility check.",
        "",
    ]
    aggregates = []
    for game in ("Pong", "Boxing"):
        sub = [r for r in rows + diff if r["game"] == game]
        if not sub:
            continue
        text.extend(
            [
                f"## {game}",
                "",
                "| Arm or paired difference | Offset | Metric | Seeds | Mean | SD |",
                "|---|---:|---|---|---:|---:|",
            ]
        )
        groups = defaultdict(dict)
        for r in sub:
            groups[r["arm"], r["offset"], r["metric"]][r["seed"]] = r["value"]
        for (arm, off, k), d in groups.items():
            valid = {s: v for s, v in d.items() if v is not None}
            vals = list(valid.values())
            seeds = ",".join(map(str, sorted(valid)))
            mean = float(np.mean(vals)) if vals else None
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            aggregates.append(dict(game=game, arm=arm, offset=off, metric=k, seeds=seeds, mean=mean, sd=sd))

            def fmt(x):
                return "—" if x is None else f"{x:.3f}"

            line = f"| {arm} | {off} | {k} | {seeds} | {fmt(mean)} | {fmt(sd)} |"
            text.append(line)
            if (off == 0 and k.startswith(("on_time", "balanced_exact"))) or k.startswith(
                ("response", "replay_any", "policy_any")
            ):
                print(line)
        text.append("")
    write_csv("aggregate.csv", aggregates)
    (out / "summary.md").write_text("\n".join(text) + "\n")
    print("Summary:", out / "summary.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    root = Path(os.environ["DX_RUNS"])
    rows = []
    store = {}
    for seed in [0] if args.smoke else [0, 1, 2]:
        for evaluate in (pong, boxing):
            complete = evaluate(root, seed, store, rows, args.smoke)
            print(evaluate.__name__, seed, "checked" if complete else "incomplete, excluded")
            require(complete or not args.smoke, "Incomplete smoke test")
    if not rows:
        raise SystemExit("No complete groups yet. Check the run directory.")
    export(rows, root / ("smoke_check" if args.smoke else "summary"), args.smoke)


if __name__ == "__main__":
    main()
