"""Reduce four completed experiment trees to numeric data without pixels or weights."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(), parse_constant=lambda _: None)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def same(store, key, value):
    if key in store:
        np.testing.assert_array_equal(store[key], value, err_msg=key)
    store[key] = value


def onset(strength, thresholds, length=3):
    """First weak frame in a sustained run. Values 1..200, zero for censored."""
    low = strength.astype(np.float32) < np.asarray(thresholds)
    n = low.shape[2] - length + 1
    hit = np.logical_and.reduce([low[:, :, j : j + n] for j in range(length)])
    return np.where(hit.any(axis=2), hit.argmax(axis=2) + 1, 0).astype(np.uint8)


def extract(roots, out):
    out.mkdir(parents=True, exist_ok=True)
    events, training, interventions, positions = {}, [], [], []
    for stage, root in zip(("base", "followup", "context", "report"), roots):
        for path in sorted(root.glob("train/*/*/log.jsonl")):
            tag = path.parent.name
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert rows[-1]["step"] == 20000, path
            vals = [r["val_tf_loss"] for r in rows]
            training.append(
                {
                    "stage": stage,
                    "game": path.parent.parent.name,
                    "tag": tag,
                    "step": rows[-1]["step"],
                    "initial": vals[0],
                    "final": vals[-1],
                    "median_last_five": np.median(vals[-5:]),
                }
            )
        for path in sorted(root.glob("d1/serve/*/results.json")):
            j = read(path)
            tag = path.parent.name
            assert j["meta"]["on_time_window"] == [16, 17]
            with np.load(path.with_name("arrays.npz")) as a:
                for offset, result in j["offsets"].items():
                    prefix = "off" + offset + "_"
                    for key in ("delay_true", "eps", "cue_lag"):
                        same(events, prefix + key, a[prefix + key])
                    delay = a[prefix + "delay_dream"]
                    same(events, prefix + tag, delay)
                    assert delay.shape == (result["n_pauses"], 16)
                    valid = np.isin(delay, (16, 17))
                    np.testing.assert_allclose(valid.mean(), result["all"]["on_time"])
                    np.testing.assert_allclose((delay < 0).mean(), result["all"]["never"])
                meta = j["meta"]["train_meta"]
                if meta:
                    same(events, "parameters_" + meta["tag"], np.array(meta["num_params"]))
        for path in sorted(root.glob("d2/diag/*/results.json")):
            j = read(path)
            tag = path.parent.name
            thresholds = [j["meta"]["thresholds"][w] for w in ("white", "black")]
            same(events, "thresholds", np.array(thresholds))
            assert (j["meta"]["actions"] == "policy") == tag.endswith("__policy")
            with np.load(path.with_name("arrays.npz")) as a:
                for key in ("start_ep", "start_t"):
                    same(events, key, a[key])
                for mode, scores in j["conditions"].items():
                    strength = a["strength_" + mode]
                    assert strength.shape == (256, 4, 200, 2)
                    first = onset(strength, thresholds)
                    name = "box_" + tag + "_" + mode
                    same(events, name, first)
                    if mode == "sampled" and tag.startswith(("tf_k1", "tf_noise35_k1")):
                        # Two binary flags per generated step. No RGB data is stored.
                        weak = strength.astype(np.float32) < np.asarray(thresholds)
                        same(events, "weak_" + tag, np.packbits(weak, axis=2))
                    for idx, boxer in enumerate(("white", "black", "any")):
                        hit = first[..., idx] if idx < 2 else np.where(first, first, 201).min(-1)
                        for step in (15, 48, 100, 200):
                            rate = ((hit > 0) & (hit <= step)).mean()
                            np.testing.assert_allclose(rate, scores["vanished_" + boxer][str(step)])
                    if mode == "sampled" and tag in ("tf_k1", "tf_noise35_k1"):
                        for scale, duration in ((0.8, 3), (1.2, 3), (1, 5)):
                            same(
                                events,
                                f"sensitivity_{tag}_{scale}_{duration}",
                                onset(strength, np.array(thresholds) * scale, duration),
                            )
                    if tag == "pretrained":
                        player, opponent = scores["position_error_median"][14]
                        positions.append(
                            {"mode": mode, "step": 15, "player": player, "opponent": opponent}
                        )
        for path in sorted(root.glob("d2/interv/*/results.json")):
            tag = path.parent.name
            conditions = read(path)["variants"]["official"]
            with np.load(path.with_name("arrays.npz")) as a:
                for key in ("start_ep", "start_t"):
                    same(events, "edit_" + key, a[key])
                for condition, edit in conditions.items():
                    ratios = a["ratio_official_" + condition]
                    assert ratios.shape == (512, 4, 2)
                    same(events, "ratio_" + tag + "_" + condition, ratios)
                    for i, boxer in enumerate(("white", "black")):
                        score = edit["out"][boxer]
                        # Output arrays were saved as float16 after the float32 reduction.
                        value = np.median(ratios[:, :, i].astype(np.float32).mean(1))
                        np.testing.assert_allclose(value, score["median"], atol=0.001)
                        interventions.append(
                            {
                                "tag": tag,
                                "condition": condition,
                                "boxer": boxer,
                                "input_ratio": edit["input_ratio_median"][boxer],
                                "median": score["median"],
                                "lo": score["lo"],
                                "hi": score["hi"],
                                "below_threshold": round(2048 * edit["vanished_frac"][boxer]),
                                "draws": 2048,
                            }
                        )
    assert len(training) == len({r["tag"] for r in training}) == 32
    assert len(interventions) == 114
    base, followup = roots[:2]
    probe = read(base / "d1/probe/results.json")
    with np.load(base / "d1/probe/preds.npz") as a:
        for source, probes in probe["probe"].items():
            for kind, stats in probes.items():
                key = source + "__" + kind
                error = np.abs(a[key].astype(int) - a["elapsed"])
                np.testing.assert_allclose(error.mean(), stats["all"]["mae"])
                events["mae_" + key] = error.astype(np.uint8)
    for record in training:
        tag = record["tag"]
        prefix = "d1/serve" if record["game"] == "Pong" else "d2/diag"
        stage = roots[("base", "followup", "context", "report").index(record["stage"])]
        meta = read(stage / prefix / tag / "results.json")["meta"]["train_meta"]
        assert (meta["game"], meta["tag"], meta["steps"]) == (record["game"], tag, record["step"])
        assert meta["init"] == meta["ckpt"] == "pretrained"
        record.update(
            {
                k: meta[k]
                for k in (
                    "seed",
                    "feedback",
                    "ar_steps",
                    "mem",
                    "mem_shuffle",
                    "batch_size",
                    "lr",
                    "targets_per_step",
                    "num_params",
                )
            }
        )
        record.update(
            context_len=meta.get("context_len", 4),
            framepack=meta.get("framepack", False),
            ctx_noise_max=meta.get("ctx_noise_max", 0.0),
            mix_p=meta["mix_p"] if meta["feedback"] == "mixed" else "",
        )
    dataset = []
    for game in ("Pong", "Boxing"):
        for split in ("train", "test"):
            info = read(base / "data" / game / split / "index.json")
            assert info["total_steps"] == sum(ep["length"] for ep in info["episodes"])
            by_eps = [
                v["episodes"] for k, v in sorted(info["by_eps"].items(), key=lambda x: float(x[0]))
            ]
            dataset.append(
                {
                    "game": game,
                    "split": split,
                    "standard": by_eps[0],
                    "perturbed": by_eps[1],
                    "steps": info["total_steps"],
                }
            )
    extra = {
        "probe": probe["meta"],
        "history": read(followup / "d1/probe/results.json")["history"]["re"],
        "dream": read(followup / "d1/dream_probe/mem_re/results.json")["offsets"]["0"],
        "pong": read(base / "detectors/Pong.json"),
        "boxing": read(base / "detectors/Boxing.json"),
    }
    (out / "diagnostics.json").write_text(json.dumps(extra, indent=2, allow_nan=False) + "\n")
    for name, rows in (
        ("interventions", interventions),
        ("training", training),
        ("positions", positions),
        ("episodes", dataset),
    ):
        write_csv(out / (name + ".csv"), rows)
    np.savez_compressed(out / "events.npz", **events)
    print(f"Exported {len(training)} runs, {len(events)} numeric arrays, no frames or checkpoints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "roots", nargs=4, type=Path, help="base, followup, context, report, in order"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paddle", type=Path, help="Optional, separate PaddleTest output folder")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O to enable integrity checks.")
    extract(args.roots, args.out)

    if args.paddle:
        data = read(args.paddle / "results.json")
        assert [data[k] for k in ("points", "dreams_per_point", "dream_length")] == [193, 64, 28]
        rows = []
        for edit, entry in data["dreams"].items():
            with np.load(args.paddle / f"dream_{edit}.npz") as a:
                wait = a["wait"]
                median = np.median(wait[wait >= 0])
                assert median == entry["median_serve_frame"]
                np.testing.assert_allclose((wait < 0).mean(), entry["never"])
            rows.append(
                {
                    "edit": edit,
                    "median": median,
                    "start": entry["start"],
                    "miss_rate": entry["never"],
                }
            )
        write_csv(args.out / "paddle.csv", rows)
