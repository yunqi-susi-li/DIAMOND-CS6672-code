"""Freeze the input manifest and paired Pong baselines for a new controls run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare(root):
    base = root / "base"
    manifest = {}
    for game in ("Pong", "Boxing"):
        for split in ("train", "test"):
            directory = base / "data" / game / split
            paths = sorted(directory.glob("ep_*.npz"))
            if not paths:
                raise FileNotFoundError(f"No episodes in {directory}")
            for path in paths:
                manifest[str(path.relative_to(base))] = hashlib.sha256(path.read_bytes()).hexdigest()
    detector = "detectors/Boxing.json"
    manifest[detector] = hashlib.sha256((base / detector).read_bytes()).hexdigest()

    arrays = {}
    for arm, first, later in (("ft_none", "base", "followup"), ("ctx32", "context", "report")):
        for seed in range(3):
            tag = arm + (f"_s{seed}" if seed else "")
            path = root / (later if seed else first) / "d1" / "serve" / tag / "arrays.npz"
            with np.load(path) as z:
                for prefix in ("off0_", "off6_", "off12_"):
                    for name in ("episode", "score_step", "delay_true", "eps", "cue_lag"):
                        key = prefix + name
                        value = z[key]
                        np.testing.assert_array_equal(arrays.setdefault(key, value), value, err_msg=tag)
                    draws = z[prefix + "delay_dream"]
                    if draws.shape != (len(arrays[prefix + "delay_true"]), 16):
                        raise ValueError(f"Expected 16 rollouts per event for {tag} at {prefix}")
                    arrays[prefix + tag] = draws

    dest = root / "control-reference"
    dest.mkdir(exist_ok=True)
    hashes, results = dest / "data.json", dest / "pong.npz"
    if hashes.exists() or results.exists():
        if json.loads(hashes.read_text()) != manifest:
            raise ValueError("Source files changed. Start a new run in an empty DX_ROOT.")
        with np.load(results) as previous:
            if set(previous.files) != set(arrays):
                raise ValueError("Unexpected baseline keys. Use a new DX_ROOT.")
            for key, value in arrays.items():
                np.testing.assert_array_equal(previous[key], value, err_msg=key)
    else:
        hashes.write_text(json.dumps(manifest, indent=2) + "\n")
        np.savez_compressed(results, **arrays)
    print(f"Verified {len(manifest)-1} recordings, one detector and six baseline evaluations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root.resolve())
