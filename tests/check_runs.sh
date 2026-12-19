#!/usr/bin/env bash
# Record exact argv arrays for all stages, then parse in one Python process.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
unset STEPS
export DX_ROOT="$tmp" DX_RUNS="$tmp/report" DX_PARSE_ONLY=1
export REAL_PYTHON="$(command -v python)" DX_ENV="$tmp/venv"
mkdir -p "$DX_ENV/bin"
cat > "$DX_ENV/bin/python" <<'WRAP'
#!/bin/bash
printf '%s\0' "$@" "" >> "$DX_ROOT/argv"
WRAP
chmod +x "$DX_ENV/bin/python"
PATH="$DX_ENV/bin:$PATH" bash scripts/run.sh all > "$tmp/commands.log" 2>&1 || { tail -40 "$tmp/commands.log"; exit 1; }
"$REAL_PYTHON" - <<'PY'
import csv, os, runpy, sys
from dx import common
from pathlib import Path
commands = (Path(os.environ["DX_ROOT"])/"argv").read_bytes().rstrip(b"\0").split(b"\0\0")
def validate(args):
    if sys.argv[0].endswith("/train_denoiser.py"):
        rec = pending.pop(args.tag)
        assert args.init == args.ckpt == "pretrained"
        for field in ["game","seed","feedback","ar_steps","mem","mem_shuffle","lr","framepack","ctx_noise_max"]:
            assert str(getattr(args,field)) == rec[field], (args.tag,field)
        assert (args.batch_size or 64 // (1 + args.ar_steps)) == int(rec["batch_size"])
        assert (22 if args.framepack else args.context or 4) == int(rec["context_len"])
        assert args.steps == int(rec["step"])
        if args.feedback == "mixed":
            assert args.mix_p == float(rec["mix_p"])
    if sys.argv[0].endswith("/train_control.py"):
        tag = args.arm + (f"_s{args.seed}" if args.seed else "")
        rec = pending.pop(tag)
        assert rec["stage"] == "controls" and args.ckpt == "pretrained"
        assert args.seed == int(rec["seed"]) and args.steps == int(rec["step"])
        assert args.batch == int(rec["batch_size"])
        if rec["game"] == "Boxing":
            assert args.pixels == 2 and args.edit_prob == 1
    raise SystemExit(0)

with open("data/training.csv") as stream:
    pending = {r["tag"]:r for r in csv.DictReader(stream)}
common.parsed = validate
for argv in commands:
    sys.argv = argv.decode().split("\0")
    assert sys.argv[0].startswith("scripts/")
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as exc:
        if exc.code != 0:
            raise
    else:
        raise AssertionError("missing parse-only exit for "+sys.argv[0])
assert not pending, pending
assert sum(c.startswith(b"scripts/train_denoiser.py") for c in commands) == 32
assert sum(c.startswith(b"scripts/train_control.py") for c in commands) == 15
print(f"Parsed {len(commands)} command lines including all 47 training runs")
PY
