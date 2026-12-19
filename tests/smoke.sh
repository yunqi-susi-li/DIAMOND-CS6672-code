#!/bin/bash
# End-to-end smoke test of the main training and evaluation scripts with tiny sizes and an UNTRAINED agent (no download needed).
# It checks plumbing only; the measurements have no scientific interpretation.
#   bash tests/smoke.sh            (about 45 min on 2 CPU cores; expected to take a few minutes on a GPU, not measured)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DX_RUNS="${DX_RUNS:-$PWD/runs}"
mkdir -p "$DX_RUNS"
DX_RUNS="$(mktemp -d "$DX_RUNS/_smoke.XXXXXXXX")"
export DX_RUNS
R="--ckpt random"
python scripts/01_collect.py --game Pong   --split train --steps 5000 --eps-mix 0.01:0.5,0.5:0.5 --num-envs 6 --seed 0 $R
python scripts/01_collect.py --game Pong   --split test  --steps 2500 --eps-mix 0.01:0.5,0.5:0.5 --num-envs 4 --seed 10000 $R
python scripts/01_collect.py --game Boxing --split train --steps 3000 --eps-mix 0.01:1 --num-envs 2 --seed 0 $R
python scripts/01_collect.py --game Boxing --split test  --steps 3000 --eps-mix 0.01:1 --num-envs 2 --seed 10000 $R
python scripts/02_validate_detectors.py --game Pong
python scripts/02_validate_detectors.py --game Boxing
python scripts/d1_10_probe_elapsed.py $R --ks 4,8,19
python scripts/train_denoiser.py --game Pong --tag s_tau  $R --mem tau  --steps 4 --batch-size 4 --eval-every 2 --save-every 2
python scripts/train_denoiser.py --game Pong --tag s_acre $R --mem acre --mem-shuffle --steps 4 --batch-size 4 --eval-every 2 --save-every 2
E="--dreams 2 --horizon 20 --offsets 0,6 --max-episodes 1 --batch 16"
python scripts/d1_20_eval_serve_timing.py --tag s_base $R $E
python scripts/d1_20_eval_serve_timing.py --tag s_tau  $R $E --denoiser-ckpt "$DX_RUNS/train/Pong/s_tau/ckpt_final.pt"
python scripts/d1_20_eval_serve_timing.py --tag s_tau_p4 $R $E --denoiser-ckpt "$DX_RUNS/train/Pong/s_tau/ckpt_final.pt" --shift 4 --offsets 6
python scripts/d1_20_eval_serve_timing.py --tag s_tau_dec $R $E --denoiser-ckpt "$DX_RUNS/train/Pong/s_tau/ckpt_final.pt" --decode ac --mem-init burn4
python scripts/d1_20_eval_serve_timing.py --tag s_acre_m2 $R $E --denoiser-ckpt "$DX_RUNS/train/Pong/s_acre/ckpt_final.pt" --shift -2 --offsets 6
python scripts/train_denoiser.py --game Boxing --tag s_sampled $R --feedback sampled --ar-steps 2 --steps 4 --batch-size 4 --eval-every 2 --save-every 2
D="--starts 4 --seeds 2 --horizon 24 --batch 4"
python scripts/d2_10_diagnose_persistence.py --tag s_pre $R $D --sampled-variants official,init_sigma --recon-sigmas train,5
python scripts/d2_10_diagnose_persistence.py --tag s_hard $R $D --starts-mode hard --modes sampled --sampled-variants official --actions policy
python scripts/d2_10_diagnose_persistence.py --tag s_sampled $R $D --modes gt,sampled --sampled-variants official --denoiser-ckpt "$DX_RUNS/train/Boxing/s_sampled/ckpt_final.pt"
I="--starts 8 --seeds 2 --batch 8 --alphas 1,0.55,0.25"
python scripts/d2_15_context_interventions.py --tag s_pre $R $I
python scripts/d2_15_context_interventions.py --tag s_sampled $R $I --variants official --denoiser-ckpt "$DX_RUNS/train/Boxing/s_sampled/ckpt_final.pt"
echo "Smoke test passed. Outputs in $DX_RUNS"
