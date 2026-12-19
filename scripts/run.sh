#!/usr/bin/env bash
# Run the 47 fine-tunes and their evaluations in dependency order.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${DX_ROOT:-$PWD/runs}"
[[ "$root" == /* ]] || root="$PWD/$root"
base="$root/base"
serve=scripts/d1_20_eval_serve_timing.py
box=scripts/d2_10_diagnose_persistence.py

stage() {
    export DX_RUNS="$root/$1"
    if [[ ${DX_PARSE_ONLY:-0} == 1 ]]; then return; fi
    mkdir -p "$DX_RUNS"
    if [[ "$1" != base ]]; then
        for dir in data detectors pretrained; do
            if [[ "$dir" == pretrained && ! -d "$base/$dir" ]]; then continue; fi
            [[ -d "$base/$dir" ]] || { echo "Missing $base/$dir. Run base first." >&2; exit 1; }
            if [[ ! -e "$DX_RUNS/$dir" ]]; then ln -s "$base/$dir" "$DX_RUNS/$dir"; fi
            [[ "$base/$dir" -ef "$DX_RUNS/$dir" ]] || { echo "Unexpected $dir directory" >&2; exit 1; }
        done
    fi
}

collect() {
    python scripts/01_collect.py --game "$1" --split train --steps 100000 --eps-mix "$2" --seed 0
    python scripts/01_collect.py --game "$1" --split test --steps 40000 --eps-mix "$2" --seed 10000
    python scripts/02_validate_detectors.py --game "$1"
}

pong_train() {
    local tag="$1" seed="$2"
    shift 2
    python scripts/train_denoiser.py --game Pong --tag "$tag" "$@" --feedback recon --ar-steps 1 --steps 20000 --seed "$seed"
    python "$serve" --tag "$tag" --denoiser-ckpt "$DX_RUNS/train/Pong/$tag/ckpt_final.pt"
}

boxing_train() {
    local tag="$1" seed="$2"
    shift 2
    python scripts/train_denoiser.py --game Boxing --tag "$tag" "$@" --steps 20000 --init pretrained --seed "$seed"
    python "$box" --tag "$tag" --denoiser-ckpt "$DX_RUNS/train/Boxing/$tag/ckpt_final.pt" --modes gt,sampled --sampled-variants official
}

policy_eval() {
    python "$box" --tag "${1}__policy" --denoiser-ckpt "$2/train/Boxing/$1/ckpt_final.pt" --modes sampled --sampled-variants official --actions policy
}

base_runs() {
    stage base
    collect Pong 0.01:0.5,0.5:0.5
    python "$serve" --tag pretrained
    python scripts/d1_10_probe_elapsed.py --ks 4
    pong_train ft_none 0 --mem none
    for mem in tau acre ac re; do
        tag="mem_$mem"
        pong_train "$tag" 0 --mem "$mem"
        ck="$base/train/Pong/$tag/ckpt_final.pt"
        for shift_by in -4 -2 2 4; do
            python "$serve" --tag "${tag}__shift$shift_by" --denoiser-ckpt "$ck" --shift "$shift_by" --offsets 6
        done
        if [[ "$mem" == tau ]]; then
            for src in ac re acre; do
                python "$serve" --tag "mem_tau__dec_$src" --denoiser-ckpt "$ck" --decode "$src"
                python "$serve" --tag "mem_tau__dec_${src}_burn4" --denoiser-ckpt "$ck" --decode "$src" --mem-init burn4
            done
        else
            python "$serve" --tag "${tag}__burn4" --denoiser-ckpt "$ck" --mem-init burn4
        fi
    done
    pong_train mem_acre_shuf 0 --mem acre --mem-shuffle
    collect Boxing 0.01:0.7,0.25:0.3
    python "$box" --tag pretrained --modes gt,recon,sampled --sampled-variants official --recon-sigmas train
    boxing_train tf_k1 0 --feedback none --ar-steps 1
    for k in 1 3 7; do
        for mode in recon sampled; do boxing_train "${mode}_k$k" 0 --feedback "$mode" --ar-steps "$k"; done
    done
}

followup_runs() {
    stage followup
    ck="$base/train/Pong/mem_re/ckpt_final.pt"
    python scripts/d1_30_dream_state_probe.py --tag mem_re --denoiser-ckpt "$ck" \
        --decoder "$base/d1/probe/clock_re.pt" --check-against "$base/d1/serve/mem_re/arrays.npz"
    for k in 4 8 16 32 64; do
        python "$serve" --tag "mem_re__burn$k" --denoiser-ckpt "$ck" --mem-init "burn$k"
    done
    python scripts/d1_10_probe_elapsed.py --ks 4,8,12,16,19,24,32,64
    for seed in 1 2; do
        pong_train "ft_none_s$seed" "$seed" --mem none
        pong_train "mem_re_s$seed" "$seed" --mem re
        python "$serve" --tag "mem_re_s${seed}__burn4" --denoiser-ckpt "$DX_RUNS/train/Pong/mem_re_s$seed/ckpt_final.pt" --mem-init burn4
    done
    python "$box" --tag pretrained__steps --modes gt,sampled --sampled-variants n1,official,n10
    python "$box" --tag pretrained__policy --modes gt,sampled --sampled-variants official --actions policy
    boxing_train tf_noise35_k1 0 --feedback none --ar-steps 1 --ctx-noise-max 0.35
    for k in 1 3; do boxing_train "mix50_k$k" 0 --feedback mixed --mix-p 0.5 --ar-steps "$k"; done
}

context_runs() {
    stage context
    for k in 8 16 32; do pong_train "ctx$k" 0 --context "$k"; done
    pong_train framepack 0 --framepack
}

repeat_runs() {
    stage report
    for seed in 1 2; do
        pong_train "ctx32_s$seed" "$seed" --context 32
        pong_train "framepack_s$seed" "$seed" --framepack
        boxing_train "tf_k1_s$seed" "$seed" --feedback none --ar-steps 1 --ctx-noise-max 0.0
        boxing_train "tf_noise35_k1_s$seed" "$seed" --feedback none --ar-steps 1 --ctx-noise-max 0.35
        policy_eval "tf_k1_s$seed" "$DX_RUNS"
        policy_eval "tf_noise35_k1_s$seed" "$DX_RUNS"
    done
    for tag in tf_k1 recon_k1 recon_k3 recon_k7 sampled_k1 sampled_k3 sampled_k7; do policy_eval "$tag" "$base"; done
    for tag in tf_noise35_k1 mix50_k1 mix50_k3; do policy_eval "$tag" "$root/followup"; done
    intervention=scripts/d2_15_context_interventions.py
    python "$intervention" --tag pretrained --variants official
    python "$intervention" --tag tf_k1 --denoiser-ckpt "$base/train/Boxing/tf_k1/ckpt_final.pt" --variants official
    python "$intervention" --tag tf_noise35_k1 --denoiser-ckpt "$root/followup/train/Boxing/tf_noise35_k1/ckpt_final.pt" --variants official
}

evaluate() {
    local path="$DX_RUNS/$1"
    shift
    python "$@"
    if [[ ${DX_PARSE_ONLY:-0} != 1 ]]; then
        [[ -s "$path/results.json" && -s "$path/arrays.npz" ]]
        touch "$path/.done"
    fi
}

control_runs() {
    stage controls
    export DX_CONTROL_REFERENCE="$root/control-reference"
    if [[ ${DX_PARSE_ONLY:-0} != 1 ]]; then python scripts/control_reference.py "$root"; fi
    for seed in 0 1 2; do
        suffix=""
        if [[ "$seed" != 0 ]]; then suffix="_s$seed"; fi
        trainargs=(--seed "$seed" --steps 20000 --interval 1000 --batch 32)
        for arm in ctx32_a4 ctx32_mask4; do
            tag="$arm$suffix"
            python scripts/train_control.py --arm "$arm" "${trainargs[@]}"
            evaluate "d1/serve/$tag" "$serve" --tag "$tag" --denoiser-ckpt "$DX_RUNS/train/Pong/$tag/ckpt_final.pt" \
                --offsets 0,6,12 --seed 0 --dreams 16 --horizon 40 --batch 1024
        done
        for arm in clean aligned mismatch; do
            tag="$arm$suffix"
            ck="$DX_RUNS/train/Boxing/$tag/ckpt_final.pt"
            python scripts/train_control.py --arm "$arm" --seed "$seed" --pixels 2 --edit-prob 1 --steps 20000 --interval 1000 --batch 32
            evaluate "d2/response/$tag" scripts/boxing_response.py --tag "$tag" --denoiser-ckpt "$ck" \
                --seed 0 --pixels 2 --starts 512 --draws 4 --batch 128
            settings=(--starts 256 --seeds 4 --horizon 200 --batch 256)
            evaluate "d2/diag/$tag" "$box" --tag "$tag" --denoiser-ckpt "$ck" \
                --seed 0 --modes gt,sampled --sampled-variants official --actions replay "${settings[@]}"
            evaluate "d2/diag/${tag}__policy" "$box" --tag "${tag}__policy" --denoiser-ckpt "$ck" \
                --seed 0 --modes sampled --sampled-variants official --actions policy "${settings[@]}"
        done
    done
    if [[ ${DX_PARSE_ONLY:-0} != 1 ]]; then python scripts/compare_controls.py; fi
}

case "${1:-}" in
    all) base_runs; followup_runs; context_runs; repeat_runs; control_runs ;;
    base) base_runs ;;
    followup) followup_runs ;;
    context) context_runs ;;
    repeat) repeat_runs ;;
    controls) control_runs ;;
    *) echo "Usage: bash scripts/run.sh {base|followup|context|repeat|controls|all}" >&2; exit 2 ;;
esac
