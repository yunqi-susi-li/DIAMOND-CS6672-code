# Event timing and object persistence in DIAMOND

Yunqi (Susi) Li · Cornell University · CS 6672

**Pong.** Does a longer visual history improve serve timing when the action history stays fixed? With four actions, extending the context from four to 32 frames raised the on-time rate from **55.0% to 69.5%**. Adding the reward/termination LSTM state to four frames reached **64.4%**. A serve counts as on time when the ball returns 16 or 17 agent steps after a point.

**Boxing.** What happens when the training target disagrees with the input? I shifted the opponent by two pixels in eligible training segments. With recorded actions, **54.8%** of rollouts lost a fighter when the targets moved with the input, versus **99.9%** when the targets stayed fixed. The clean control scored **72.3%**. A disappearance requires three consecutive weak detections of the same fighter within 200 steps.

These percentages are means across three training seeds. [Per-seed results](data/per_seed.csv) and the [47-run training record](data/training.csv) also identify the individual configurations. Some exploratory comparisons use one seed.

## Verify the results

From the repository root, with Python 3.11 and NumPy, run

```bash
python -m pip install numpy==1.26.4
python tests/verify_results.py
```

The [verifier](tests/verify_results.py) checks 65 rows across 10 metric groups using [saved outcomes](data/README.md). It needs no GPU, model weights or Atari installation. Raw recordings and weights are excluded.

## Read the code

| Experiment | Implementation | Evaluation |
|---|---|---|
| Pong memory and elapsed time | [Recurrent conditioning](dx/memcond.py), [state extraction](dx/states.py) | [Probes](scripts/d1_10_probe_elapsed.py), [serve timing](scripts/d1_20_eval_serve_timing.py) |
| Pong image and action history | [Context variants](dx/ctxcond.py), [matched training](scripts/train_control.py) | [Serve outcomes](data/pong_outcomes.csv) |
| Boxing feedback and context noise | [Training loss](dx/train.py), [sampling](dx/sampling.py) | [Persistence](scripts/d2_10_diagnose_persistence.py), [interventions](scripts/d2_15_context_interventions.py) |
| Boxing target alignment | [Paired shifts](dx/alignment.py), [matched training](scripts/train_control.py) | [Response test](scripts/boxing_response.py), [paired comparisons](scripts/compare_controls.py) |

## Run the experiments

Install PyTorch for your hardware in a Python 3.11 environment. The experiments import the [upstream DIAMOND code](NOTICE.md) at the revision below. Pong and Boxing also require access to the Atari games through ALE.

```bash
git clone https://github.com/eloialonso/diamond.git third_party/diamond
git -C third_party/diamond checkout 5bcd1599755b4f2fae8e5e079e02f0728e174965
python -m pip install -r requirements.txt
python tests/test_controls.py
python tests/test_context.py
python tests/test_equivalence.py
bash tests/check_runs.sh
```

The last command checks all 47 training configurations without launching training. For a full GPU rerun, use an empty output directory. The five stages run in order and write to `runs/` by default.

```bash
export DX_ROOT="$PWD/runs"
DX_RUNS="$DX_ROOT/base" python scripts/00_download_pretrained.py --games Pong Boxing
bash scripts/run.sh all
```

The [run script](scripts/run.sh) also accepts individual stages in order, `base`, `followup`, `context`, `repeat` and `controls`. The final stage checks matched event IDs before comparing the controls. Fresh data collection and hardware differences can change the results.
