# Numeric evidence

All paths below are relative to this directory. Run `python3 tests/verify_results.py` from the repository root. The verifier checks 65 rows in 10 metric groups against the frozen [reference values](expected_metrics.json). The order of the metrics follows [the calculations](../tests/verify_results.py). The verifier also checks missed serves, detector sensitivity, intervention medians and paired outcomes.

| File | Contents |
|---|---|
| [training.csv](training.csv) | One row per optimization run. Hyperparameters come from evaluation checkpoint metadata. Initial, final and median of the last five one-step losses come from training logs. Empty mix probabilities indicate non-mixed runs. |
| [episodes.csv](episodes.csv) | Episode counts by action-replacement regime and total recorded agent steps. |
| [events.npz](events.npz) | NumPy archive of 350 numeric arrays. No pickled objects, RGB recordings, actions or model parameters. |
| [interventions.csv](interventions.csv) | 3 models × 19 conditions × 2 measured fighters. Includes the unedited fighter. Each row gives a relative strength median, interval and raw count below the one-frame threshold. |
| [diagnostics.json](diagnostics.json) | Detector summaries, probe metadata, RE burn-in readouts and seed-0 clock diagnostics. Undefined statistics are JSON null. |
| [positions.csv](positions.csv) | Original checkpoint median position errors at step 15 in 64 × 64 pixels where centroids are defined. |
| [paddle.csv](paddle.csv) | Earlier selected-point intervention. Median of observed return steps, initial offset and proportion of missing returns. |

## Array conventions

* `off{offset}_{tag}` holds Pong first-return delays relative to the scoring transition. Rows are pauses and columns are 16 draws. A negative value is a miss. The aligned vectors `off{offset}_delay_true`, `off{offset}_eps` and `off{offset}_cue_lag` identify the recorded delay, action-replacement probability and paddle cue timing. The exporter checks their equality across models. New arrays include episode and score-step IDs. The earlier keys are aligned by the deterministic evaluation loop and common delay and play-regime labels. The new IDs should not be treated as independently logged IDs for those older runs.
* `parameters_{tag}` gives a Pong denoiser parameter count. `mae_{source}__{probe}` contains individual absolute step errors before taking the mean.
* `box_{tag}_{mode}` stores first sustained absence in shape (256, 4, 2) for start, noise draw and fighter (white, black). A positive value is the 1-based onset step. Zero means no qualifying event. `start_ep` and `start_t` identify the held-out starts. A `__policy` tag suffix changes action selection after the first generated frame. `sensitivity_*` changes the detector threshold or duration.
* `weak_{tag}` contains packed single-frame weakness flags for the six TF or noisy TF checkpoints under both protocols. Unpack along axis 2 to recover shape (256, 4, 200, 2). The post hoc analysis uses the opponent under replay. The first weak frame must be at step 198 or earlier to observe two more predictions. The denominator for immediate persistence includes only first dips. Later dips are ignored for this calculation.
* `ratio_{tag}_{condition}` has shape (512, 4, 2). Each element is the output strength divided by real next-frame strength for a one-step context edit. The original code stored arrays at float16 after computing summaries at float32. The verifier allows 0.001 absolute error for these medians. Below-threshold counts come from the stored full-precision fractions. `edit_start_ep` and `edit_start_t` identify starts.
* A run tag with no training suffix uses seed 0 for a fine-tune. Suffixes `_s1` and `_s2` denote additional seeds. `pretrained` denotes the original released checkpoint. Shifted, decoded, burn-in and policy evaluations reuse a checkpoint.

## Uncertainty

Sample SDs divide by n−1. Repeated training seeds receive equal weight. The seed-0 replay comparison resamples the 28 source episodes 10,000 times with NumPy's default random generator initialized at 6672. It keeps all starts and four draws from a selected episode together and divides by the number of sampled continuations. This paired interval is conditional on the two fixed models. The historical plots also used start-level bootstrap intervals. Neither interval quantifies variation over retraining.

## Added controls

* `ctx32_a4` retains the pretrained four-action path with 32 visual frames. Compare it with `ft_none`. `ctx32_mask4` zeros 28 action vectors in the reinitialized 32-action architecture. Compare it with `ctx32`. The two short-action controls use different input representations.
* `ctrl_{arm}{seed}_{mode}` stores onset per fighter using the same convention as `box_*`. Modes are `replay`, `policy` and `gt`. Arms are `clean`, `aligned` and `mismatch`. The fresh `clean` controls and previous `tf_k1` series have separate run identities.
* `response.npz` contains 512 context IDs, one two-pixel displacement per ID in row/column order and four paired noise draws per ID. The predicted black centroids have shape (2048, 2, 2), with original and shifted input on axis 1. Visibility requires strength at least 8.08. The response projects the predicted change onto the edit and divides by four. For each seed take the median among jointly detected predictions, then average the three medians.
* `directions.csv` separates the shift response by edit direction. `sensitivity.csv` changes both detector cutoffs together or requires five consecutive weak outputs.
* `per_seed.csv`, `paired.csv` and `aggregate.csv` summarize the new jobs and relevant reference runs. `controls_checks.json` contains six Pong digests. `checkpoints.csv` covers all 15 new runs. `weights.sha256.json` identifies the starting files.
