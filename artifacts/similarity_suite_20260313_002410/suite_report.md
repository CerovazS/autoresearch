# Similarity-Guided Weight Sharing Report

- Training budget per run: 180.0s
- Max wall-clock per run: 210.0s
- Untimed warmup steps per run: 10
- Planned experiments: 6
- Original `prepare.py` budget kept unchanged at 300s; this campaign uses a local override in `train.py`.
- Timed comparisons use `time.perf_counter()` after an untimed warmup and state reset.

## Baseline Findings
- Highest within-layer attention activation similarity: Q-K at layer 2 with CKA 0.8655 and weight cosine 0.0605.
- Strongest mlp_cfc cross-layer activation similarity: layers 5 and 6 with CKA 0.9175.
- Strongest mlp_cproj cross-layer activation similarity: layers 6 and 7 with CKA 0.6764.

## Experiment Table

| Experiment | Sharing | Val Loss | Steps | Tokens (M) | Training s | Timed wall s | Warmup s | Stop reason |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | none | 3.290640 | 2043 | 33.47 | 180.1 | 180.3 | 8.6 | training_budget |
| attn_k_from_q_l2 | attn_k_2<=attn_q_2 | 3.297185 | 2025 | 33.18 | 180.0 | 180.1 | 1.0 | training_budget |
| attn_v_from_q_l0 | attn_v_0<=attn_q_0 | 3.290873 | 2003 | 32.82 | 180.0 | 180.2 | 0.9 | training_budget |
| attn_v_from_k_l1 | attn_v_1<=attn_k_1 | 3.288317 | 1997 | 32.72 | 180.0 | 180.2 | 0.9 | training_budget |
| mlp_cfc_share_l5_to_l6 | mlp_cfc_6<=mlp_cfc_5 | 3.300269 | 1998 | 32.74 | 180.0 | 180.1 | 1.0 | training_budget |
| mlp_cproj_share_l6_to_l7 | mlp_cproj_7<=mlp_cproj_6 | 3.296900 | 1995 | 32.69 | 180.0 | 180.1 | 1.0 | training_budget |

## Summary

- Best run: `attn_v_from_k_l1` with val_loss 3.288317.
- Delta vs baseline: -0.002323 val_loss.
- Training curves are saved as `suite_loss_vs_step.png` and `suite_loss_vs_time.png` using timed seconds only.
- Baseline similarity diagnostics are saved in the baseline run directory.

## Additional Analysis: parity by step (RTX 3090 context)

- Throughput differs across runs despite same timed budget. Baseline is fastest at 11.3456 steps/s; sharing runs are slower by about -0.84% to -2.33%.
- Therefore comparisons at fixed seconds mix optimization quality with throughput effects; fixed-step views are needed.

| Run | Steps/s | Delta vs baseline |
| --- | ---: | ---: |
| baseline | 11.3456 | +0.00% |
| attn_k_from_q_l2 | 11.2498 | -0.84% |
| attn_v_from_q_l0 | 11.1247 | -1.95% |
| attn_v_from_k_l1 | 11.0918 | -2.24% |
| mlp_cfc_share_l5_to_l6 | 11.0982 | -2.18% |
| mlp_cproj_share_l6_to_l7 | 11.0818 | -2.33% |

### Smooth training loss at fixed step

Checkpoint values from `training_history.npz` (EMA smooth loss):

| Step | baseline | attn_k_from_q_l2 | attn_v_from_q_l0 | attn_v_from_k_l1 | mlp_cfc_share_l5_to_l6 | mlp_cproj_share_l6_to_l7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 4.002293 | 4.016374 | 3.995996 | 4.000888 | 3.998504 | 3.995774 |
| 1000 | 3.788009 | 3.797485 | 3.778044 | 3.779923 | 3.784112 | 3.779590 |
| 1500 | 3.561910 | 3.563931 | 3.544584 | 3.539858 | 3.548870 | 3.544626 |
| 1900 | 3.366287 | 3.370629 | 3.354877 | 3.351880 | 3.362130 | 3.356264 |
| 1994 (common max) | 3.358740 | 3.362725 | 3.354589 | 3.351314 | 3.363297 | 3.356872 |

At equal step, `attn_v_from_k_l1` is best late in training (1500+), while `attn_v_from_q_l0` and `mlp_cproj_share_l6_to_l7` are often competitive.

## Additional Analysis: parity by time (speedrun perspective)

### Smooth training loss at fixed training time

| Time (s) | baseline | attn_k_from_q_l2 | attn_v_from_q_l0 | attn_v_from_k_l1 | mlp_cfc_share_l5_to_l6 | mlp_cproj_share_l6_to_l7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 4.172451 | 4.177651 | 4.148235 | 4.146527 | 4.142394 | 4.134837 |
| 60 | 3.897695 | 3.948678 | 3.889001 | 3.903464 | 3.905180 | 3.910308 |
| 90 | 3.843840 | 3.780413 | 3.790893 | 3.792229 | 3.789197 | 3.798187 |
| 120 | 3.609923 | 3.639847 | 3.580976 | 3.604133 | 3.609049 | 3.597148 |
| 150 | 3.446341 | 3.452189 | 3.444582 | 3.464493 | 3.486362 | 3.442665 |
| 180 | 3.329692 | 3.339567 | 3.367916 | 3.357502 | 3.368364 | 3.355738 |

- Time-domain winner is not stable: early/mid can favor sharing variants, but by 180s baseline has the best EMA train loss.
- This differs from final validation ranking (best val is `attn_v_from_k_l1`), so train-loss-at-stop and val-loss are not perfectly aligned.

## Are improvements consistent across the full run?

- Not strictly. Rankings cross multiple times in both step and time domains.
- At fixed step, some improvements are persistent (`attn_v_from_k_l1` is repeatedly strong after ~1500 steps), but not uniformly dominant from start.
- At fixed time, gains are phase-dependent: some runs look better at 90-150s, then lose at 180s.
- Conclusion: improvements are partly structural but also sensitive to the chosen stop point.

## Should stopping be loss-target based instead of time-based?

- For **fair architecture comparison** under fixed compute budget, time-capped runs are still the right primary metric.
- For **speedrun-style analysis**, add a second axis: *time-to-target-loss* (and/or step-to-target-loss). This answers “who reaches quality X first?”.
- Recommended protocol: keep time-capped evaluation + add target thresholds (e.g. smooth train loss 3.36/3.34/3.32 and val checkpoints) to reduce stop-time artifacts.
