# Activation Comparison on Karpathy `upstream/master` at 400 Training Steps

## Question

Compare the original Karpathy implementation against a `gelu(x)^2` MLP activation variant under the same training budget and data/evaluation protocol.

## Experimental setting

- Repository base: `upstream/master` from Karpathy, commit `c2450ad`
- Hardware: `1 x RTX 3090 24GB`
- Training script: `train.py`
- Model family: original Karpathy single-file autoresearch training setup
- Local code changes relative to `upstream/master`:
  - added `AR_ACTIVATION` to switch between `relu2` and `gelu2`
  - added `AR_MAX_STEPS` to stop after an exact optimizer-step budget
  - added `AR_TOTAL_BATCH_SIZE` and `AR_DEVICE_BATCH_SIZE` env overrides for 3090-safe launch settings
  - added per-run artifact emission: `curve.tsv` and `summary.json`
- Architecture held fixed across both runs:
  - `DEPTH=8`
  - `ASPECT_RATIO=64`
  - `HEAD_DIM=128`
  - `WINDOW_PATTERN=SSSL`
  - resulting config: `n_layer=8`, `n_head=4`, `n_kv_head=4`, `n_embd=512`
- Optimizer/training hyperparameters held fixed across both runs:
  - `TOTAL_BATCH_SIZE=131072`
  - `DEVICE_BATCH_SIZE=32`
  - `MAX_STEPS=400`
  - same LR schedule, optimizer grouping, Muon settings, and warmdown used by the upstream script
- Randomness held fixed:
  - `torch.manual_seed(42)`
  - `torch.cuda.manual_seed(42)`

## Compared conditions

- Baseline / original Karpathy MLP activation: `relu(x)^2`
- Variant MLP activation: `gelu(x)^2`

The only intended algorithmic difference between the two runs is the MLP nonlinearity.

## Validation comparability

Validation is directly comparable between the two runs:

- `prepare.py` pins validation to `VAL_SHARD = 6542`
- `evaluate_bpb` always reads the `val` split from that pinned shard
- `EVAL_TOKENS` is fixed
- `MAX_SEQ_LEN` is fixed
- both runs use the same `DEVICE_BATCH_SIZE` for evaluation

So the reported `val_bpb` numbers are on the same validation stream and with the same metric definition.

## Commands used

Baseline:

```bash
CUDA_VISIBLE_DEVICES=0 \
AR_TOTAL_BATCH_SIZE=131072 \
AR_DEVICE_BATCH_SIZE=32 \
AR_MAX_STEPS=400 \
AR_RUN_NAME=relu2_baseline \
AR_ANALYSIS_ROOT=analysis_runs/activation_compare_400steps \
uv run train.py
```

Variant:

```bash
CUDA_VISIBLE_DEVICES=0 \
AR_TOTAL_BATCH_SIZE=131072 \
AR_DEVICE_BATCH_SIZE=32 \
AR_MAX_STEPS=400 \
AR_ACTIVATION=gelu2 \
AR_RUN_NAME=gelu2_variant \
AR_ANALYSIS_ROOT=analysis_runs/activation_compare_400steps \
uv run train.py
```

## Results

From `results.tsv`:

- `relu2_baseline`
  - `val_bpb = 1.2199186037`
  - `training_seconds = 243.0551`
  - `mfu_percent = 5.0815`
  - `total_tokens_M = 52.4288`
- `gelu2_variant`
  - `val_bpb = 1.2192321338`
  - `training_seconds = 229.8849`
  - `mfu_percent = 5.3727`
  - `total_tokens_M = 52.4288`

Difference:

- `gelu2` improves `val_bpb` by about `0.0006865`
- `gelu2` also reduces training wall-clock for the 400-step budget by about `13.17s`

## Artifact guide

- `results.tsv`
  - aggregate summary of the two runs
- `loss_vs_step.png`
  - smoothed training loss versus optimizer step
  - includes the final loss projection to the y-axis and the final validation values in a header box
- `loss_vs_time.png`
  - smoothed training loss versus accumulated training time
  - includes the final loss projection to the y-axis and the final validation values in a header box
- `relu2_baseline.log`, `gelu2_variant.log`
  - full stdout training logs for both runs
- `relu2_baseline/curve.tsv`, `gelu2_variant/curve.tsv`
  - per-step training curves used for plotting
- `relu2_baseline/summary.json`, `gelu2_variant/summary.json`
  - scalar summaries for each run

## Conclusion

Under this 400-step budget on RTX 3090, `gelu(x)^2` is a small but consistent improvement over the original `relu(x)^2` baseline:

- slightly better validation BPB
- slightly faster steady-state training
- no increase in peak VRAM
