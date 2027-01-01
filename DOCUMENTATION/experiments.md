# Experiments (Design)

AtlasLLM experiment system - configuration-driven, reproducible comparisons.

> **Status: INITIAL RESULTS.** The comparison workflow below is the design; the
> experiment-grid configs (`configs/experiments/`) are not built yet. What IS
> measured today: one real overfit study (WikiText-2 vs WikiText-103, same model)
> with real numbers below - a concrete "what not to do" versus "healthy" pair.
> `scripts/evaluation.py` now emits these metrics for any checkpoint.

## For a beginner

A language model has many design dials: how many layers, how wide, how long a context, which word-prediction strategy. The experiment system lets you turn one dial at a time and measure the effect, so you learn *why* a model behaves the way it does instead of guessing.

The rule of the game: change one thing, run the identical training recipe, compare the identical metrics. If layer count 6 beats layer count 4 on the same data, that is evidence. If you changed two things at once, you know nothing.

Anything below this line is the technical design. See [index.md](index.md) for the project overview.

## Overview

Every experiment is defined by a YAML configuration. No source code changes between experiments.

```text
configs/
├── debug.yaml              # Minimal debug config
├── small.yaml              # Canonical small model
├── medium.yaml             # Larger model
└── experiments/            # Planned:
    ├── depth.yaml          # Varying number of layers
    ├── width.yaml          # Varying hidden dimension
    ├── context.yaml        # Varying sequence length
    ├── heads.yaml          # Varying attention heads
    ├── positional.yaml     # Varying positional encoding
    └── activation.yaml     # Varying activation function
```

## Architecture A/B ladder (design)

Five configs in `configs/experiments/` test the four architecture switches
(see [architecture.md](architecture.md#architecture-switches-ab-experiments)).
Each step adds exactly one change to the step before it, so each comparison is
a one-change A/B; the ladder form is needed because tied embeddings only work
with scaled init.

| Config | Change vs previous step | Params (measured) |
|--------|-------------------------|-------------------|
| `ab0_baseline` | none: AtlasBase-v2 architecture | 47,993,856 |
| `ab1_init_decay` | `init: scaled` + `weight_decay_scope: matrices` | 47,993,856 |
| `ab2_tied` | `tie_embeddings: true` | 39,801,856 |
| `ab3_rope` | `positional: rope` | 39,670,784 |
| `ab4_swiglu` | `ffn: swiglu`, `d_ff: 2048 -> 1365` | 39,665,664 |

Held fixed: the AtlasBase corpus and 16k tokenizer, seed 42 (same data order
via `EpochSampler`), batch 8 x 256, LR 2e-4 with 1k warmup and cosine to zero
over 20k steps (41M tokens), validation every 1k steps on 200 batches.

**Budget estimate (not measured for the variants):** at the measured 225 ms
per step for the 48M model, each run is about 75 minutes plus validation, so
the ladder is roughly 6.5 hours of GPU time.

```bash
python -m training.train --config configs/experiments/ab0_baseline.yaml
# after an interruption, continue the same run:
python -m training.train --config configs/experiments/ab0_baseline.yaml --resume auto
```

**Reading the result:** compare `val_loss` at equal steps in each run's
`metrics.jsonl`. A step is kept if it lowers val loss at 20k beyond run-to-run
noise; if a step loses, later steps are re-based on the best earlier config.
At 41M tokens these runs rank changes, they do not predict final quality.
Record every result here, including losses. Results:
[Architecture A/B ladder (2026-12-27/28)](#architecture-ab-ladder-2026-12-2728).

## Experiment Categories

Changing a single dimension while keeping everything else constant.

### Depth

| Config | n_layers | Everything else |
|--------|----------|-----------------|
| depth_2 | 2 | same as small |
| depth_4 | 4 | same as small |
| depth_6 | 6 | same as small (== small.yaml) |
| depth_8 | 8 | same as small |

**Hypothesis:** Deeper models capture more complex patterns but are harder to train and slower.

**Measure:** validation loss, parameter count, training speed.

### Width

| Config | d_model | n_heads | Everything else |
|--------|---------|---------|-----------------|
| width_128 | 128 | 4 | same as small |
| width_256 | 256 | 8 | same as small (== small.yaml) |
| width_384 | 384 | 8 | same as small |
| width_512 | 512 | 8 | same as small |

**Hypothesis:** Wider models have more capacity but diminishing returns at small scale.

### Context Length

| Config | context_length | batch_size | tokens/step |
|--------|---------------|------------|-------------|
| ctx_128 | 128 | 16 | 2048 |
| ctx_256 | 256 | 8 | 2048 |
| ctx_512 | 512 | 4 | 2048 |

**Hypothesis:** Longer context improves coherence but increases VRAM and slows training.

> Note: batch_size is chosen to keep tokens/step (batch × context) constant, so
> the comparison isolates context length rather than total compute per step.

### Attention Heads

| Config | n_heads | head_dim |
|--------|---------|----------|
| heads_4 | 4 | 64 |
| heads_8 | 8 | 32 |
| heads_16 | 16 | 16 |

**Hypothesis:** More heads allow attending to different relationship types.

### Positional Encoding

Selected by `model.positional` (`learned` | `rope`); see the A/B ladder above.

| Config | Type |
|--------|------|
| pos_learned | Learned embeddings (current) |
| pos_rope | Rotary Position Embeddings (`positional: rope`) |

**Hypothesis:** RoPE generalizes better to longer sequences than learned embeddings.

### Activation

Selected by `model.ffn` (`gelu` | `swiglu`); see the A/B ladder above.

| Config | Activation |
|--------|-----------|
| act_gelu | GELU (current) |
| act_swiglu | SwiGLU (`ffn: swiglu`) |

**Hypothesis:** SwiGLU improves performance with similar parameter count.

## Running Experiments

```bash
# Run a single experiment
python -m training.train --config configs/experiments/depth_4.yaml

# Run all depth experiments
for f in configs/experiments/depth_*.yaml; do
    python -m training.train --config "$f"
done
```

Each run writes to its own `checkpoints/run_<timestamp>/` directory.

## Experiment Tracking

Each experiment produces:

```text
checkpoints/run_<timestamp>/
├── last.pt
├── best.pt
├── config.yaml
├── metrics.jsonl
└── reproducibility.json
```

The `config.yaml` and `reproducibility.json` make each run self-describing (seed, versions, hyperparameters). See [training.md](training.md).

## Comparing Results

The overfit study is the first controlled (same-model, different-corpus) comparison:

| Run | Data | Train Tokens | Final Train Loss | Best Val Loss | Memo. Gap (val-train) | Val Perplexity |
|-----|------|-------------|------------------|---------------|----------------------|----------------|
| `run_20260827-231105/last.pt` | WikiText-2 | 2.1M | 3.68 | 7.49 @ 100k | +3.8 nats | exp(7.49) ≈ 1787 |
| `run_20260905-215250/last.pt` | WikiText-103 | 108M | 5.18 | 5.16 @ 100k | -0.02 nats | exp(5.16) ≈ 174 |
| `tinystories/run_20260912-192907/last.pt` | AtlasTiny | 22.9M | 5.80 | 5.93 @ 8k | +0.00 nats | exp(5.93) ≈ 380 |
| `tinystories-overfit/run_20260912-194102/last.pt` | AtlasTiny slice (300k) | 300k | 0.25 | 13.80 @ 5k | +13.55 nats | exp(13.80) ≈ 0.99M |
| `atlasbase/run_20260912-232905/last.pt` | AtlasBase-v1 (FineWeb-Edu) | 186M | 5.62 | 5.4174 @ 94k | +0.02 nats | exp(5.4174) ≈ 225 |
| `atlasbase_v2/run_20260915-201403/best.pt` | AtlasBase-v2 (FineWeb-Edu) | 186M | 4.83 | 4.8282 @ 94.9k | +0.04 nats | exp(4.8282) ≈ 125 |

The gap metric is measured by `scripts/evaluation.py`: held-out loss minus train
loss on matching passages. WikiText-2 ran ~97 epochs and memorized (gap +3.8);
WikiText-103 ran ~1.9 epochs and generalizes (gap ~0, test ppl 165). Same model
and schedule in both runs - the corpus size is the only change. See
[training.md](training.md) and the run metrics for the full curves.

The last two rows are the AtlasTiny data-pipeline milestone (2026-09-12). The
AtlasTiny full run trained the small model for 8k steps (~1.4 epochs) on the new
tokenized corpus and generalizes (gap ~0, coherent TinyStories-style generation).
The slice run is the AGENTS rule-24 gate: dropout off, lr 1e-3, 5k steps over a
300k-token slice (~68 epochs) -> train loss collapses 9.856 -> 0.247 with a
+13.55 nats memorization gap, proving the dataset->tokenizer->model->loss->
optimizer->backward path before any pretraining proceeds.

The final row is the AtlasBase-v1 pretraining milestone (2026-09-12): the first
real pretraining corpus (Base tier, single-source FineWeb-Edu, see data/README).
The proven 13M small model ran 95k steps (~1.06 epochs, 186M train tokens, loss
9.854 -> 5.62). Val loss descended monotonically to 5.4174 at step 94k and the memorization gap is +0.02 nats - the model generalizes, not
memorizes. Higher entropy than WikiText-103, so ppl 225 > the old 174 is not a
regression; the Archive is a different, noisier web domain. Generation at 13M
params is structurally fluent but not yet knowledgeable. Run split by one power
cut at step 82k; resumed from best.pt via --resume with exact continuation.

The last row is the AtlasBase-v2 capacity experiment (2026-09-13): a 48M model
(D=512, L=10, d_ff=2048) trained on the *same* 186M-token AtlasBase corpus and
16k tokenizer, so the only change vs AtlasBase-v1 is scale (13M -> 48M, a 3.7x
capacity step, LR 3e-4 -> 2e-4). This was prompted by sampling-sweep + scorecard
diagnostics (scripts/sampling_sweep.py and the harness scorecard suite,
reports/data/AtlasBase-v1/): repetition in the 13M base LM was a temperature
artifact with no
sweet spot - low T loops, high T drifts into invented words - so derailment was
diagnosed as model capacity, not sampling. Result: val ppl 225 -> 125 (-44%),
loss 5.4174 -> 4.8282. 95k steps survived five power cuts (last.pt/best.pt resume
chain); the final cut at step 94 999 left both checkpoints intact. Generation is
now fluent, structured, real-word prose (no invented-word gibberish) but remains
factually empty/confidently wrong - consistent with the 186M tokens / 48M params
(~3.9 tok/param) data limit, so the follow-on is more tokens (multi-epoch and/or
the full FineWeb-Edu mixture), not further capacity. Seeded eval metrics
understate real-world derailment: an unseeded manual chat still produced a hard
repetition loop at T=0.8 while the seeded scorecard showed rep ~0.01-0.05.

> **Correction (2026-12-25):** a resume bug (fixed, see
> [training.md](training.md)) restarted the data order at every power cut. v2
> saw roughly 41% of the corpus (~77M unique tokens, ~1.6 tok/param), v1 roughly
> 90%, so "the only change vs v1 is scale" does not hold: v2 also saw less, and
> more repeated, data. The v1/v2 numbers above are measured and stay as
> recorded; their interpretation is confounded. The memorization gap is
> diluted too: `scripts/evaluation.py` reads the first train windows in file
> order, and most of those were never trained on in v2.

Measured with:

```bash
python -m scripts.evaluation --checkpoint checkpoints/wikitext103/run_20260905-215250/last.pt --config configs/wikitext103.yaml
```

Perplexity = `exp(val_loss)`. This table must only ever contain measured values from real runs (see [AGENTS.md](../AGENTS.md) rule 48).

### Architecture A/B ladder (2026-12-27/28)

Hypothesis: each of four standard changes lowers val loss at equal compute.
Each rung adds one change to the previous rung. All rungs use the 48M AtlasBase-v2
shape on AtlasBase-v1 data, ctx 256, batch 8, 20k steps, seed 42, GTX 1070.

| Run | Change | Best val loss | Delta | Median tok/s |
|-----|--------|---------------|-------|--------------|
| `ab0_baseline` | - | 5.7517 | - | 10048 |
| `ab1_init_decay` | scaled residual init, decay on matrices only | 5.4766 | -0.275 | 9613 |
| `ab2_tied` | + tied input/output embeddings (-8.2M params) | 5.4507 | -0.026 | 9437 |
| `ab3_rope` | + RoPE | 5.1549 | -0.296 | 9715 |
| `ab4_swiglu` | + SwiGLU | 5.1697 | +0.015 | 9386 |

Seed-noise check (seed 43, everything else unchanged): `ab1` 5.4908, `ab2` 5.4717.
Seed-to-seed spread is ~0.015-0.02. Tying helped in both seeds (-0.026, -0.019).

Interpretation: init+decay and RoPE are real gains (~15x the noise). Tying is a
small but consistent gain and saves 17% of the parameters. SwiGLU is within noise
at this scale and budget and is ~3% slower. `ab2` (seed 42) had one grad-norm spike
(179 at step 300, train loss 11.4) and recovered; no other run spiked.
Chosen architecture: the `ab3_rope` config.

Context probe (`ab3_rope` config, 35 training steps per point, peak reserved VRAM):
ctx 512 at batch 8 used 4.8 GB at 9623 tok/s, about the same speed as ctx 256;
ctx 512 at batch 12 used 6.8 GB at 9992 tok/s. ctx 1024 at batch 4 used 6.2 GB at
7533 tok/s (-22%).

### Learning-rate check for v3 (2026-12-28)

Hypothesis: the v3 run (ab3 architecture at ctx 512) wants a higher peak LR
than the 2e-4 used so far. Each run: AtlasBase-v1 data and tokenizer, ctx 512,
batch 8, 5k steps, 500 warmup, cosine, seed 42. Val loss:

| LR | 1k | 2k | 3k | 4k (best) | Max grad norm after step 0 |
|----|----|----|----|-----------|----------------------------|
| 2e-4 | 7.011 | 6.335 | 6.018 | 5.860 | 1.46 |
| 2.8e-4 | 6.922 | 6.231 | 5.899 | 5.728 | 1.31 |
| 4e-4 | 6.884 | 6.159 | 5.793 | 5.588 | 1.30 |
| 6e-4 | 6.865 | 6.101 | 5.630 | **5.379** | 1.18 |
| 1e-3 | 6.928 | 6.343 | 5.951 | 5.655 | 56.7 (step 100, train loss 11.6) |

Interpretation: the optimum is between 6e-4 and 1e-3. 1e-3 trails 6e-4 at
every eval and has the only grad spike. A short cosine run favours higher LRs,
and v3 holds its peak for ~200k steps under WSD, so v3 uses 6e-4.

## Experiment Integrity

Rules:

1. **Never modify results manually** - Metrics are generated by code
2. **Record failed experiments** - Don't cherry-pick only successes
3. **Document hypothesis** - What were you testing?
4. **Document interpretation** - What did the results mean?
5. **Reproducible** - Same config + same seed = same results

## Implementation checklist

- [ ] Create `configs/experiments/` variants (depth, width, context, heads)
- [x] Add positional-encoding config switch (`positional: rope`; sinusoidal not planned)
- [x] Add activation config switch (`ffn: swiglu`)
- [x] Architecture A/B ladder configs (`configs/experiments/ab*.yaml`)
- [x] Run the A/B ladder and record results
- [x] Implement `scripts/evaluation.py` (perplexity + memorization + generation) - done, see Comparing Results

## Related documentation

- [index.md](index.md) - documentation entry point
- [harness.md](harness.md) - behavioral comparison across model versions
- [hardware.md](hardware.md) - what the GTX 1070 allows before these experiments
- [training.md](training.md) - what each experiment records for reproducibility
- [CONTEXT.md](../CONTEXT.md) - original experiment requirements (sections 63-64)