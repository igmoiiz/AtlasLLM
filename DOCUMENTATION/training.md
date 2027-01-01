# Training Pipeline

AtlasLLM training system - from data loading to checkpointing.

## For a beginner

Training teaches the model by example. For every token in the training text, the model guesses what comes next, and the loss function measures how wrong that guess was. The optimizer then nudges the model's internal numbers in the direction that would have made the guess better. Repeating this millions of times across billions of tokens is what produces a language model.

Key ideas:

- **Loss** - one number that says how bad today's predictions were. It starts near a floor (for a 16k vocabulary, uniform guessing gives loss about 9.68) and drops as the model learns.
- **Learning rate** - how large each correction step is. The run warms up slowly, then holds or decays (cosine or WSD schedule), so early steps don't overshoot and later steps settle cleanly.
- **Checkpointing** - a snapshot of the model, optimizer, and schedule so training can be paused, resumed, or interrupted without losing work. The trainer writes atomic checkpoints (write to `.tmp`, then rename) so a crash cannot corrupt them.
- **Validation** - periodically measuring loss on text the model never trained on. If training loss drops but validation loss rises, the model is memorizing instead of learning.

Anything below this line is the technical description. See [index.md](index.md) for the full picture.

## Overview

```
Config YAML
     ↓
Load Dataset (tokenized)
     ↓
Create DataLoader (batch, sequence packing)
     ↓
Training Loop:
     ├── Forward pass
     ├── Loss calculation (cross-entropy)
     ├── Backward pass (gradients)
     ├── Gradient clipping
     ├── Optimizer step (AdamW)
     ├── Scheduler step (warmup + cosine/wsd decay)
     └── Logging + Checkpointing
     ↓
Validation
     ↓
Metrics (loss, perplexity, throughput)
```

## Loss Function

**Autoregressive cross-entropy:**

For input sequence `x_1, x_2, ..., x_T`, the model learns to predict the next token:

```
Input:  x_1, x_2, ..., x_{T-1}
Target: x_2, x_3, ..., x_T
```

The loss at each position is:

```
L = -log(P(x_{t+1} | x_1, ..., x_t))
```

**Padding handling:** Padding positions are excluded from loss calculation via a mask.

**Total loss:** Mean over all non-padding positions.

## Optimizer

**AdamW** with these defaults (the small config; each config sets its own):

| Parameter | Value |
|-----------|-------|
| learning_rate | 3e-4 |
| weight_decay | 0.1 |
| betas | (0.9, 0.95) |
| eps | 1e-8 |

`training.weight_decay_scope` picks which parameters are decayed:
`all` (default, the AtlasBase-v1/v2 behaviour) or `matrices`, which decays only
the 2-D weights of linear layers and leaves LayerNorm gains, biases and
embedding tables undecayed (`training.trainer.adamw_param_groups`). A tied LM
head shares the embedding parameter, so under `matrices` it is not decayed.

## Learning Rate Schedule

Two schedules are available via `training.schedule`; both start with the same
linear warmup and both end at zero.

**`cosine` (default)**

```
Step 0          → warmup_steps      → linear warmup from 0 to max_lr
warmup_steps   → max_steps         → cosine decay from max_lr to ~0

lr = max_lr * 0.5 * (1 + cos(π * progress))
```

**`wsd`** (warmup-stable-decay, planned for AtlasBase-v3)

```
Step 0                 → warmup_steps   → linear warmup from 0 to max_lr
warmup_steps          → decay_start    → flat at max_lr
decay_start           → max_steps      → cosine decay from max_lr to ~0

decay_start = max_steps * (1 - training.decay_frac)   # default decay_frac = 0.1
```

`progress` goes from 0 to 1 over the decay phase in both cases.

Why WSD: the plateau holds the LR at `max_lr` for 90% of the run, so a
checkpoint taken mid-run can be extended (more tokens, more data) and still
receive a full anneal at the end. Under cosine, extending a finished run means
restarting from an LR that already decayed to zero, which is a much worse
starting point. The tail is what actually buys the final loss, which is why
`decay_frac` stays small.

## Gradient Management

- **Gradient clipping:** Global norm clipping (default `max_norm=1.0`)
- **Gradient norm logging:** Tracked at every log step
- **Gradient accumulation:** Not yet implemented; batch size is the primary
  knob. Revisit if VRAM forces a smaller batch than is effective.

## Checkpointing

Checkpoints are single files written by `training/checkpoint.py`:

```
checkpoints/<...>/run_<timestamp>/
├── last.pt    # Most recent state
├── best.pt    # Lowest validation loss seen so far (when validation is on)
├── metrics.jsonl       # Per-log-step metric records
├── config.yaml         # Exact config used for the run
└── reproducibility.json # Seed, versions, hardware, dataset sizes (rule 25)
```

Each `.pt` bundles `step`, `config`, `metrics`, and the state dicts of the
model, optimizer, and scheduler. The stashed `config` is the full run config,
so inference (`InferenceEngine.from_checkpoint`) can rebuild the model and
tokenizer without being told the config explicitly (checkpoints trained
before Stage 7 stored an empty config and need `--config`). Saves write to a
`.tmp` then rename, so a crash cannot truncate a checkpoint. An
interrupted/converged resume is a
no-op with a clear message.

**Checkpoint resumption:** `python -m training.train --config ... --resume <path>.pt`
restores all state and continues from `step + 1` toward `max_steps`.

**Recovery after an interruption** (power cut, Ctrl-C, overnight crash):

```bash
python -m training.train --config configs/atlasbase_v2.yaml --resume auto
```

`auto` scans `checkpoint.dir/run_*/` for `last.pt` / `best.pt`, newest first,
and resumes from the newest file that actually deserializes. A checkpoint
truncated mid-write is skipped, so recovery falls back to the previous good
save instead of failing. If nothing is readable it raises rather than silently
starting a fresh run; pass `--resume` explicitly or omit it to train from
scratch. The resolved path is recorded in `reproducibility.json` as
`resume_from`.

**Data order on resume.** The train loader draws from
`data_pipeline.dataloader.EpochSampler`, whose order is a pure function of
`(seed, epoch)`. Each step consumes one batch, so the trainer recovers the
position from the step alone (`epoch, offset = divmod(step, batches_per_epoch)`)
and a resumed run sees exactly the batches an uninterrupted one would. The best
validation loss is read back from the checkpoint, so a worse first validation
after a resume no longer overwrites `best.pt`.

> **Known defect in AtlasBase-v1/v2 (fixed 2026-12-25).** Before this fix every
> resume restarted the shuffled epoch at batch 0. AtlasBase-v2 resumed five
> times; its longest uninterrupted segment was ~37.5k of the 90.8k batches in
> an epoch, so it saw roughly 41% of the 186M-token corpus (the head of the
> permutation up to six times). v1 (one resume) saw roughly 90%. The v1 -> v2
> comparison is therefore confounded by data coverage, not only scale. Dropout
> RNG state is still not checkpointed, so resumed runs match an uninterrupted
> run exactly only with dropout 0.

## Validation

- Run every N steps (configurable)
- Compute validation loss on held-out data
- Track best validation loss for early stopping
- Never compute gradients during validation

## Logging

Metrics logged at each step:

| Metric | Description |
|--------|-------------|
| step | Current training step |
| train_loss | Training loss for the batch |
| val_loss | Validation loss (periodic) |
| lr | Current learning rate |
| grad_norm | Global gradient norm |
| tokens_per_sec | Training throughput |
| gpu_memory | GPU VRAM usage |

Logging targets:
- **Console** - one line per `logging.log_every` steps
- **`metrics.jsonl`** - machine-readable, one JSON object per logged step
- **TensorBoard** - optional, enabled with `logging.tensorboard: true`

Validation loss is capped at `logging.max_val_batches` batches for speed.

## Usage

```bash
python -m training.train --config configs/debug.yaml
python -m training.train --config configs/debug.yaml --resume checkpoints/debug/run_20260101-000000/last.pt
python -m training.train --config configs/small.yaml --steps 500   # override max_steps
```

## Reproducibility

Every training run records:

- Random seed
- Model configuration
- Dataset version
- Tokenizer version
- PyTorch version
- CUDA version
- Hardware info
- Training hyperparameters

## Debug Mode

Before GPU training, verify the pipeline with `configs/debug.yaml`:

```yaml
batch_size: 2
context_length: 32
d_model: 64
n_layers: 2
n_heads: 4
max_steps: 100
```

The model must successfully:

1. Forward pass
2. Backward pass
3. Optimizer step
4. Checkpoint save
5. Checkpoint reload

Before scaling to full training.

## Stage 5 Verification

Debug run on GPU (`configs/debug.yaml`, 100 steps, debug tokenizer/model):
train loss `7.29 -> 5.04` (uniform floor for a 1280-vocab char LM is `ln 1280 ≈ 7.16`);
warmup + cosine schedule visible; best val `4.84`; checkpoints + resume verified.

Tiny-overfit test (AGENTS.md rule 24), 512-token stream memorized on GPU:
loss `7.27 -> 0.039` over 300 steps - full dataset → tokenizer → model → loss
→ optimizer → backward path proven before pretraining.

## Instruction tuning (SFT)

Stage 2 of the lifecycle: AtlasBase -> AtlasLLM-Instruct. It reuses the same
`Trainer`, loss and checkpoints; only the dataset and the starting weights differ.

```bash
python -m data_pipeline.sft --config configs/sft_dolly.yaml    # build the data
python -m training.train --config configs/sft_dolly.yaml       # fine-tune
python -m scripts.chat --checkpoint <sft best.pt> --instruct   # talk to it
```

- **Data** (`data_pipeline/sft.py`): Dolly-15k (CC BY-SA 3.0). Rows are
  normalized, empty and exact-duplicate rows dropped, and split by content hash
  (95% train / 5% val). Examples longer than the context are dropped, not
  truncated, so the model never learns to stop mid-answer. Built: 13,296 train
  and 715 val examples (985 too long for 512 tokens, 15 duplicates).
- **Prompt format** (`format_prompt`): plain-text `### Instruction:` /
  `### Input:` / `### Response:` markers, followed by the response and `<eos>`.
  The vocabulary is fixed after pretraining, so no new special tokens are added.
  Training and `chat --instruct` use the same function.
- **Loss mask** (`SFTDataset`): targets are `-100` (ignored by
  `lm_cross_entropy`) on prompt positions and padding, so only the response and
  its `<eos>` are learned. Right padding needs no attention mask, because the
  causal mask already hides the padding that follows each response.
- **Starting weights**: `training.init_from` loads model weights only
  (`load_model_weights`); the optimizer, schedule and step start fresh. Resuming
  a fine-tune with `--resume` restores its own checkpoint instead.
- **Verification**: `tests/test_sft.py` checks the mask, the data build, the
  weights-only load and a tiny-overfit gate (4 examples memorized, and greedy
  decoding from the prompt alone reproduces each response).

Limitation: there is no automatic contamination check of Dolly against the
harness probes yet.

## Reasoning (Milestone 12)

One narrow, checkable skill: adding two 2-6 digit numbers. It measures what a
written-out reasoning trace adds, then whether reinforcement learning from a
checkable reward improves a model further.

```bash
python -m data_pipeline.reasoning --config configs/reasoning_think.yaml    # and reasoning_direct.yaml
python -m training.train --config configs/reasoning_think.yaml             # SFT from AtlasBase-v3
python -m training.train_grpo --config configs/reasoning_grpo.yaml         # GRPO
python -m evaluation.reasoning --checkpoint <ckpt> --config configs/reasoning_think.yaml --limit 300
```

- **Data** (`data_pipeline/reasoning.py`): 60,000 distinct problems from a
  fixed seed. Digits are space-separated: the v3 BPE splits `48213` into
  `48`, `21`, `3`, while `4 8 2 1 3` is one token per digit. The think variant
  answers after a `<think>` trace (one line per column, right to left, then
  the digits); the direct variant answers only. Markers are plain text. Rows
  use the instruction schema and go through `data_pipeline.sft.build`.
- **Checker**: `parse_answer` reads only the `Answer:` line after the last
  `</think>`; an unclosed trace counts as wrong. The same checker scores
  evaluation and the GRPO reward.
- **Evaluation** (`evaluation/reasoning.py`): greedy exact match on held-out
  problems from another seed with every training pair removed.
- **GRPO** (`training/train_grpo.py`): per step, 8 problems x 16 samples from
  `InferenceEngine.sample_group`; reward 1 for an exact answer; advantages
  normalized within each group (groups with no spread are skipped); loss
  `-A * log p` plus `beta` x k3 KL to the frozen start. One on-policy update
  per batch, so no PPO clipping. lr 5e-6, beta 0.04, dropout off.

Results on the same 300 held-out problems (greedy):

| Model | 2-6 digits | 7-8 digits |
|---|---|---|
| SFT, think trace | **100.0%** | 0.0% (n=100) |
| SFT, direct answer | 3.3% | |
| Direct + GRPO, 1,500 steps | 7.7% | |
| Direct + GRPO, 4,200 steps | 18.7% | |

Both SFT runs: one epoch (7,350 steps) from AtlasBase-v3 best.pt, lr 1e-4.

Findings:

- The trace is the whole difference: the same model, data and step budget go
  from 3.3% to 100% when the answer is worked out column by column.
- The trace does not extend past its training lengths. On 7-8 digit sums the
  think model always stops after six columns.
- GRPO had nothing to learn from the think model: every sampled group was
  all-right on 2-6 digits and all-wrong on 7-8, so no group had reward
  spread. It was applied to the direct model instead, whose sampled reward
  started near 2%.
- GRPO on the direct model raised greedy accuracy from 3.3% to 18.7% in
  4,200 steps (3d 40.5%, 4d 26.5%, 5d 15.2%, 6d 9.9%), with KL to the start
  still ~0.1. It is still far below the trace: reward shaping cannot replace
  the intermediate steps the trace writes out.

Limitations: one task, one seed per run, n=300. The two SFT runs split their
problems by content hash including the response, so about 2% of problems
fall on different sides of the train/val split.

## Measured performance

| Run | Params | Tokens | Throughput | VRAM peak | Best val loss |
|-----|--------|--------|-----------|-----------|---------------|
| AtlasBase-v1 | 13M | 186M | ~26,000 tok/s | ~217 MB | 5.4174 |
| AtlasBase-v2 | 48M | 186M | 9,091 tok/s | 2,143 MiB | 4.8282 |
| AtlasBase-v3 | 40M | 912M | 9,369 tok/s | 4,800 MB reserved | 3.9375 |

v3 is batch 8 x context 512 on the v3 corpus and tokenizer; its throughput and
memory are the median and peak from the run's `metrics.jsonl`. The v1 and v2
runs trained 95k steps on the same 186M-token corpus with the same 16k
tokenizer, so the difference is model capacity. The v2 throughput comes from a
real training step at batch 8 x context 256 (225 ms/step,
`reports/data/hardware/bench_atlasbase_v2.json`); the batch-size sweep and the
Windows VRAM caveat are in [hardware.md](hardware.md). The full comparison table
is in [experiments.md](experiments.md).

Full hardware context in [hardware.md](hardware.md).

## Related documentation

- [index.md](index.md) - documentation entry point
- [hardware.md](hardware.md) - device strategy and memory budget
- [dataset.md](dataset.md) - where the training batches come from
- [architecture.md](architecture.md) - what the optimizer is training
- [tokenizer.md](tokenizer.md) - how text is tokenized first
- [inference.md](inference.md) - how the trained checkpoint is used
- [training/train.py](../training/train.py) - training entry point
