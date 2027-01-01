# Model Card - AtlasLLM v1.0

The models produced by AtlasLLM, what they were trained on, how well they do,
and what they must not be used for. Every number here comes from a run on the
development machine; sources are listed in [benchmarks.md](benchmarks.md).

## For a beginner

These are very small language models (40M parameters; commercial chat models
are thousands of times larger). They write grammatical English for a few
sentences and then drift. They do not know facts reliably and will state wrong
things confidently. They exist to show, end to end, how a language model is
built and trained, not to answer questions.

## Models

| Model | Checkpoint | Starts from | Purpose |
|---|---|---|---|
| **AtlasBase-v3** | `checkpoints/atlasbase_v3/run_20261231-183615/best.pt` | random init | Base model: next-token prediction |
| **AtlasLLM-Instruct-v3** | `checkpoints/sft_dolly/run_20261231-210557/last.pt` | AtlasBase-v3 | Follows the `### Instruction:` / `### Response:` format |
| Reasoning-think | `checkpoints/reasoning_think/run_20261231-231146/best.pt` | AtlasBase-v3 | Multi-digit addition with a written `<think>` trace |
| Reasoning-direct | `checkpoints/reasoning_direct/run_20270101-001051/best.pt` | AtlasBase-v3 | Same task, answer only (control) |
| Reasoning-direct + GRPO | `checkpoints/reasoning_grpo/run_20270101-011452/last.pt` | Reasoning-direct | Reinforcement learning on the answer reward |
| AtlasBase-v2 | `checkpoints/atlasbase_v2/run_20260915-201403/best.pt` | random init | Previous release, kept for comparison |

Checkpoints are git-ignored. All six models above are published, weights
only, at [huggingface.co/igmoiiz/AtlasLLM](https://huggingface.co/igmoiiz/AtlasLLM)
(`atlasbase_v3.pt`, `atlasllm_instruct_v3.pt`, `atlasllm_reasoning_think.pt`,
`atlasllm_reasoning_direct.pt`, `atlasllm_reasoning_grpo.pt`,
`v2/atlasbase_v2.pt`, with `tokenizer/` and `v2/tokenizer/`). Each run's
config, metrics and reproducibility record is in `reports/runs/`. Download a
file and pass its path wherever these docs name a local checkpoint.

## Architecture (v3)

| | |
|---|---|
| Type | Dense decoder-only Transformer, implemented in this repository ([architecture.md](architecture.md)) |
| Parameters | 39,670,784 |
| Layers / d_model / heads / d_ff | 10 / 512 / 8 / 2048 |
| Context | 512 tokens |
| Positions | RoPE |
| FFN / norm | GELU, pre-norm LayerNorm, no biases |
| Embeddings | tied input/output |
| Tokenizer | 16,000-token byte-level BPE trained on the v3 corpus ([tokenizer.md](tokenizer.md)) |

The shape was chosen by the A/B ladder in [experiments.md](experiments.md):
scaled init + matrix-only decay, tied embeddings and RoPE each helped beyond
seed noise; SwiGLU did not.

## Training data

| Stage | Data | Size |
|---|---|---|
| Pretraining | FineWeb-Edu, Wikipedia (en), Project Gutenberg (en), peS2o | 912M training tokens (541M / 140M / 140M / 92M) |
| Instruction tuning | databricks-dolly-15k (CC BY-SA 3.0) | 13,296 train / 715 val examples |
| Reasoning | Generated addition problems, 2-6 digit operands, digits spaced | 60,000 per variant; 1,000 held-out from another seed |

The cleaning, deduplication and split rules are in [dataset.md](dataset.md).
Each source keeps its own license; see its dataset card.

## Training

| Model | Steps | Batch | Optimizer / LR | Time |
|---|---|---|---|---|
| AtlasBase-v3 | 222,608 (~1 epoch); best val at 220,000 | 8 x 512 | AdamW, 6e-4, WSD (warmup 2k, decay last 10%) | ~27 h, fp32, 9,369 tok/s median |
| Instruct-v3 | 4,986 (3 epochs), response-only loss | 8 | AdamW, 1e-4, cosine | ~1 h |
| Reasoning SFT (each) | 7,350 (1 epoch) | 8 | AdamW, 1e-4, cosine | ~1 h |
| GRPO | 4,200 (8 problems x 16 samples per step) | - | AdamW, 5e-6, KL beta 0.04 | ~2 h |

Hardware: one GTX 1070 (8 GB). Every run folder holds its `config.yaml`,
`metrics.jsonl` and `reproducibility.json` (seed, versions, hardware). Details
in [training.md](training.md).

## Evaluation

| Measure | AtlasBase-v2 | AtlasBase-v3 | Instruct-v3 |
|---|---|---|---|
| Pretraining val loss (own tokenizer) | 4.828 | 3.938 | - |
| Bits/char on Dolly val responses (599 shared examples) | 1.542 | 1.243 | 1.216 |
| Harness factual probes passed | 3/23 | 2/23 | - |
| Harness mean repetition (lower is better) | 0.140 | 0.098 | - |

Val losses are not comparable across tokenizers; bits per character is. The
harness probes are raw completions, so they are not run on the instruct
model, which expects the instruction template.

Reasoning, greedy exact match on 300 held-out problems:

| Model | 2-6 digits | 7-8 digits |
|---|---|---|
| Reasoning-think | 100.0% | 0.0% |
| Reasoning-direct | 3.3% | - |
| Reasoning-direct + GRPO | 18.7% | - |

## Intended use

- Studying how a language model is built, trained, evaluated and served.
- A baseline for architecture and training experiments at small scale.
- A demonstration that a written reasoning trace, not model size, is what
  lets a small model add multi-digit numbers.

## Out of scope

Anything where correctness, safety or fairness matters: answering questions,
advice of any kind, content for other people to rely on, or deployment to
users. The models have no safety tuning. The guardrails in
[safety.md](safety.md) are keyword and pattern filters, opt-in, and not a
substitute for one.

## Known limitations

- **Facts.** The models invent facts, names and dates. Harness factual probes
  pass at the level of chance keyword hits (2-3 of 23).
- **Coherence.** Text stays on topic for a few sentences, then drifts or
  loops. The `no_repeat_ngram_size` option cuts loops by about 10x in the
  stress test; it does not remove them ([harness.md](harness.md)).
- **Instruction following.** Instruct-v3 learned the answer format and to
  stop, not to be right. Its val loss was lowest after 250 steps (3.407) and
  rose slightly over 3 epochs; the published file is the final one.
- **Reasoning does not generalize.** The think model gets 100% on 2-6 digits
  and 0% on 7-8: it always stops after six columns, the longest it saw. It
  only handles the exact prompt format it was trained on (spaced digits).
- **GRPO** raised the direct model from 3.3% to 18.7% but stays far below the
  trace. Accuracy falls with length (40.5% at 3 digits, 9.9% at 6).
- **English only**, and the register of the pretraining data: educational web
  text, encyclopedia, old books and papers.
- **Bias.** Not measured. The models reflect whatever their web, book and
  paper sources contain.
- **Context** is 512 tokens; the chat interfaces answer each message
  independently.
- **Measurement size.** One seed per run for the large runs; probe suites are
  small (36 harness probes, 300 reasoning problems).

## How to use

```bash
python -m scripts.web_chat --checkpoint checkpoints/sft_dolly/run_20261231-210557/last.pt --instruct --device cuda
```

The reasoning model needs greedy decoding and the repeat ban off (its trace
repeats phrases such as `+ 0 =`), and digits separated by spaces:

```bash
python -m scripts.web_chat --checkpoint checkpoints/reasoning_think/run_20261231-231146/best.pt --instruct --device cuda --temperature 0 --no-repeat-ngram-size 0
# prompt: What is 4 8 2 1 3 + 9 5 7 0 4?   ->   Answer: 1 4 3 9 1 7
```

The web chat, the terminal chat and the Python API are described in
[inference.md](inference.md). Loading the Hugging Face files is shown on the
model page.

## License

Code and weights: proprietary, see [LICENSE.md](../LICENSE.md). Training data
keeps its own licenses.

## Related documentation

- [index.md](index.md) - documentation entry point
- [benchmarks.md](benchmarks.md) - every measured number and its source file
- [training.md](training.md) - how each model was trained
- [experiments.md](experiments.md) - the experiments behind the design choices
