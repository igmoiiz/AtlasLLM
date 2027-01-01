# AtlasLLM

A small dense decoder-only Transformer language model, built from scratch on one GTX 1070. The goal is to understand the complete lifecycle of a language model: data, tokenizer, architecture, training, inference, and evaluation all written and tested in this repository.

> **Reading guide.** If you have no background in machine learning, start with the "Layman's guide" below, then use the [documentation index](DOCUMENTATION/index.md). If you are here to work on the code (human or agent), the technical pages in `DOCUMENTATION/` describe each subsystem in detail.

## Layman's guide

A language model is a program that reads text and predicts the next word. Give it "The cat sat on the", and it predicts "mat". Train it on enough text and it learns grammar, facts, and style. This project builds one such program from the basic building blocks, so that every layer is visible and explainable. It is a teaching project and a baseline for larger work (see [AtlasMoE](#relationship)).

The 13M small model reads about 26,000 tokens per second during training and uses roughly 0.2 GB of the 8 GB on the GPU. The 48M pretraining model reads about 9,000 tokens per second and peaks at about 2.1 GB, still leaving most of the hardware free. The released 40M AtlasBase-v3 trained on 912M tokens in about 27 hours at ~9,500 tokens per second. Measured numbers are in [DOCUMENTATION/hardware.md](DOCUMENTATION/hardware.md).

## Release v1.0

| Model | What it is | Headline result |
|---|---|---|
| AtlasBase-v3 | 40M base model, 912M training tokens | val loss 3.938, 1.243 bits/char (v2: 1.542) |
| AtlasLLM-Instruct-v3 | v3 fine-tuned on Dolly-15k | follows the instruction format; content unreliable |
| Reasoning-think | v3 fine-tuned to add numbers with a written trace | 100% on 2-6 digit sums, 0% on 7-8 |
| Reasoning-direct + GRPO | answer-only model trained with RL | 3.3% -> 18.7% |

Base and instruct weights: [huggingface.co/igmoiiz/AtlasLLM](https://huggingface.co/igmoiiz/AtlasLLM). What they can and cannot do: [model card](DOCUMENTATION/model_card.md). Every number and its source: [benchmarks](DOCUMENTATION/benchmarks.md).

## Hardware

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA GTX 1070, 8 GB VRAM |
| CPU | Intel Xeon E3-1270 v3 |
| RAM | 32 GB DDR3 |
| Storage | 512 GB SSD + 1 TB HDD |
| OS | Windows |
| Python | 3.11+ (developed on 3.14) |
| PyTorch | 2.x with CUDA 12.x |

A CPU-only machine also works for the debug config and for inference; `device: auto` in the config selects CUDA when present.

See [DOCUMENTATION/hardware.md](DOCUMENTATION/hardware.md) for the memory budget and measured throughput.

## What is built

Status is tracked per subsystem. The repository follows an architecture where data moves through clearly separated stages:

```text
data -> tokenizer -> dataset -> model -> training -> evaluation -> inference -> safety -> harness
```

| Subsystem | Package | Status | Documentation |
|-----------|---------|--------|---------------|
| Transformer model | `model/` | Done, tested | [architecture.md](DOCUMENTATION/architecture.md) |
| Tokenizer | `tokenizer/` | Done, tested | [tokenizer.md](DOCUMENTATION/tokenizer.md) |
| Data pipeline | `data_pipeline/` | Core done, tested | [dataset.md](DOCUMENTATION/dataset.md) |
| Training pipeline | `training/` | Done, tested | [training.md](DOCUMENTATION/training.md) |
| Inference engine | `inference/` | Done, tested | [inference.md](DOCUMENTATION/inference.md) |
| Evaluation | `evaluation/` | Done, tested | [experiments.md](DOCUMENTATION/experiments.md) |
| Safety guardrails | `safety/` | Done, tested, opt-in | [safety.md](DOCUMENTATION/safety.md) |
| Test harness | `harness/` | Done, tested, measured | [harness.md](DOCUMENTATION/harness.md) |
| Monitoring | `monitoring/` | Done, tested, measured | [hardware.md](DOCUMENTATION/hardware.md) |
| Instruction tuning | `data_pipeline/sft.py` | Done, measured | [training.md](DOCUMENTATION/training.md#instruction-tuning-sft) |
| Reasoning (SFT + GRPO) | `data_pipeline/reasoning.py`, `training/train_grpo.py` | Done, measured | [training.md](DOCUMENTATION/training.md#reasoning-milestone-12) |

The `tests/` suite (301 tests) covers the subsystems marked Done. All four
previously stubbed packages (`evaluation/`, `safety/`, `harness/`,
`monitoring/`) now have working implementations.

## Default configuration (AtlasLLM-Small)

`configs/small.yaml`:

| Parameter       | Value  |
|-----------------|--------|
| vocab_size      | 16,000 |
| context_length  | 256    |
| d_model         | 256    |
| n_layers        | 6      |
| n_heads         | 8      |
| d_ff            | 1,024  |
| dropout         | 0.1    |
| bias            | false  |
| parameters      | 12,982,784 (measured) |

Alternative configurations live in `configs/`: `debug.yaml` for smoke tests and tiny overfit runs, `medium.yaml` for a larger model. See [index.md](DOCUMENTATION/index.md) for the full picture and [experiments.md](DOCUMENTATION/experiments.md) for the experiment design and measured comparisons.

## Setup

Requires Python 3.11+ and PyTorch with CUDA for GPU training.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[all]"
```

For a minimal install without optional extras (matplotlib, tensorboard, etc.):

```bash
pip install -e .
```

## Usage

### 1. Build the dataset

```bash
python -m data_pipeline.preprocessing --config configs/small.yaml
```

This tokenizes the raw text files named in the config and writes `data/processed/*.bin` plus `meta.json`. Document what data you put in `data/raw/` in `data/README.md` (see [dataset.md](DOCUMENTATION/dataset.md)).

### 2. Train

```bash
python -m training.train --config configs/small.yaml
```

Every run writes to a timestamped folder under `checkpoints/run_<timestamp>/` containing `last.pt`, `best.pt`, `metrics.jsonl`, `config.yaml`, and `reproducibility.json`. Resume an interrupted run with:

```bash
python -m training.train --config configs/small.yaml --resume checkpoints/run_20260101-120000/last.pt
```

Override the total step count with `--steps N`. See [training.md](DOCUMENTATION/training.md).

### 3. Chat with the model

```bash
python -m scripts.chat --checkpoint checkpoints/run_20260101-120000/last.pt
```

Or in the browser (chat with streaming and per-token probabilities, a neuron/attention inspector, and live training curves), on CPU by default:

```bash
python -m scripts.web_chat --checkpoint checkpoints/run_20260101-120000/last.pt   # http://127.0.0.1:8000
```

See [inference.md](DOCUMENTATION/inference.md#cli-usage). The config, tokenizer, and model are reconstructed from the checkpoint automatically, so `--config` is only required for checkpoints saved before the checkpoint carried its config. One-shot completion also works:

```bash
python -m inference.generate \
    --checkpoint checkpoints/run_20260101-120000/last.pt \
    --prompt "The capital of France is" \
    --max-tokens 50 --temperature 0.8 --top-k 50
```

See [inference.md](DOCUMENTATION/inference.md).

### 4. Run the tests and linter

```bash
python -m pytest                # 301 tests
python -m ruff check .
```

The same checks run on GitHub Actions for Python 3.11 and 3.12 on a CPU-only
Ubuntu runner (`.github/workflows/ci.yml`). CUDA-only checks (VRAM reporting)
are skipped there and covered on the development machine.

## Project Structure

```text
AtlasLLM/
├── model/              # Transformer architecture (embeddings, attention, blocks)
├── tokenizer/          # Tokenizer training, vocabulary, encode/decode
├── data_pipeline/      # Preprocessing, dataset, batching
├── training/           # Loss, optimizer, scheduler, trainer, checkpoints
├── inference/          # Generation, sampling, KV cache
├── evaluation/         # Perplexity, memorization, generation probes
├── safety/             # Policy-driven input/output guardrails (opt-in)
├── harness/            # Probe suites, scoring, regression gate
├── monitoring/         # Device/VRAM introspection, step benchmark
├── configs/            # YAML experiment configurations
├── scripts/            # CLI utilities (chat, benchmark, dataset inspection, training analysis)
├── tests/              # Unit tests (301)
├── DOCUMENTATION/      # Project documentation (start at index.md)
├── data/               # Data: raw/ (immutable), interim/, processed/
└── checkpoints/        # Model runs (git-ignored)
```

## Documentation

The full documentation set, meant to be read as a chain:

- [Documentation index](DOCUMENTATION/index.md) - overview, status, and reading order
- [Architecture](DOCUMENTATION/architecture.md) - the Transformer model
- [Tokenizer](DOCUMENTATION/tokenizer.md) - text to token IDs and back
- [Dataset](DOCUMENTATION/dataset.md) - raw text to training batches
- [Training](DOCUMENTATION/training.md) - loss, optimizer, scheduler, checkpoints
- [Inference](DOCUMENTATION/inference.md) - generation, sampling, KV cache
- [Hardware](DOCUMENTATION/hardware.md) - memory budget, device strategy, measured throughput
- [Experiments](DOCUMENTATION/experiments.md) - experiment design and measured comparisons
- [Safety](DOCUMENTATION/safety.md) - policy-driven guardrails
- [Harness](DOCUMENTATION/harness.md) - the probe suites and regression gate
- [Model card](DOCUMENTATION/model_card.md) - the released models, intended use and known limitations
- [Benchmarks](DOCUMENTATION/benchmarks.md) - every measured number and its source file

## Relationship

AtlasLLM is the dense baseline for [AtlasMoE](https://github.com/igmoiiz/AtlasMoE), a Mixture-of-Experts extension. AtlasLLM stays dense and simple; AtlasMoE reuses the surrounding pipeline.

## License

Proprietary - see [LICENSE.md](LICENSE.md).