# Benchmark Report - AtlasLLM v1.0

Every headline number for the v1.0 models in one place, each with the file
that holds it and the command that produced it. Numbers come from files under
`reports/data/`, a run's `metrics.jsonl`, or the measured tables in
[experiments.md](experiments.md); each section names its source. Every run's
`config.yaml`, `metrics.jsonl` and `reproducibility.json` is archived under
`reports/runs/<path under checkpoints>/`; the weights themselves are on
[Hugging Face](https://huggingface.co/igmoiiz/AtlasLLM).

## For a beginner

Lower loss, perplexity and bits per character mean the model is less
surprised by real text, so it predicts it better. Accuracy is the share of
problems answered exactly right. Repetition is the share of repeated word
n-grams in generated text (lower is better).

## Language modelling

| Model | Params | Train tokens | Best val loss | Val ppl (harness) | Test ppl (harness) |
|---|---|---|---|---|---|
| AtlasBase-v1 | 13M | 186M | 5.4174 | 225 (exp of val loss; no harness run) | - |
| AtlasBase-v2 | 48M | 186M | 4.8282 | 125.0 | 126.5 |
| AtlasBase-v3 | 40M | 912M | 3.9375 | 53.8 | 55.6 |

- Best val loss: each run's `metrics.jsonl`, 1,000 held-out batches from all
  sources for v3.
- Harness perplexity: `reports/data/AtlasBase-v{2,3}/harness.json`. For v3 it
  is the FineWeb-Edu split alone, which is why it is higher than
  `exp(3.9375) = 51`. Per source (v3): FineWeb-Edu 53.8, Wikipedia 48.7,
  Gutenberg 48.1, peS2o 46.5.
- v1/v2 and v3 use different tokenizers, so their losses show direction only.
  The like-for-like comparison is bits per character:

| Model | Bits/char on Dolly val responses |
|---|---|
| AtlasBase-v2 | 1.542 |
| AtlasBase-v3 | 1.243 |
| AtlasLLM-Instruct-v3 | 1.216 |

599 of 715 validation examples fit every model's context (142,733
characters). Source: `reports/data/AtlasBase-v3/bpc_dolly_val.txt`, from

```bash
python -m scripts.compare_bpc --data data/processed/sft_dolly/val.jsonl \
    --data-tokenizer tokenizer/model/atlasbase_v3 \
    v2=checkpoints/atlasbase_v2/run_20260915-201403/best.pt \
    v3=checkpoints/atlasbase_v3/run_20261231-183615/best.pt \
    instruct_v3=checkpoints/sft_dolly/run_20261231-210557/last.pt
```

## Harness probes (base models)

36 fixed probes, seed 42, `no_repeat_ngram_size` 4
([harness.md](harness.md)):

| Metric | AtlasBase-v2 | AtlasBase-v3 |
|---|---|---|
| Checkable probes passed | 3/23 | 2/23 |
| Factual cloze passed | 3/20 | 2/20 |
| Mean repetition | 0.140 | 0.098 |
| Mean prompt echo | 0.123 | 0.185 |
| Mean on-topic | 0.404 | 0.532 |
| Regressions vs v2 (gate) | - | none |

Source: `reports/data/AtlasBase-v{2,3}/harness.json`. A difference of one or
two factual passes is noise: at this size the passes are keyword hits, not
knowledge.

Loop stress test on v2 (10 adversarial prompts x 10 seeds): the 4-gram ban
takes the worst repetition from 0.896 to 0.118 and the prompts over 0.1 from
8/10 to 1/10 (`reports/data/AtlasBase-v2/stress*.json`).

## Reasoning (multi-digit addition)

Greedy exact match on held-out problems (another seed, every training pair
removed). Source: `reports/data/reasoning/*.json`, from
`python -m evaluation.reasoning`.

| Model | n | 2-6 digits | 3d | 4d | 5d | 6d |
|---|---|---|---|---|---|---|
| Think trace SFT | 300 | **100.0%** | 100% | 100% | 100% | 100% |
| Direct answer SFT | 300 | 3.3% | 8.1% | 1.5% | 2.5% | 3.6% |
| Direct + GRPO, 1,500 steps | 300 | 7.7% | 21.6% | 11.8% | 2.5% | 3.6% |
| Direct + GRPO, 4,200 steps | 300 | 18.7% | 40.5% | 26.5% | 15.2% | 9.9% |
| Think trace SFT, 7-8 digits | 100 | 0.0% | | | | |

2-digit problems are omitted from the per-length columns: there are only 5.
No answer was cut off by the token limit in any run.

## Throughput and memory (GTX 1070, fp32)

| Run | Batch x context | Throughput | Peak VRAM |
|---|---|---|---|
| AtlasBase-v1 (13M) | 8 x 256 | ~26,000 tok/s | ~217 MB |
| AtlasBase-v2 (48M) | 8 x 256 | 9,091 tok/s | 2,143 MiB |
| AtlasBase-v3 (40M) | 8 x 512 | 9,369 tok/s (median of 136 logs) | 4,800 MB reserved |

Sources: `reports/data/hardware/bench_atlasbase_v2.json` (v2), the v1 row in
[training.md](training.md), and the v3 run's `metrics.jsonl`
(`tokens_per_sec`, `gpu_reserved_mb`).
Memory budget and the Windows VRAM caveat: [hardware.md](hardware.md).

## Quality gates

`python -m pytest`: 301 passed, 1 skipped (`test_monitoring.py`, needs CUDA;
run on CPU).
`python -m ruff check .`: clean.

## Related documentation

- [model_card.md](model_card.md) - the models, intended use and limitations
- [experiments.md](experiments.md) - the A/B ladder and LR check behind v3
- [harness.md](harness.md) - probe suites and the regression gate
- [training.md](training.md) - how each model was trained
