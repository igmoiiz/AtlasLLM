# AGENT_CONTEXT.md — Project Memory

This file is the agent's persistent memory across sessions. Update it after every significant session.

---

## Last Updated: 2026-11-08

---

## Current state (2026-11-08)

Where the project actually stands. The rest of this file is a chronological
session log (oldest first); the newest entry is at the bottom.

- **Model:** 48M (D=512, L=10, H=8, d_ff=2048), context 256, 16k BPE.
- **Latest trained checkpoint:** AtlasBase-v2 (186M tokens), val ppl 125.0,
  harness 3/23 answers, mean repetition 0.140.
- **Implemented and tested:** model, tokenizer, data pipeline (core), training
  (cosine and WSD schedules, resume), inference, evaluation, harness, safety
  (opt-in), monitoring. 195 tests, `ruff check .` clean.
- **Next:** finish Phase 0.8 (docs truth pass) and 0.9 (CI), then build the
  930M-token AtlasBase-v3 corpus and train it. See the 2026-11-07 entry.

---

## Project Identity

- **Name:** AtlasLLM
- **Type:** Dense decoder-only Transformer language model
- **Purpose:** Educational systems-learning project — understand every component
- **Author:** Moiz Baloch (khanmoaiz682@gmail.com, +923067892235)
- **Successor:** AtlasMoE (MoE extension after dense baseline is complete)

---

## Repository

- **GitHub:** https://github.com/igmoiiz/AtlasLLM
- **HuggingFace:** https://huggingface.co/igmoiiz/AtlasLLM (private)
- **Git remotes:** `origin` → GitHub, `huggingface` → HuggingFace
- **License:** Proprietary (LICENSE.md under Moiz Baloch)

---

## Development Environment

- **OS:** Windows 10/11
- **Python:** 3.14.3 (64-bit, system install — used directly, no venv)
- **PyTorch:** 2.12.0+cu126
- **CUDA:** 12.6 (driver 582.66, CUDA 13.0 runtime visible)
- **GPU:** NVIDIA GTX 1070 — 8.6 GB VRAM
- **CPU:** Intel Xeon E3-1270 v3 (4C/8T, 3.5 GHz)
- **RAM:** 32 GB DDR3 1600 MHz
- **Storage:** 512 GB SSD + 1 TB HDD

## Installed Packages

| Package | Status |
|---------|--------|
| torch | 2.12.0+cu126 |
| PyYAML | 6.0.3 |
| numpy | 2.5.2 |
| pandas | 3.0.5 |
| tokenizers | 0.23.1 |
| datasets | 5.0.1 |
| tensorboard | 2.21.0 |
| matplotlib | 3.11.1 |
| pytest | 9.1.1 (+pytest-cov) |
| ruff | 0.16.4 |

**Status:** All installed into system Python 3.14.3 via `pip install -e ".[all]"` (installed editable `atlas-llm 0.1.0`). The `.venv` was deleted on user instruction. Note: a pre-existing global `numba` (not a project dependency) conflicts with numpy 2.5.2 — ignored, does not affect AtlasLLM.

---

## Model Configuration

### AtlasLLM-Small (primary target)

| Parameter | Value |
|-----------|-------|
| vocab_size | 16,000 |
| context_length | 256 |
| d_model | 256 |
| n_layers | 6 |
| n_heads | 8 |
| head_dim | 32 |
| d_ff | 1,024 |
| dropout | 0.1 |
| bias | false |
| ~Params | 12.98M (measured) |
| Measured VRAM | ~270 MB peak (fwd+bwd, batch 2 × ctx 128) |

### AtlasLLM-Medium (next target after Small is complete)

| Parameter | Value |
|-----------|-------|
| vocab_size | 16,000 |
| context_length | 512 |
| d_model | 384 |
| n_layers | 8 |
| n_heads | 8 |
| head_dim | 48 |
| d_ff | 1,536 |
| dropout | 0.1 |
| bias | false |
| ~Params | ~25M |
| Est. VRAM | ~2 GB |

**Decision:** User approved scaling to Medium after Small v0.1 is complete.

---

## Dataset Strategy

### Phase 1 (overfit test + baseline): WikiText-2

- **HuggingFace ID:** `Salesforce/wikitext`
- **Config:** `wikitext-2-raw-v1`
- **Size:** ~11 MB (~2M tokens)
- **License:** CC BY-SA 3.0
- **Quality:** Excellent (verified Wikipedia articles)
- **Download:** `load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")`

### Phase 2 (real pretraining): WikiText-2 + OpenWebText

- **OpenWebText HuggingFace ID:** `Skylion007/openwebtext`
- **Sample:** Stream ~50-90 MB subset
- **License:** CC0-1.0 (public domain)
- **Combined target:** 60-100 MB total

### Why this approach:

1. WikiText-2 validates the entire pipeline fast (~30 min training)
2. Known baseline perplexity (~30-40 PPL) for comparison
3. OpenWebText adds diversity for real pretraining
4. Both are permissively licensed and well-documented

---

## Innovation Policy

### Phase 1 — Small (5.5M) + Medium (25M): Traditional, From Scratch

- Traditional decoder-only Transformer architecture
- Every component implemented from scratch — no `nn.Transformer`, no `nn.MultiheadAttention`, no HuggingFace model libraries, no pre-built transformer layers
- Only torch primitives (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, tensor ops) as building blocks
- Full mathematical transparency — every equation visible in code
- No black-box replacements (AGENTS.md Rule 34)
- The goal is to understand every component completely

### Phase 2 — After Medium 25M is Complete: Innovation

- Novel attention patterns, efficient FFN variants, positional encoding improvements
- Training innovations — curriculum learning, adaptive scheduling, distillation
- Memory efficiency — gradient checkpointing, parameter sharing, activation recomputation
- Every innovation measured against the working traditional baseline
- No claimed improvements without measurements (AGENTS.md Rule 48)

---

## Key Decisions Made

1. **Notebooks removed** — replaced with scripts/ for CLI-driven workflow (version-controllable, reproducible, no hidden state)
2. **Scripts created:** attention_visualization.py, training_analysis.py, evaluation.py
3. **DOCUMENTATION/ folder created** — 10 markdown files covering all subsystems
4. **HF CLI authenticated** as `igmoiiz` — repo created and added as git remote
5. **Windows target** — all paths and commands use Windows conventions
6. **No premature optimization** — FP32 first, then test FP16 after verification
7. **Pre-normalization architecture** — x = x + attn(norm(x)), x = x + ffn(norm(x))
8. **Learned positional embeddings** — simpler for v1, RoPE/Sinusoidal in later experiments
9. **No weight tying initially** — keeps architecture simple
10. **From scratch only** — no pre-built transformer/encoder-decoder libraries, every component hand-written

---

## Implementation Stages (approved)

```
Stage 1 — Environment Setup        [x]
Stage 2 — Tokenizer                [x]
Stage 3 — Dataset Pipeline         [x]
Stage 4 — Transformer Implementation [x]
Stage 5 — Training Pipeline        [x]
Stage 6 — Real Training            [~] (full 100k small.yaml run live)
Stage 7 — Inference                [x]
Stage 8 — Evaluation + Documentation [ ]
```

**Current status:** Stages 1-7 complete (inference built before Stage 6 per user's milestone reorder). Rule 24 tiny-overfit passed (loss to 0.039). Stage 6 full training on small.yaml is running in the background (see Stage 6 section below); chat-test progress after checkpoints.

---

## What Was Completed Today (2026-08-27)

1. ✅ Created full project directory structure (47+ files)
2. ✅ Created pyproject.toml with dependencies
3. ✅ Created 3 YAML configs: debug.yaml, small.yaml, medium.yaml
4. ✅ Created .gitignore (comprehensive)
5. ✅ Created README.md with project overview
6. ✅ Created data/README.md with provenance template
7. ✅ Wrote proprietary LICENSE.md under Moiz Baloch
8. ✅ Renamed AGENTS.md.md → AGENTS.md, CONTEXT.md.md → CONTEXT.md
9. ✅ Created HF repo (igmoiiz/AtlasLLM, private) and added as git remote
10. ✅ Deleted notebooks/ directory, created 3 replacement scripts
11. ✅ Created DOCUMENTATION/ folder with 10 documentation files
12. ✅ Updated README.md to reflect all changes

### Stage 1 — Environment Setup (completed this session)

13. ✅ Fixed `pyproject.toml` — added `[tool.setuptools.packages.find]` (unblocked editable install) and corrected `license` to match proprietary LICENSE.md
14. ✅ Deleted `.venv` (127 MB freed) per user instruction — system Python 3.14.3 is canonical
15. ✅ Installed all deps via `pip install -e ".[all]"` (~390 MB on disk; C: free 77.4 GB)
16. ✅ Verified: torch 2.12.0+cu126 CUDA enabled, GPU matmul OK (GTX 1070)
17. ✅ Verified: tokenizers, datasets, tensorboard, matplotlib, pytest, ruff all import
18. ✅ `ruff check .` — clean (fixed 2 pre-existing issues in placeholder scripts)
19. ✅ `pytest` — runs (0 tests collected; test files are still empty stubs)
20. ✅ Added `.obsidian/` to .gitignore (editor config)

### Stage 2 — Tokenizer (completed this session)

21. ✅ Implemented `tokenizer/vocabulary.py` — special tokens `<pad>/<unk>/<bos>/<eos>` (ids 0-3)
22. ✅ Implemented `tokenizer/tokenizer.py` — `AtlasTokenizer` wrapper (encode/decode/vocab/save/load/from_pretrained)
23. ✅ Implemented `tokenizer/train_tokenizer.py` — BPE training CLI with stats + config-vocab consistency checks
24. ✅ **Design:** char-level BPE, no pretokenizer/normalizer → exact lossless roundtrip; seeded 256-byte alphabet; unseen multibyte chars → `<unk>` (never silently dropped). Rejected ByteLevel (GPT-2 byte table corrupts multibyte chars) and byte_fallback (decode inserts spaces)
25. ✅ Downloaded WikiText-2-raw → `data/raw/wikitext-2-raw/` (immutable); corpus = train+valid in `data/interim/wikitext-2-raw/`
26. ✅ Trained tokenizers: small (16,000 vocab, 2.34M tokens, 12 MB corpus) + debug (1,280 vocab)
27. ✅ Configs: added `tokenizer:` sections; debug vocab 256→1280 (wiki char alphabet ≈1211+specials needs ≥1280)
28. ✅ Tests: 18 passing in `tests/test_tokenizer.py` (roundtrip, special ids, bos/eos, empty, unicode, unk, save/load)
29. ✅ `ruff check` clean; data provenance documented in `data/README.md`; `DOCUMENTATION/tokenizer.md` updated
30. ✅ Trained models saved to `tokenizer/model/small` and `tokenizer/model/debug` (git-ignored, reproducible via CLI)

### Stage 3 — Dataset Pipeline (completed this session)

31. ✅ Implemented `data_pipeline/dataset.py` — `TextDataset(torch.utils.data.Dataset)` memory-maps uint16 .bin; non-overlapping contiguous shifted windows (input `t0..t_{T-1}`, target `t1..t_T`); `len = (n-1)//T`
32. ✅ Implemented `data_pipeline/preprocessing.py` — `tokenize_to_bin` (whole-file encode → uint16, overflow guard) + `build_processed_data` (writes train/val/test .bin + `meta.json` with vocab/context/per-split counts/tokenizer path/created) + CLI (reuses `TextDataset.__len__` for sequence counts — no duplicated math)
33. ✅ Implemented `scripts/inspect_dataset.py` — verify .bin + meta.json (was an empty stub)
34. ✅ Configs: `data:` — added `test_path` + raw text sources (`train/val/test_text`); debug splits moved to `data/processed/debug/` (**different tokenizer/context ⇒ separate bins**, prevents clobbering small)
35. ✅ Built datasets: small (16k vocab, ctx 256) train 2.12M/val 219k/test 259k tokens; debug (1280, ctx 32) train 6.91M/val 724k/test 818k
36. ✅ Verified end-to-end: DataLoader batch shapes `[8, 256]` long, next-token shift OK, ids < vocab
37. ✅ Tests: 29 passing (11 new in `tests/test_dataset.py` — window math, shift contract, arbitrary index, T=1, empty/too-short, missing file, bin==encode, meta.json, roundtrip through dataset)
38. ✅ Gotcha: `python -m pkg.sub` fails (runpy RuntimeWarning) if `__init__.py` imports the target submodule — `data_pipeline/__init__.py` re-exports only `TextDataset` (mirrors tokenizer package)
39. ✅ `ruff check` clean; `data/README.md` + `DOCUMENTATION/dataset.md` synced (cleaning pipeline documented as deferred for Phase-2 corpora)

### Stage 4 — Transformer Implementation (completed this session)

40. ✅ `model/config.py` — frozen `ModelConfig` dataclass (vocab_size, context_length, d_model, n_layers, n_heads, d_ff, dropout, bias) + validation (n_heads divides d_model, positivity, dropout range) + `from_dict` for YAML `model:` sections; unknown fields rejected
41. ✅ `model/normalization.py` — LayerNorm from explicit tensor math (population variance, learns gamma/beta; no nn.LayerNorm)
42. ✅ `model/attention.py` — MultiHeadCausalAttention: Q=XWq/K=XWk/V=XWv, scores = QKᵀ/√d_k, explicit triu -inf causal mask, softmax, concat + Wo; dropout on probs + residual
43. ✅ `model/feed_forward.py` (GELU), `model/embeddings.py` (TokenEmbedding), `model/positional_encoding.py` (learned pos emb), `model/transformer_block.py` (pre-norm: x = x + attn(ln1(x)); x = x + ffn(ln2(x)))
44. ✅ `model/atlas_llm.py` — AtlasLLM (embed + pos → N blocks → ln_f → lm_head(no bias)); pure: tensors in, logits out; rejects seq > context_length
45. ✅ `training/loss.py` — `lm_cross_entropy` flattens any [.., V] logits vs targets, `ignore_index` for padding (unused)
46. ✅ Tests: 53 passing (24 new: attention output shape, causal invariance at attention + model level, numerical match vs naive per-head reference, grad flow, per-head splits, single-token, model shapes, loss = log V on uniform logits, loss floor with perfect pred, state_dict roundtrip = checkpoint reload, deterministic seed init, context-length guard, pos-emb learnable/differing, no weight tying, config validation)
47. ✅ Gotchas: torch RNG consumed by forward — seed BEFORE construction AND reuse input tensor in tests; loss must accept 2D logits too
48. ✅ GPU smoke (small config): params 12,982,784 (13M); loss drops 9.83→9.43 over 2 steps; AdamW step works; peak GPU 267.6 MB; logits [2,128,16000]
49. ✅ Corrected stale "~5.5M" estimates in architecture.md + AGENT_CONTEXT → measured 13M (~5.5M assumed weight tying or smaller head)

### Stage 5 — Training Pipeline (completed this session)

50. ✅ `training/scheduler.py` — `lr_prefactor(step, warmup, max)` pure function (linear warmup → cosine to 0); `build_lr_scheduler` = LambdaLR wrapper; 6 property tests
51. ✅ `training/checkpoint.py` — single-file `Checkpoint` dataclass; `save_checkpoint` atomic (.tmp + rename); `load_checkpoint` weights_only=True, restores model/optimizer/scheduler in place; raises FileNotFoundError on missing file
52. ✅ `training/trainer.py` — `Trainer` owns the loop: AdamW (betas (0.9,0.95), eps 1e-8), warmup+cosine via config, grad clip, per-epoch reseeded shuffle (seed+epoch), evaluate() (no-grad, capped max_val_batches), best.pt on val improvement, last.pt periodic (+final), metrics.jsonl + console + optional TB; resume no-op guard
53. ✅ `training/train.py` CLI — `--config/--resume/--steps`; device auto→cuda/cpu; dtype map; run dir `checkpoint.dir/run_<ts>/` with config.yaml copy + `reproducibility.json` (seed/model/training/data/tokenizer/torch/cuda/python/hardware/dataset_windows — rule 25)
54. ✅ Configs: added `logging.max_val_batches` (debug 50, small/medium 200) + `logging.tensorboard` (small true, others false); NO `min_lr_ratio` field — scheduler decays cosine to 0, so the field would be dead config (rule 12)
55. ✅ Gotchas: LambdaLR bakes an implicit step at construction (peak LR sits at step-1 index); AdamW state_dict contains `momentum: None` → test helper must handle None; resuming a finished grid → don't print 0.0→0.0, explicit no-op message
56. ✅ Tests: 64 total (11 new: 6 scheduler + 3 checkpoint + 2 trainer incl. resume-continuation test)
57. ✅ GPU debug run (real data, 1280 vocab): loss 7.29→5.04 (ln1280=7.16 floor), best val 4.84, warmup/cosine lr trace visible, tok/s ~4000, 20MB GPU; resume from step-99 ckpt → ran, best val improved
58. ✅ Rule 24 tiny-overfit: 512-token stream memorized → loss 7.27→0.039 (300 steps, GPU); full path (dataset→tokenizer→model→loss→optimizer→backward) proven. PREREQUISITE MET; Stage 6 (real training) is authorized

---

## Stage 7 — Inference Engine (DONE: `67ad83e`, fix `88c99b7` — pushed)

**Milestone reorder (user request):** build inference BEFORE Stage-6 real training so the model can be manually tested by asking questions after every training session. Commit + push after this stage (fail-safe pattern unchanged).

59. ✅ `inference/sampling.py` — `greedy(logits)` (argmax); `sample_next_token(logits, temperature, top_k, top_p, rng)` batch-friendly; temp 0.0 == greedy, temp<0/top_k<1/top_p∉(0,1] raise; top-k via -inf mask, top-p nucleus (keep top id always) via scatter + renormalize
60. ✅ `inference/kv_cache.py` — `KVCache(n_layers)` storage only: full `[B,H,T,hd]` K/V per layer, `append`, `update(pairs)`, `pairs()` (None for never-seen layers), `length()`, `reset()`
61. ✅ `model/` KV-cache support (training path untouched, all old tests green):
    - `attention._attend(x, past_key, past_value)` → `(out, k, v)`; public `forward(x)` and `forward_with_cache` wrappers
    - **Mask bug caught by tests:** cached queries occupy rows `[P, P+t)` of the (P+t)² causal matrix → slice `triu(...)[p:p+t, :]`, NOT `[:t, :]`
    - `pos_emb(seq_len, device, offset=0)` picks up absolute positions after a prefill; `AtlasLLM.forward(input_ids, past_key_values=None)` → logits-only (old behavior) or `(logits, new_pairs)` (full K/V per layer); validates pair count + context bound
62. ✅ `inference/engine.py` — `InferenceEngine(model, tokenizer, device)`; `from_checkpoint(checkpoint_path, config=None, tokenizer=None, device)` (config = yaml path|dict|ModelConfig; tokenizer resolved from explicit arg → config `data.tokenizer_path` → ckpt config — needed because Stage 5 checkpoints store `config={}`); vocab-mismatch guard (tokenizer ≤ model); `generate()` → `Generation(text, token_ids, finished_reason ∈ max_len|eos|stop_string)`; `stream()` yields decoded chunks; `_prepare` truncates to newest `ctx - max_new_tokens` tokens; `_iter_tokens` bounded by context; seed → torch.Generator
63. ✅ **First-token-from-prefill design (another bug caught by tests):** the prefill forward's own last-position logits already predict the first new token; feeding the last prompt token again double-counts it (logits diverged ~2.3 → cached top-1 (1154) ≠ recompute argmax (445)). Sampling `pending` from prefill logits makes cached == full recompute
64. ✅ `inference/generate.py` CLI (`--checkpoint --config --prompt/--max-tokens/--temperature/--top-k/--top-p/--seed/--no-cache`); `scripts/chat.py` interactive streaming REPL (q/quit exits, empty line skipped); `inference/__init__.py` re-exports (generate NOT imported → runpy-safe)
65. ✅ `training/trainer.py`: checkpoints now stash `self.config` (3 save sites) so Stage 6+ ckpts load without `--config`
66. ✅ Tests: 82 total (18 new). Test-design lesson: ±20/−20 one-hot `lm_head` trick is unreliable (argmax = sign of Σh) → engine control-flow tests monkeypatch `inference.engine.sample_next_token` instead; sampling math tested separately
67. ✅ Manual smoke (real debug checkpoint `run_20260827-172944/best.pt`, val 4.7989): `python -m inference.generate` prints continuation; cached vs `--no-cache` identical; chat REPL streams and exits. Output is gibberish — expected at ~110 steps; the point is to watch it improve across Stage-6 training sessions

**Next Session: Stage 6 — Real Training (small.yaml) + manual chat Q/A after training**
1. `python -m training.train --config configs/small.yaml` (13M params; measured ~26k tok/s → 100k steps ≈ 2-2.5 h on GTX 1070, GPU 216 MB)
2. After each training run: `python -m scripts.chat --checkpoint <run>/last.pt` and ask the same questions to watch improvement
3. Monitor overfit via val loss vs train loss; resume with `--resume run_<ts>/last.pt` if interrupted (scheduler restores position correctly — verified live)
4. Do NOT change architecture; only hyperparameters if clearly broken
5. Stage 8 (evaluation) can start once small training produces meaningful checkpoints

---

## Stage 6 — Real Training (in progress)

**Post-Stage-7 fix found here (shipped `88c99b7`):** top-p nucleus combined with top-k was broken. The old code marked `remove[..., 0] = False` on the *rank* axis but then built the scatter source with `torch.where(remove, -inf, scores)` — which indexes *vocab* positions by rank flags. Forced-keep hit vocab token 0, usually already -inf after top-k masking → empty surviving set → softmax NaN → CUDA `input[0] != 0` device assert / `multinomial` "probability tensor contains inf, nan or <0". Fix: do the entire nucleus computation in sorted order (sort scores → softmax → cumsum → keep_rank mask → censor sorted_scores → scatter back). Regression test added (`test_top_k_combined_with_top_p_is_safe_and_contained`); suite grew 82 → 83.

**2000-step verification run** (`checkpoints/run_20260827-195547/`): loss 9.86 → 8.15, best val **8.3788**, GPU 216.6 MB, tok/s ~26k (≈13 steps/s; the old "~4k tok/s" was tiny-model scale). Checkpoints auto-load config (config-stash feature makes `--config` unnecessary post-Stage-7).

**Full 100k run (live since 2026-08-27 ~21:02, PID 2100):** resumed from the 2000-step `last.pt` — scheduler restored at the right position (LR re-entered cosine at 3.00e-4 peak-adjacent), run dir `checkpoints/run_20260827-210202/`. Logs: `%TEMP%\opencode\small_full.out.log` / `.err.log`. Chat-test at checkpoints (every 2000 steps) and after the run; expected uniform floor ln16000 = 9.68 and only-slightly-below-fabric at 2k steps → coherence improves with tokens seen.

**Power cutoff mid-run (~step 24700) + recovery:**
- Process died with the cut; GPU verified idle. `best.pt` (the ONLY recoverable snapshot) = step 13000, val 6.8413 — the run's true best; ~14 min of steps (13001–24700) re-done.
- **Root-cause bug:** periodic `last.pt` NEVER fired in any config — the trainer read `logging.save_every` (trainer.py) while all configs define `checkpoint.save_every`. Existing tests masked it (they only assert last.pt exists at run end, and the run-end save always writes it). Fixed: trainer now reads `checkpoint.save_every` (keeps `logging` fallback) + regression test (`test_save_every_reads_checkpoint_section`) → 84 tests. Commit `7fe6c50`, pushed.
- **Resumed run:** `python -m training.train --config configs/small.yaml --resume checkpoints/run_20260827-210202/best.pt` → new dir `checkpoints/run_20260827-225205/` (PID 804), clean metrics.jsonl, LR restored correctly (2.89e-4 → cosine continuity, verified), train/val back on the pre-cutoff trajectory (val 6.843 @ step 14000 ≈ pre-cutoff 6.841@13000). Periodic last.pt verified live (fired at absolute step 14000). Logs: `%TEMP%\opencode\small_recovered.{out,err}.log`. Future cut cost ≤ 2000 steps (~2.5 min).

**Second power cutoff (~step 21400 in run 225205) + recovery:**
- Resumed from `run_20260827-225205/last.pt` (step 20000, periodic save fired correctly; only ~1400 steps lost). Verified `last.pt` contains step 20000 with no `.tmp` debris.
- Relaunched: `python -m training.train --config configs/small.yaml --resume checkpoints/run_20260827-225205/last.pt` → **live run** `checkpoints/run_20260827-231105/` (PID 8224, logs `%TEMP%\opencode\small_resume3.{out,err}.log`). RESUMED AT 20K, NOT 13K (best.pt) — so it continues past the old best. By step 30k: train loss ~4.8 falling, val ~7.07 (drifting up from 6.84 best at step 13k → mild overfit signal, tracked in docs/training.md). LR 2.39e-4, cosine position correct. GPU 216.6 MB, ~20-28k tok/s.
- **Resume gotcha:** each resume makes a NEW `run_<ts>/` dir; `best.pt` in it starts tracking from the resume point. Historical best (6.8413 @ 13000) lives in `run_20260827-210202/best.pt` — preserved if a final chat-test uses that instead.

**Docs overhaul (commit `a686c5d`, pushed):**
- Rewrote README + all `DOCUMENTATION/*.md`. Added a "For a beginner" section to every doc, honest status ("Done, tested" vs "PLANNED" for the stub packages), cross-links (every page links to index + neighbors; verified all links resolve), removed fabricated numbers (README ~5.5M params → measured 13M; hardware.md invented ~200k tok/s → measured ~26k; experiments.md invented comparison table → placeholders), removed em/en-dashes per user's no-AI-slop rule. Marked evaluation/safety/harness/monitoring as stubs (they truly are: empty .py files).

---

## Overfit Diagnosis and Data Upgrade (2026-08-28)

### The problem: WikiText-2 is ~50x too small for a 13M-parameter model

The full 100k-step small.yaml run finished as a clean baseline (run `run_20260827-231105/`, PID 8224):
train loss 3.68, **val loss 7.49** at step 100k. The gap (3.8 nats) is severe, monotonic
overfitting, and it was present long before the end:

- Val loss bottomed at **6.8413 (step 13,000)** then climbed every eval: 6.97 (20k) → 7.07 (30k)
  → 7.20 (40k) → 7.26 (50k) → 7.32 (58k) → 7.49 (100k).
- Train loss kept falling (4.09 @ 58k → 3.68 @ 100k) — textbook memorization.

**Root cause is arithmetic, not a hyperparameter bug:** `train.bin` holds **2,116,813 tokens**
(corpus ~12 MB) while the model has **12,982,784 parameters** (~6.1 tokens/parameter;
Chinchilla-scale would want ~20+). The 100k-step run processes 8×256 = 2,048 tokens/step =
**204.8M tokens = ~97 epochs over the 2.1M-token corpus.** No dropout/LR/wd tweak fixes a
~97-epoch memorization run; the model simply needs ~50x more data.

### The fix: WikiText-103 (same source family, ~108M train tokens)

- Downloaded raw WikiText-103 (`Salesforce/wikitext`, config `wikitext-103-raw-v1`) →
  `data/raw/wikitext-103-raw/{train,valid,test}.txt` (train 538 MB, 1.8M rows; valid ~1.0 MB;
  test ~1.2 MB). Provenance added to `data/README.md`.
- Same model/schedule as small.yaml, only data + tokenizer paths changed →
  new config `configs/wikitext103.yaml`.
- **Tokens:** train **107,946,880** / val 224,705 / test 258,166 (16k BPE, ctx 256).
  Same 100k-step budget ≈ **1.9 epochs** over the train set — a healthy pretraining regime.

### Problems encountered and their fixes (all committed)

1. **BPE tokenizer OOM on the full corpus.** `tokenizer/train_tokenizer.py` trains with NO
   pretokenizer (char-level, lossless roundtrip by design). A single `train_from_iterator`
   pass over the 539 MB concat corpus ballooned to 22+ GB RAM — was heading for an OOM kill.
   **Fix (config-level):** train the 16k vocab on `corpus_sample.txt` = every 10th line of
   `corpus.txt` (1/10 systematic sample, ~54 MB). A 16k vocabulary is statistically identical
   for this text domain; documented in `configs/wikitext103.yaml`. The tokenizer trained in
   ~154 s and produced sensible top tokens (`and `, `to `, `. \n`, `in `, ...).
2. **Whole-file encode failed.** `data_pipeline/preprocessing.py` read the entire 538 MB file
   and called `tokenizer.encode()` once → Rust `memory allocation of 8612709328 bytes failed`.
   **Fix (code, all corpus sizes benefit):** `tokenize_to_bin` now streams the file in
   100,000-char chunks, encoding each separately and appending uint16 to the .bin. Peak memory
   is flat. Cost: one token-merging boundary artifact per chunk (~1 token per 100k chars) —
   negligible. Same numeric overflow guard kept. All 84 tests still pass.
3. **Data-source availability.** The classic s3 URL (`.../wikitext/wikitext-103-raw-v1.zip`)
   returns 301 with no Location (dead). HuggingFace LFS cdn was unreachable in one probe, but
   the `datasets` streaming path (`Salesforce/wikitext`, `wikitext-103-raw-v1`) worked — one
   transient read timeout auto-retried and succeeded. Internet works for HF datasets; direct s3
   legacy links do not.

### Trainer throughput and VRAM on the new run (measured on launch, before stop)

`checkpoints/wikitext103/run_20260828-011005/` (PID 15928, stopped at my request so the user
could game/sleep): at step ~900/100k, train loss 8.61 (ln16000=9.68 floor; within warmup LR
2.7e-4), 27.5k tok/s, GPU 216.6 MB, grad_norm ~0.46. Startup is entirely healthy.

### Next steps (deferred — user asked to stop and free resources)

1. Relaunch: `python -m training.train --config configs/wikitext103.yaml` (fresh run, no resume
   needed; the early stop left no useful state to continue from, but `last.pt` IS preserved at
   `checkpoints/wikitext103/run_20260828-011005/last.pt` if preferred — resuming would inherit
   its LR/scheduler position at ~step 900).
2. Expected runtime: 100k steps ≈ 2.2 h at ~26k tok/s, GPU 216.6 MB — fits the GTX 1070 easily
   and is short enough to run overnight or during a work block.
3. Watch val at the first evals: expectation is val falls through the run (train ~near-pareto
   on 108M tokens, NOT a memorize split like the 2.1M-token run).
4. Skip chat-test until at least ~25-50k steps; the model is far from coherent early.
5. Once this run completes: full eval suite (Stage 8) against a checkpoint with a real
   learning curve, and compare val-PPL vs the WikiText-2 run for the docs' "what not to do"
   section.

---

## Stage 6 Complete — WikiText-103 Training Finished + Stage 8 Evaluation Built (2026-09-05/06)

### The training run (overfit fix verified end-to-end)

Run `checkpoints/wikitext103/run_20260905-194750/` (launched 21:47, fresh, no resume)
then resumed as `run_20260905-215250/` after a power cut at step ~31,100. Final state
at 100k steps in `run_20260905-215250/` (last.pt + best.pt + metrics.jsonl + config.yaml
+ reproducibility.json):

- **Final train loss 5.22, final val loss 5.16 (held ~5.162 plateau from step 95k).**
- Val trajectory: 9.85 @ 0 -> 8.21 @ 1500 -> 5.70 @ 30k -> 5.33 @ 60k -> 5.16 @ 100k.
  Monotonic down with a clean plateau - the opposite of the WikiText-2 run, which
  bottomed 6.84 @ 13k then rose to 7.49. The overfit fix is proven.
- Throughput ~25k tok/s, GPU 216.6 MB, LR warmup 1000 -> cosine decay to ~0.
- Power cut recovery: resumed from `last.pt` at step 30,000 (`--resume
  checkpoints/wikitext103/run_20260905-194750/last.pt`), only ~1,100 steps lost
  (~3 min). `best.pt` in the old run was truncated by the power cut mid-write
  (read fails, same file size as last.pt) - harmless, never loaded; the resume
  run's best.pt was recomputed from scratch. Periodic `last.pt` fired correctly
  (the save_every=2000 fix from the earlier power-cut recovery held up).

### Stage 8 evaluation (built, tested, run)

New `evaluation/` package (reuses `training.loss.lm_cross_entropy`,
`data_pipeline.dataset.TextDataset`, `inference.engine.InferenceEngine`,
`training.train.resolve_device` - no duplicated logic):

- `evaluation/perplexity.py` - `evaluate_loss` (mean per-token CE over a loader)
  + `perplexity` (exp). 
- `evaluation/memorization.py` - `evaluate_memorization` returns train/heldout loss,
  gap (heldout - train), and ppl. Positive gap = the memorization signature.
- `evaluation/generation_eval.py` - `probe_generation` runs fixed prompts through
  the engine (the established "same questions" protocol) and returns records.
- `scripts/evaluation.py` rewritten from placeholder to a thin CLI: loads a
  checkpoint, measures val/test loss + ppl, the train-vs-val memorization gap,
  and generation probes; `--out` writes a JSON report.
- Tests: `tests/test_evaluation.py` (8 new), suite 84 -> 92, all pass.

Measured on `run_20260905-215250/last.pt` (via the new CLI):

| Metric | Value |
|---|---|
| val loss / ppl | 5.162 / 174.5 |
| test loss / ppl | 5.106 / 165.0 |
| memorization gap (train 5.18 vs val 5.16) | **-0.02 nats** (no memorization) |

The gap went from **+3.8 nats (WikiText-2)** to **~0 (WikiText-103)** - the measured
"what not to do" vs "healthy" pair for `DOCUMENTATION/experiments.md`.

### Chat-test (visible terminal, `inference.generate`)

Fixed 5-prompt suite on `last.pt`. Output is fluent-looking but factually void
Wikipedia-style prose (e.g. "The capital of France ised a campaign against British
trade...", "The Earth orbits the Sun becauseularitated its disappointment.").
It learned Wikipedia structure (section headers "== Taxonomy ==", "The type
specimen was first discovered in 1951") but no factual knowledge - expected for a
13M base model at 1.9 epochs, and NOT an instruction-tuned model. Coherence is far
beyond the 2k-step gibberish from earlier sessions (Stage 6 milestone regression
check).

### What's next (parked, for next session)

1. Manual/adversarial step: evaluate failure modes (repetition loops like "Nationals/
   GDC" seen in chat-test), then decide SFT/instruction data for AtlasLLM-Instruct.
2. The full automated data pipeline (DATA_PIPELINE.md): registry, adapters,
   filtering, dedup, mixing, shards, manifests - starting with the TinyStories
   debug source, then FineWeb-Edu mixture for AtlasBase. This unlocks real
   pretraining beyond the WikiText-103 baseline.
3. Extend the experiment grid (configs/experiments/) now that scripts/evaluation.py
   gives a real comparison CLI.

---

## User Preferences

- Clean, well-documented project
- Scripts over notebooks
- CLI-driven workflow
- Proprietary license with strict terms
- Realistic about model capabilities (not claiming ChatGPT-level)
- Educational focus — understanding > performance
- Will scale to Medium after Small (13M, measured) works

---

## Next Session: Stage 6 DONE (WikiText-103) -> Stage 8 done, data pipeline next

1. Stage 6 complete: `run_20260905-215250/` (last.pt, val 5.16) is the milestone
   checkpoint. Stage 8 evaluation built (evaluation/ package + CLI + tests).
2. Bigger data (OpenWebText/other) is NOT needed for the baseline - the WikiText-103
   val curve plateaued healthy at 5.16. Next data work is the DATA_PIPELINE.md
   automated pipeline (TinyStories debug source -> FineWeb-Edu mixture).
3. Model is a base LM (not instruction-tuned); expect factually void output.
4. Do NOT change architecture; the next training stages are SFT/instruction data
   decisions, then AtlasLLM-Instruct.
5. If further pretraining runs land, re-run `scripts/evaluation.py` to compare
   perplexity/memorization/generation across checkpoints.

---

## Session 2026-09-12/13: ATLASBASE V1 TRAINED - first real pretraining run (fineweb-edu single source)

Milestone: the first real AtlasLLM pretraining reached max_steps=95,000 cleanly
(~1.06 epochs / 186M train tokens) on the new AtlasBase-v1 corpus, and the final
checkpoint was formally evaluated.

### What was done

- **AtlasBase-v1 corpus** (Base tier, contiguous milestone of DATA_PIPELINE.md):
  ran the automated pipeline on a *single* HF source `HuggingFaceFW/fineweb-edu`
  (no mixture machinery yet) - streamed first 200,000 train rows (979.6 MB raw cache),
  kept 199,957 after filters (1 duplicate, 42 unknown-language), tokenizer trained on
  the 1/10 corpus sample (88 MB / 17,975 docs), binned 186,058,386 / 10,062,577 /
  11,013,884 tokens (16k BPE, ctx 256). Config: `configs/atlasbase.yaml`.
- **Training**: proven 13M "small" geometry (d256, 6 layers, 8 heads, batch 8,
  lr 3e-4 warmup 1k, cosine to 95k). First segment `run_20260912-211829` (steps
  0-82,000). A power cut corrupted `last.pt` at 82k (written mid-crash) but
  `best.pt` at the same step survived intact; resumed via
  `--resume run_.../best.pt` into continuation `run_20260912-232905` (82,001-94,999).
  Val loss descended monotonically: 5.432@82k -> 5.427@84k -> 5.424@86k ->
  5.421@88k -> 5.419@90k -> 5.418@92k -> 5.4174@94k; `last.pt` at 94,999.
- **Evaluation** (`scripts.evaluation`, reports/data/AtlasBase-v1/eval_final.json):
  val 5.4174 / ppl 225.29, test 5.4123 / ppl 224.15, memorization gap +0.02 nats
  (train 5.3972 vs val 5.4174) - generalizes, does not memorize. Generation at
  13M params is structurally fluent but not knowledgeable; ppl > the WikiText-103
  174 baseline is domain entropy (web vs encyclopedia), not regression.
- Recorded in DOCUMENTATION/experiments.md comparison table + `data/README.md`
  provenance, committed + pushed.

### Interruption lessons (validated again in production)

- `last.pt` writing precisely during a power cut can produce a truncated file;
  `best.pt` (written at the same step) survived and resumed identically - both
  are full model+optimizer+scheduler+step bundles, interchangeable for `--resume`.
- Post-boot resume after an interruption: pick the newest intact checkpoint
  (try `last.pt`, fall back to `best.pt`), run
  `python -m training.train --config <cfg> --resume <ckpt.pt>` in a visible window.
- Resumed training exact-continues (LR curve, val curve unchanged) even though
  the new segment starts a fresh `run_<timestamp>/` dir.

### Notes / gotchas

- fineweb-edu first streaming connection takes ~3 min (large parquet dataset);
  subsequent acquire uses the cached `records.jsonl`.
- Training throughput collapses to ~5-13k tok/s when the GTX 1070 is shared with
  gaming (vs a clean ~28k tok/s) - expected, harmless to the run.
- `--stage` accepts exactly one stage; chaining `--stage acquire --stage process`
  silently runs only the second.

### Next steps

1. Decide AtlasBase-v2 direction: more tokens (extend past 1 epoch) vs more data
   (fineweb-edu full mix with Wikipedia/books/tech per DATA_PIPELINE.md) vs move
   to SFT/instruction data for AtlasLLM-Instruct.
2. Manual/adversarial eval of the AtlasBase run (repetition loops, coherence,
   knowledge probes) - generation is fluent-but-empty at 13M, typical of scale.
3. Extend the experiment grid now that the full pretraining path is proven.

---

## Session 2026-09-12: DATA PIPELINE DONE — AtlasTiny built + Rule-24 gate passed

### What landed

- **Automated data pipeline** (`data_pipeline/`) implemented and committed:
  `sources.py` (HF acquire → records.jsonl cache), `documents.py` (normalize /
  language / quality / dedup / sample / 90-5-5 split → interim JSONL + stats),
  `packing.py` (`pack_split` → uint16 `.bin`, `write_meta`), `manifest.py`
  (`validate_bin` / `validate_meta` / `build_manifest` / `write_reports`),
  `pipeline.py` (resumable orchestrator: acquire→process→tokenizer→tokenize→
  finalize; standalone `--stage finalize` reconstructs provenance + bin paths
  from config + persisted stats). CLI: `python -m data_pipeline.pipeline
  --config configs/<name>.yaml [--stage X] [--force]`. 21 pytest tests green,
  ruff clean. Full suite 113 passed.
- **AtlasTiny-v1** built (config `configs/tinystories.yaml`): 199,955 docs
  acquired from `roneneldan/TinyStories`, 197,555 kept after 2,400 dedup, 16k BPE
  tokenizer trained on a 1/10 corpus sample (162 MB full corpus risks >32 GB RAM;
  ~16 MB sample is equivalent — same fix as WikiText-103). Tokens 22.9M train /
  1.26M val / 1.28M test @ ctx 256. Manifest + report under `reports/data/AtlasTiny-v1/`.
- **Rule-24 gate passed** (`configs/overfit-tinystories.yaml`, slice run
  `checkpoints/tinystories-overfit/run_20260912-194102/`): train loss 9.856 →
  0.247, memorization gap **+13.55 nats** (val 13.80) — decisive memorization on
  a 300k-token slice @ ~68 epochs proves dataset→tokenizer→model→loss→optimizer→
  backward works before any pretraining.
- Full AtlasTiny run `checkpoints/tinystories/run_20260912-192907/last.pt`:
  8k steps (~1.4 epochs), train 5.80 / best val 5.93 / test ppl 385, memorization
  gap ~0, coherent TinyStories-style generation (proves the new corpus trains
  healthily too).
- Committed + pushed to `main` (`62e5d84`).

### Notes / gotchas

- Background scheduling: run long jobs with `Start-Process python -u ... -WindowStyle
  Hidden -RedirectStandardOutput <log> -RedirectStandardError <log>.err`; the tool
  wrapper prints `Unknown: ChildProcess.kill` but the process DOES start. Use `-u` —
  plain `python` buffers stdout and the log stays empty while running.
- Standalone `--stage finalize` must rebuild `bin_paths` from `config["data"]`
  and `sources`/`source_stats` from registry + persisted stats (empty ctx).
- Full-corpus 16k BPE training OOM-crashed the background pipeline silently (no
  stderr traceback); the 1/10 corpus sample avoids it.

### Next steps

1. AtlasBase pretraining: build the FineWeb-Edu mixture through the same pipeline
   (add registry entries + adapters), decide model size/schedule, then real
   pretraining on the GTX 1070.
2. Manual/adversarial eval of the AtlasTiny run (repetition loops, coherence)
   before deciding SFT/instruction data for AtlasLLM-Instruct.
3. Extend the experiment grid (`configs/experiments/`) now that evaluation CLI
   exists — AtlasTiny is a cheap, fast corpus for depth/width sweeps.

---

## Session 2026-09-13: AtlasBase-v1 trained/evaled → v2 capacity step launched

### Diagnostics (evidence → decision)

- **AtlasBase-v1 training completed** (95k steps, 13M params, val 5.4174, test
  ppl 224, memorization gap +0.02 nats). Survived a power cut: `last.pt` mid-write
  corrupted, `best.pt` intact → `--resume checkpoints/atlasbase/run_20260912-232905/best.pt`
  finished 82k→95k cleanly. Final checkpoint dir:
  `checkpoints/atlasbase/run_20260912-232905/` (`last.pt` step 94,999, `best.pt` step 94,000).
- **New shared metric** `evaluation/repetition.py::repetition_score(text, n=4)`
  (moved out of `scripts/adversarial_eval.py`, DRY) — fraction of tokens inside a
  repeated n-gram window; 0=novel continuation, ~1=loop.
- **`scripts/sampling_sweep.py`** — temp × top-p grid ({0.1,0.3,0.5,0.7,0.9} ×
  {0.8,0.9,0.95}, top_k 50, seed 42) on a 6-prompt fixed suite @ 200 tokens.
  **Finding: repetition is a temperature artifact with no sweet spot.** Low T
  (0.1–0.3) loops hard (rep 0.82→0.38); high T (0.7–0.9) kills repetition (→0.000)
  but the scorecard proves the output is *diverse gibberish* (invented words /
  topic drift), not coherence. Editing this dict key bug: per-prompt keys were
  the first word ("The" collided across prompts) → fixed to index keys.
- **`scripts/scorecard.py`** — manual-test rubric, same fixed prompt suite at
  T=0.8 (the chat default). Metrics computed on **generated-only** tokens (earlier
  bug: on_topic always 1.0 because prompt echo dominated; fixed via
  `generated_text()` slicing token_ids after the prompt). Per-prompt: repetition,
  prompt_echo, on_topic, fact_hit, finished_reason + full transcript.
- AtlasBase-v1 manual chat (unseeded, human prompts) showed loops ("Migrat",
  "Dickens") + word-string collapse — worse than the seeded eval (mean rep 0.009)
  suggested → unseeded real usage is harsher than seeded probes.

### Verdict

Derailment is **model capacity**, not sampling — no sampling setting rescues a
13M base LM. Manual test outputs (all with rep≈0): "Dyrialoga on Earth",
"Marshire", "Crowmed Best Best Best", "your sponge from the face" — fluent
skeleton, empty facts, zero echo. Scoring the failure as capacity → **AtlasBase-v2
= capacity step, reuse the v1 corpus.**

### AtlasBase-v2 (config `configs/atlasbase_v2.yaml`)

- **48M params** (D=512, L=10, n_heads 8, d_ff 2048, ctx 256, vocab 16k) vs v1's
  13M — a 3.7x capacity step with the *same* corpus/tokenizer (A+B: more data).
- LR 3e-4 → 2e-4 for the param growth; batch 8, 95k steps, fp32, grad clip 1.0,
  warmup 1k, AdamW wd 0.1 — all other v1 settings unchanged.
- **Measured on the GTX 1070** (Rule 30, measure-first): D=512/L=8: 41.7M, 165ms/step,
  1.84GB; D=512/L=10: 48M, 199ms/step, ~2.5GB; D=512/L=12: 54M, 235ms/step — all
  fit 8GB (batch 8 ctx 256 fp32); picked L=10 → ~5.5h wall for 95k steps.
- **Smoke run passed** (400 steps): 9.84 → 8.60, VRAM 752MB peak, checkpoints
  written, clean. Smoke run dir deleted after validation.
- **Expected:** val loss may not beat v1's 5.4174 (same tokens, more capacity);
  the win that matters is scorecard coherence. Checkpoint dir
  `checkpoints/atlasbase_v2/`, resume via `--resume .../run_<ts>/last.pt`.
- **Launch:** `python -m training.train --config configs/atlasbase_v2.yaml`
  (user runs in a visible terminal for Ctrl+C pause / gaming).

### Committed + pushed (`4b4e4b4`)

- `feat: sampling sweep + manual scorecard; shared repetition metric`

### Next steps

1. **AtlasBase-v2 training underway** → on completion run the identical
   sweep + scorecard on v2 and compare v1 vs v2 head-to-head.
2. If v2 val loss stalls (data-limited at 186M tokens / 48M params ≈ 3.9
   tok/param, far under the ~20 Chinchilla target): follow-on **A = more
   tokens** (full FineWeb-Edu mixture from DATA_PIPELINE.md, multi-epoch).
3. Then SFT → AtlasLLM-Instruct.

---

## Session 2026-09-15/16: ATLASBASE-V2 TRAINED + EVALUATED — capacity step validated

### Training (95k steps, five power cuts)

- Training ran across 5 power-cut interruptions and resumed cleanly every time
  via `--resume .../last.pt` (or `best.pt` when last.pt was the truncated
  victim). Exact continuation every time (new `run_<ts>/` dir, first logged
  step = resume step + 100). Final run dir:
  `checkpoints/atlasbase_v2/run_20260915-201403/` — `last.pt` + `best.pt` both
  intact at step 94,999 (final step).
- Resume chain: 3000 → 26000 → 28000 → 65000 → 86000 → 94999 (best.pt used
  twice, at cuts #3 and #5). Throughput 3–10k tok/s depending on gaming.
  Loss healthy overall (no reset observed on resume).

### Results (reports/data/AtlasBase-v2/)

| Metric | v1 (13M) | v2 (48M) | Δ |
|---|---|---|---|
| Val loss (best step) | 5.4174 @ 94k | **4.8282 @ 94.9k** | −0.59 |
| Val ppl | 225.3 | **125.0** | −44% |
| Test ppl | 224.2 | **126.5** | −44% |
| Memo gap | +0.02 nats | +0.04 nats | healthy |

- **Eval:** `python -m scripts.evaluation --checkpoint .../run_20260915-201403/best.pt`
  — val 4.8282 / test 4.8403 / gap +0.04 (train 4.7897). Note: the eval script
  needs `reports/data/AtlasBase-v2/` to exist before `--out` writes there
  (FileNotFoundError otherwise).
- **Sampling sweep** (`sampling_sweep.json`): v2 repetition vs temperature tracks
  v1 at low T (0.82 @ T=0.1) but stays higher at T=0.7–0.9 (0.05–0.22 vs v1's
  0.006) — v2 repeats *real learned phrases*, v1's near-zero was gibberish
  novelty. Repetition is only meaningful once fluency exists.
- **Scorecard** (`scorecard.json`, T=0.8): rep 0.00–0.05 on all six prompts.
  Qualitative leap: real English, dates, structure, list formatting — no
  invented words anywhere ("Dyrialoga"/"Marshire"/"Crowmed" gone). Facts remain
  empty/confidently wrong (France→British colonies; cat→heart-attack advice).

### Verdict

Capacity step **worked for what it targeted**: the diagnosed failure was
derailment into invented-word gibberish — gone. What remains (facts, T=0.8
unseeded loops) is the **data limit**: 186M tokens / 48M params ≈ 3.9 tok/param
vs ~20 Chinchilla. Confirmed the A/B/C prediction: A (more tokens) is the next
step, not more capacity.

### Fresh gotcha (stronger than the seeded-eval one)

Seeded eval (sweep/scorecard, seed 42) shows rep ~0.01–0.05 on v2, but an
unseeded manual chat **still produced a hard loop** ("The Lord and God... yea,
yea, yea...") at T=0.8 → seeded metrics materially understate real-world
derailment even at 48M. Repeat: always cross-check with an unseeded run before
declaring generation health. Candidate fix (not yet implemented): a
no-repeat-n-gram penalty in sampling + optionally raise the chat default T to
~0.9.

### Committed + pushed

- (see git log for the AtlasBase-v2 reports + docs commit)

### Next steps

1. **A = more tokens**: multi-epoch on the existing AtlasBase corpus (cheapest,
   no pipeline work) and/or the full FineWeb-Edu mixture per DATA_PIPELINE.md —
   targets the factual-emptiness limit now that capacity is validated.
2. **Quick UX win (independent of training)**: no-repeat-n-gram penalty in
   `inference/sampling.py` + chat default T → ~0.9, to kill the unseeded loops
   the manual chat exposed.
3. Then SFT → AtlasLLM-Instruct.

## Session 2026-11-07: Phase 0 hardening - harness, safety, monitoring

Goal: make every subsystem real before the 930M-token v3 run. Phases 0.1-0.7
are now committed; 0.8 (docs truth pass) and 0.9 (CI) remain.

### Commits
- 8c6af51 Phase 0.1: delete empty stubs and dead AGENTS-02.md, fix F841.
- c696860 Phase 0.2: no-repeat n-gram ban in sampling. Measured 3/30 unseeded
  runs looped without it, 0/30 with it.
- f7ddcb2 Phase 0.3: `--resume auto` picks the newest readable checkpoint and
  records the resolved path in reproducibility.json.
- 4608673 Phase 0.4: WSD LR schedule (warmup 2k, plateau, 10% cosine tail).
- 96994ce Phase 0.5: harness/ - 36 probes (6 scorecard, 10 adversarial, 20
  factual cloze), whole-word answer matching, per-category repetition, JSON
  reports, relative gate (val ppl +2%, repetition +0.10), cross-seed stress.
  Removed scripts/scorecard.py and scripts/adversarial_eval.py.
- 3a7f1bf Phase 0.6: safety/ - YAML policy (6 input, 4 output rules), filters,
  guardrails, chat --safety, 21 tests.
- bd42616 Phase 0.7: monitoring/system.py (device_info, vram_usage), trainer
  wiring (gpu_memory_mb, new gpu_reserved_mb), scripts/benchmark.py, 8 tests.
  Deleted empty count_parameters.py and broken attention_visualization.py.

### Baseline measured (AtlasBase-v2, reports/data/AtlasBase-v2/)
- val ppl 125.0, test ppl 126.5, answered 3/23 (13%).
- mean repetition 0.140 (adversarial 0.006, factual 0.247; greedy probes loop
  by construction).
- Loop stress, 10 prompts x 10 seeds: ban=4 -> 1/10 over 0.1 (worst 0.118);
  ban=0 -> 8/10 (worst 0.896, adv_mars seed 5). The ban is worth ~10x.

### Hardware measured (reports/data/hardware/bench_atlasbase_v2.json)
GTX 1070, 48M model, context 256, 10 timed steps after 3 warmup:
- B=8: 225.37 ms/step, 9,088 tok/s, 2,142.8 MiB peak, 2,312.0 reserved.
- B=16: 396.99 ms/step, 10,318 tok/s, 3,713.0 MiB peak.
- B=24: 565.40 ms/step, 10,867 tok/s, 5,286.1 MiB peak.
- B=32: 675.60 ms/step, 12,126 tok/s, 6,855.4 MiB peak.
- B=48/64 exceeded 8,192 MiB physical VRAM and did NOT raise OOM: Windows WDDM
  paged to host memory, 9.9 s / 19.7 s per step (1,242 / 832 tok/s). Not usable.
v3 stays at B=8: ~28h pure compute for 930M tokens before interruptions.

### Gotchas
- Windows CUDA overcommits VRAM instead of raising OOM. Never trust a batch
  size whose peak allocation exceeds the device total; compare peak vs total.
- Under WDDM, memory_allocated can exceed the device total, so tests must not
  assert reserved <= total.
- The committed benchmark artifact predates the `spills` flag; it shows the
  same outcome as peak_allocated_mb > total_mb. Rerun the sweep to regenerate.

### Next
1. Rerun the benchmark sweep to regenerate the artifact with spills flags.
2. Phase 0.8 docs truth pass (README, CONTEXT, DOCUMENTATION, test counts).
3. Phase 0.9 GitHub Actions CI (ubuntu, Python 3.12, CPU torch, pytest+ruff).
4. Phase 1: verify wikimedia/wikipedia 20231101.en, implement per-source budget +
   cross-source dedup + weighted interleave, build the 930M-token AtlasBase-v3.
5. Phase 2: 454,102 steps, WSD, 2e-4, B=8 x 256, save every 1000.

## Session 2026-12-25: resume bugs, resumable pipeline, A/B switches (no GPU runs)

GPU was busy with other work; everything below was verified on CPU only.

### Found
- Resume replayed the epoch from batch 0 (fresh `shuffle=True` generator,
  `epoch = 0`). AtlasBase-v2's longest segment was ~37.5k of 90.8k
  batches/epoch -> ~41% of the corpus seen, head batches up to 6x. v1 ~90%.
- `best_val` reset on resume, so a worse post-resume val overwrote best.pt.
- Pipeline caches trusted file existence: an interrupted `.bin`/`corpus.txt`
  would be reused as complete; acquisition restarted from zero on any cut.
- Checkpoint/temp files were renamed without fsync.

### Done (commits on main, not pushed)
- `data_pipeline/dataloader.py` EpochSampler; trainer derives epoch/offset
  from the step; best_val restored. Test proves interrupted == straight run
  (dropout 0; dropout RNG is still not checkpointed).
- Acquisition progress.json + HF `state_dict` resume; atomic + fsynced bins,
  corpus, progress, checkpoints; tokenizer cached only with stats.json.
- Model switches `init`, `tie_embeddings`, `positional`, `ffn` and
  `training.weight_decay_scope`; defaults keep v2 state_dict keys.
- A/B ladder `configs/experiments/ab0..ab4` (20k steps each, not run).

### Open
- Run the ladder (~6.5 h estimate, unmeasured for the variants); consider a
  second-seed ab0 for a noise floor.
- Verify HF stream-state resume on one real parquet-backed source.
- data/raw/atlasbase_v3/fineweb_edu is a pre-fix partial with no
  progress.json; it will be re-downloaded from scratch.
