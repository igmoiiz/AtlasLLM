# Inference Engine

AtlasLLM inference - generating text from a trained model.

## For a beginner

Inference is the act of using a trained model. You give it a prompt ("The capital of France is") and it completes the thought one token at a time. Each step the model looks at everything so far and picks the next token, then the new token is added to the context and the whole process repeats until a stop condition.

Because each step only needs the *new* token's attention state - the earlier words' states are reused - generation is fast. The "KV cache" is exactly that bookkeeping of reused state. Sampling controls how adventurous the model is: low temperature repeats the most likely token, high temperature takes more chances, and top-k / top-p trim the pool of candidates to keep the output in check.

Anything below this line is the technical description. See [index.md](index.md) for the full picture.

## Overview

```
Prompt
  ↓
Tokenizer
  ↓
Token IDs
  ↓
Model Forward Pass
  ↓
Logits [B, T, V]
  ↓
Sampling Strategy
  ↓
Next Token
  ↓
Append to Sequence
  ↓
Repeat until EOS or max_tokens
```

## Generation Strategies

### Greedy Decoding

```python
next_token = torch.argmax(logits[:, -1, :], dim=-1)
```

Always picks the highest-probability token. Deterministic but often repetitive.

### Temperature Sampling

```python
logits = logits / temperature
probs = softmax(logits)
next_token = multinomial(probs)
```

| Temperature | Effect |
|-------------|--------|
| 0.0 | Equivalent to greedy |
| 0.5 | More focused |
| 1.0 | Neutral |
| 1.5 | More random |
| 2.0 | Very random |

### Top-k Sampling

Restrict sampling to the `k` highest-probability tokens:

```python
top_k_values, top_k_indices = torch.topk(probs, k=50)
# Zero out all tokens except top-k
# Sample from the remaining distribution
```

### Top-p (Nucleus) Sampling

Sample from the smallest set of tokens whose cumulative probability exceeds `p`:

```python
sorted_probs, sorted_indices = torch.sort(probs, descending=True)
cumulative = torch.cumsum(sorted_probs, dim=-1)
# Keep tokens where cumulative probability <= p
# Renormalize and sample
```

| p value | Effect |
|---------|--------|
| 0.5 | Very focused |
| 0.9 | Standard |
| 0.95 | Diverse |
| 1.0 | No filtering |

## KV Cache

Without caching, every generation step recomputes attention for all previous tokens:

```
Step 1: compute attention for [t_0]
Step 2: compute attention for [t_0, t_1]
Step 3: compute attention for [t_0, t_1, t_2]
```

With KV caching, only the new token's Q/K/V is computed, and previous K/V are reused:

```
Step 1: compute K_0, V_0 → cache
Step 2: compute K_1, V_1 → append to cache → attend with [K_0, K_1]
Step 3: compute K_2, V_2 → append to cache → attend with [K_0, K_1, K_2]
```

**Performance gain:** ~2-5x speedup for long sequences.

**Memory cost:** Stores K and V tensors for all layers and all previous positions.

## Streaming Generation

Instead of waiting for the full sequence, emit tokens as they are generated:

```
"The"
" cat"
" sat"
" on"
" the"
" mat"
"."
```

Streaming is an inference-engine feature, not a model feature.

## EOS Handling

Stop generation when:

1. `<eos>` token is generated
2. Maximum sequence length is reached
3. User-defined stop sequence is found

## Interface

The engine loads a checkpoint and completes prompts. The tokenizer and model
configuration come from the training config (explicitly via ``--config``, or
from the checkpoint itself for runs trained on Stage 6+ of the pipeline):

```python
from inference.engine import InferenceEngine

engine = InferenceEngine.from_checkpoint(
    "checkpoints/run_20260101-120000/last.pt",
    config="configs/small.yaml",  # optional for Stage 6+ checkpoints
)

output = engine.generate(
    prompt="The capital of France is",
    max_new_tokens=50,
    temperature=0.8,
    top_k=50,
    top_p=0.9,
    seed=42,              # reproducible sampling
    use_cache=True,       # KV cache on by default
    eos=True,             # stop on <eos>
    stop_sequences=("END",),
)
# output.text          -> the full decoded text
# output.token_ids     -> prompt + generated ids
# output.finished_reason -> "max_len" | "eos" | "stop_string"
```

Streaming emits one decoded chunk per generated token via ``engine.stream(...)``
(same arguments as ``generate``).

## CLI Usage

One-shot completion:

```bash
python -m inference.generate \
    --checkpoint checkpoints/run_20260101-120000/last.pt \
    --prompt "The capital of France is" \
    --max-tokens 50 --temperature 0.8 --top-k 50
```

Interactive chat (streaming):

```bash
python -m scripts.chat \
    --checkpoint checkpoints/run_20260101-120000/last.pt
```

Browser chat (stdlib HTTP server, no extra dependencies, CPU by default):

```bash
python -m scripts.web_chat --checkpoint checkpoints/atlasbase_v2/run_20260915-201403/best.pt
# then open http://127.0.0.1:8000
# options: --instruct --safety --device cpu|cuda|auto --host 127.0.0.1 --port 8000 --runs-root checkpoints
```

The page ([scripts/web_chat.html](../scripts/web_chat.html)) has three tabs:

- **Chat** - streams tokens as they are sampled (Stop aborts the request and the
  server stops at the next token), shows model/checkpoint facts, per-response
  stats (prompt/generated tokens, time to first token, tokens/s, context used,
  stop reason), the exact prompt fed to the model and its tokens, and for every
  generated token its probability and the model's top-5 alternatives
  (``InferenceEngine.steps``; raw softmax before temperature/top-k/top-p).
  Each message is an independent prompt: the base model is a completion model,
  ``--instruct`` wraps messages in the SFT template. With ``--safety`` the
  response is filtered whole, so it does not stream and has no token view.
- **Neurons** - one forward pass over a prompt (first 64 tokens): per layer the
  48 most active MLP neurons as a tokens x neurons heatmap, the attention map of
  any head, and residual-stream norms. Captured with forward hooks in
  ``monitoring/inspection.py``; the model code is unchanged.
- **Training** - read-only view of a run under ``--runs-root`` (default: the
  newest ``atlasbase_v3`` run): curves from ``metrics.jsonl`` (auto-refresh
  30 s), per-matrix weight norms, and ``||dW|| / ||W||`` per matrix and per
  output neuron between successive checkpoints. This is checkpoint
  granularity (``last.pt`` is rewritten every save interval), not per step.
  Snapshots live in memory only; one previous ``model_state`` is kept to diff.

Generation is serialized by a lock (one model). The server binds to localhost
and has no authentication; do not expose it with ``--host 0.0.0.0``.

**Reading a live run.** On Windows ``os.replace`` fails while any process has
the target open, and the trainer saves with ``tmp.replace(last.pt)``. So the
server reads checkpoints in one short ``read_bytes`` and parses from memory,
and in a live run (``metrics.jsonl`` written in the last 30 minutes, longer than a validation pass) it only
reads a checkpoint in the minute after it was saved, when the next save is a
full interval away (``monitoring.inspection.safe_to_read``). Pointing
``--checkpoint`` at a live run's ``last.pt`` therefore waits for the next save
before starting.

## Design Decisions

1. **Separate from training** - Inference loads checkpoints without importing
   the training pipeline (AGENTS.md Rule 10); sampling/engine live under
   ``inference/``, the interactive REPL under ``scripts/``.
2. **Composable strategies** - Temperature, top-k, and top-p combine in
   ``sample_next_token``; temperature 0.0 is greedy.
3. **KV cache is default on and verified** - cached stepwise logits must equal
   full recomputation (mask rows are sliced from the *end* of the causal
   matrix because cached queries sit at the newest positions); a prefill's own
   last-position logits sample the first generated token so the last prompt
   token is never fed twice. ``--no-cache`` disables it for debugging.
4. **Streaming is opt-in** - ``engine.stream`` yields chunks without buffering
   the whole continuation.
5. **First token from the prefill** - prefill logits already predict the token
   after the prompt, so the engine samples it directly instead of re-running
   the last prompt token (which would double-count it in the cache).

## Verification

- Greedy always returns the argmax; temperature 0 == greedy; top-k=1 forces
  the top id; tight top-p keeps only the dominant token.
- Stepwise cached decoding equals full recomputation to 1e-5 per logit.
- Cached and non-cached generation produce identical tokens/text (same seed).
- Long prompts are truncated to the newest ``context_length - max_new_tokens``
  tokens so generation always has room.
- ``engine.steps`` samples exactly the tokens ``generate`` does (same seed).
- Tests in ``tests/test_generation.py``; the browser UI in
  ``tests/test_web_chat.py`` and ``tests/test_inspection.py``.

## Related documentation

- [index.md](index.md) - documentation entry point
- [training.md](training.md) - how the checkpoints the engine loads are produced
- [architecture.md](architecture.md) - the model the engine runs
- [tokenizer.md](tokenizer.md) - encode/decode used before and after generation
- [scripts/chat.py](../scripts/chat.py) - the interactive chat CLI
- [scripts/web_chat.py](../scripts/web_chat.py) - the browser chat / neurons / training UI
