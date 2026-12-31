"""Inference engine: prompt -> tokens -> logits -> sampling -> text.

The engine sequences the decoding loop

    prompt -> tokenizer -> model -> sample -> append -> EOS/max_tokens

over an :class:`AtlasLLM`. It optionally maintains a :class:`KVCache` so each
step sees only the newest token instead of re-reading the whole prompt; both
paths produce identical output (verified by test_generation). ``steps``
runs the same loop and also reports the model's probabilities per token, for
inspection UIs. Generation is
model-pure: no training, checkpoint, or safety code lives here (AGENTS.md
Rules 10-11).
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import torch
import yaml

from inference.kv_cache import KVCache
from inference.sampling import sample_next_token
from model.atlas_llm import AtlasLLM
from model.config import ModelConfig
from tokenizer.tokenizer import AtlasTokenizer


def _resolve_device(device: str | torch.device) -> torch.device:
    return torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))


@dataclass(frozen=True)
class Generation:
    """Result of a single ``generate`` call.

    ``token_ids`` covers the prompt plus the completion, so ``prompt_tokens``
    is what separates them: ``token_ids[prompt_tokens:]`` is the new text, and
    ``len(token_ids) - prompt_tokens`` is the number of generated tokens. The
    prompt may be shorter than ``tokenizer.encode(prompt)`` because the engine
    trims the oldest tokens to leave room for the requested budget.
    """

    text: str
    token_ids: list[int]
    finished_reason: str  # "max_len" | "eos" | "stop_string"
    prompt_tokens: int = 0


@dataclass(frozen=True)
class Step:
    """One generated token, as yielded by :meth:`InferenceEngine.steps`.

    ``prob`` and ``top`` come from the model's own next-token distribution,
    softmax(logits) at temperature 1, *before* temperature / top-k / top-p /
    the n-gram ban reshape it for sampling: they show what the model
    believed, not the sampler's odds.
    """

    token_id: int
    text: str  # new decoded text this token adds (may be "" mid-character or for <eos>)
    prob: float
    top: list[tuple[int, float]]  # the ``top_n`` most likely (id, prob), descending


class InferenceEngine:
    def __init__(self, model: AtlasLLM, tokenizer: AtlasTokenizer, device: str | torch.device = "auto"):
        if tokenizer.vocab_size > model.config.vocab_size:
            raise ValueError(
                f"tokenizer vocab ({tokenizer.vocab_size}) exceeds model vocab "
                f"({model.config.vocab_size}); decode would produce out-of-range ids"
            )
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = _resolve_device(device)
        self.model.to(self.device)

    # ------------------------------------------------------------------ api

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        eos: bool = True,
        stop_sequences: tuple[str, ...] = (),
        use_cache: bool = True,
        no_repeat_ngram_size: int = 0,
    ) -> Generation:
        """Complete ``prompt`` into a :class:`Generation`."""
        input_ids = self._prepare(prompt, max_new_tokens)
        ids = input_ids[0].tolist()
        for token, _ in self._iter_tokens(
            input_ids, max_new_tokens, temperature, top_k, top_p, seed, eos,
            stop_sequences, use_cache, no_repeat_ngram_size,
        ):
            ids.append(token)
        return Generation(
            text=self.tokenizer.decode(ids),
            token_ids=ids,
            finished_reason=self._finish_reason(ids, eos, stop_sequences),
            prompt_tokens=input_ids.size(1),
        )

    def stream(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        eos: bool = True,
        stop_sequences: tuple[str, ...] = (),
        use_cache: bool = True,
        no_repeat_ngram_size: int = 0,
    ):
        """Same decoding loop, yielding one decoded text chunk per token."""
        input_ids = self._prepare(prompt, max_new_tokens)
        cumulative = input_ids[0].tolist()
        emitted = ""
        for token, _ in self._iter_tokens(
            input_ids, max_new_tokens, temperature, top_k, top_p, seed, eos,
            stop_sequences, use_cache, no_repeat_ngram_size,
        ):
            cumulative.append(token)
            full = self.tokenizer.decode(cumulative)
            chunk = full[len(emitted):] if full.startswith(emitted) else full
            emitted = full
            yield chunk

    def steps(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        eos: bool = True,
        stop_sequences: tuple[str, ...] = (),
        use_cache: bool = True,
        no_repeat_ngram_size: int = 0,
        top_n: int = 5,
    ) -> Iterator[Step]:
        """Same decoding loop as :meth:`stream`, yielding a :class:`Step` per token.

        Unlike ``stream`` the text is only the completion (the prompt is not
        echoed), and each step carries the model's probabilities for
        inspection. Sampling is identical: same seed, same tokens.
        """
        input_ids = self._prepare(prompt, max_new_tokens)
        cumulative = input_ids[0].tolist()
        emitted = self.tokenizer.decode(cumulative)
        for token, logits in self._iter_tokens(
            input_ids, max_new_tokens, temperature, top_k, top_p, seed, eos,
            stop_sequences, use_cache, no_repeat_ngram_size,
        ):
            probs = torch.softmax(logits.float(), dim=-1)
            top = torch.topk(probs, min(top_n, probs.numel()))
            cumulative.append(token)
            full = self.tokenizer.decode(cumulative)
            # Text already shown cannot be retracted; if decoding rewrote the
            # tail (e.g. a byte sequence resolving), emit from the first change.
            same = next((i for i, (a, b) in enumerate(zip(full, emitted)) if a != b), min(len(full), len(emitted)))
            text = full[same:]
            emitted = full
            yield Step(
                token_id=token,
                text=text,
                prob=probs[token].item(),
                top=list(zip(top.indices.tolist(), top.values.tolist())),
            )

    @torch.no_grad()
    def sample_group(self, prompt: str, n: int, max_new_tokens: int, temperature: float = 1.0,
                     seed: int | None = None) -> list[list[int]]:
        """Sample ``n`` completions of one prompt in a single batch (for GRPO).

        All rows share the prompt, so no padding is needed: the prompt is
        prefilled once as a [n, T] batch and each step samples one token per
        row. A row stops after its ``<eos>`` (kept in its ids); finished rows
        keep feeding ``<eos>`` so the batch stays rectangular. Returns the
        completion ids only, one list per row.
        """
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        model, eos_id = self.model, self.tokenizer.eos_id
        prompt_ids = self.prompt_ids(prompt, max_new_tokens)
        budget = min(max_new_tokens, model.config.context_length - len(prompt_ids))
        rng = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        cache = KVCache(model.config.n_layers)
        x = torch.tensor([prompt_ids] * n, dtype=torch.long, device=self.device)  # [n, T]
        rows: list[list[int]] = [[] for _ in range(n)]
        done = torch.zeros(n, dtype=torch.bool, device=self.device)
        for _ in range(budget):
            logits, pairs = model(x, past_key_values=cache.pairs())
            cache.update(pairs)
            token = sample_next_token(logits[:, -1, :], temperature, rng=rng)  # [n]
            token = torch.where(done, torch.full_like(token, eos_id), token)
            for i in (~done).nonzero().flatten().tolist():
                rows[i].append(token[i].item())
            done |= token == eos_id
            if done.all():
                break
            x = token.unsqueeze(1)  # [n, 1]: only the new token goes through the cache
        return rows

    def prompt_ids(self, prompt: str, max_new_tokens: int) -> list[int]:
        """Token ids the model actually sees for ``prompt``.

        Make room for the requested generation by keeping the newest tokens;
        the oldest are dropped so the window never exceeds context_length.
        """
        ids = self.tokenizer.encode(prompt)
        if not ids:
            raise ValueError("prompt must be non-empty")
        keep = max(1, self.model.config.context_length - max_new_tokens)
        return ids[-keep:]

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path | BinaryIO,
        config: ModelConfig | dict | str | Path | None = None,
        tokenizer: AtlasTokenizer | None = None,
        device: str | torch.device = "auto",
    ) -> "InferenceEngine":
        """Load weights from a training checkpoint.

        ``config`` may be a ModelConfig, a ``model:`` dict, or a YAML path.
        When omitted the checkpoint's own stashed ``config`` is used (training
        checkpoints written before Stage 7 store an empty config and require
        an explicit ``config``).
        """
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model_state")
        if state is None:
            raise ValueError(f"{checkpoint_path}: checkpoint has no 'model_state' key")
        cfg = cls._resolve_config(config, checkpoint)
        model = AtlasLLM(cfg)
        model.load_state_dict(state)

        tokenizer = cls._resolve_tokenizer(config, checkpoint, tokenizer)
        return cls(model, tokenizer, device)

    # --------------------------------------------------------------- internals

    @staticmethod
    def _resolve_config(config: ModelConfig | dict | str | Path | None, checkpoint: dict) -> ModelConfig:
        if isinstance(config, ModelConfig):
            return config
        if isinstance(config, (str, Path)):
            raw = yaml.safe_load(Path(config).read_text())
        elif isinstance(config, dict):
            raw = config
        elif config is None:
            raw = (checkpoint.get("config") or {}).get("model")
            if raw is None:
                raise ValueError("config is required: this checkpoint predates config stashing")
        else:
            raise ValueError(f"Cannot interpret config {config!r}")
        if isinstance(raw, dict) and "model" in raw:
            raw = raw["model"]
        return ModelConfig.from_dict(raw)

    @staticmethod
    def _resolve_tokenizer(config, checkpoint: dict, tokenizer: AtlasTokenizer | None) -> AtlasTokenizer:
        """Tokenizer from (a) explicit arg, (b) the config the engine was built
        from, (c) the checkpoint's stashed config — checkpoints written during
        Stage 6+ carry it, earlier ones need ``config`` to point at a run dir
        containing ``config.yaml``."""
        if tokenizer is not None:
            return tokenizer
        if isinstance(config, (str, Path)):
            source = yaml.safe_load(Path(config).read_text())
        elif isinstance(config, dict):
            source = config
        else:
            source = checkpoint.get("config") or {}
        tokenizer_path = (source.get("data", {}) or {}).get("tokenizer_path")
        if tokenizer_path is None:
            raise ValueError(
                "tokenizer is required: not passed and no data.tokenizer_path in the config or checkpoint"
            )
        return AtlasTokenizer.from_pretrained(tokenizer_path)

    def _prepare(self, prompt: str, max_new_tokens: int) -> torch.Tensor:
        ids = self.prompt_ids(prompt, max_new_tokens)
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def _iter_tokens(self, input_ids, max_new_tokens, temperature, top_k, top_p, seed, eos, stop_sequences, use_cache, no_repeat_ngram_size=0):
        """Yield ``(token_id, logits [V])`` per step: the id sampled and the raw
        logits it was sampled from (callers that only need ids ignore them)."""
        model, ctx, tok = self.model, self.model.config.context_length, self.tokenizer
        prefix_len = input_ids.size(1)
        budget = min(max_new_tokens, ctx - prefix_len)
        if budget <= 0:
            return
        rng = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None

        # ``sequence`` grows into the full prompt + generated text (used for the
        # next-token window, the n-gram ban, and stop-sequence decoding);
        # ``cache`` holds the K/V of everything already processed.
        sequence = input_ids
        cache = KVCache(model.config.n_layers) if use_cache else None
        pending = None
        pending_logits = None
        if use_cache:
            with torch.no_grad():
                logits, pairs = model(sequence, past_key_values=cache.pairs())
            cache.update(pairs)
            # The prefill logits already predict the token right after the
            # prompt, so it is sampled here instead of re-feeding the last
            # prompt token (which would duplicate it in the cache).
            pending_logits = logits[0, -1]
            pending = sample_next_token(
                logits[:, -1, :], temperature, top_k, top_p, rng,
                no_repeat_ngram_size=no_repeat_ngram_size, recent_ids=sequence,
            )

        for _ in range(budget):
            with torch.no_grad():
                if pending is not None:
                    next_token, step_logits = pending, pending_logits
                    pending = None
                elif use_cache:
                    logits, pairs = model(sequence[:, -1:], past_key_values=cache.pairs())
                    cache.update(pairs)
                    step_logits = logits[0, -1]
                    next_token = sample_next_token(
                        logits[:, -1, :], temperature, top_k, top_p, rng,
                        no_repeat_ngram_size=no_repeat_ngram_size, recent_ids=sequence,
                    )
                else:
                    logits = model(sequence)
                    step_logits = logits[0, -1]
                    next_token = sample_next_token(
                        logits[:, -1, :], temperature, top_k, top_p, rng,
                        no_repeat_ngram_size=no_repeat_ngram_size, recent_ids=sequence,
                    )
            sequence = torch.cat((sequence, next_token.unsqueeze(0)), dim=-1)
            decoded = tok.decode(sequence[0].tolist())
            if eos and next_token.item() == tok.eos_id:
                yield next_token.item(), step_logits
                return
            if stop_sequences and any(decoded.endswith(seq) for seq in stop_sequences):
                yield next_token.item(), step_logits
                return
            yield next_token.item(), step_logits

    def _finish_reason(self, ids: list[int], eos: bool, stop_sequences: tuple[str, ...]) -> str:
        if eos and ids[-1] == self.tokenizer.eos_id:
            return "eos"
        if stop_sequences and self.tokenizer.decode(ids).endswith(stop_sequences):
            return "stop_string"
        return "max_len"
