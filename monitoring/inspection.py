"""Model inspection: what neurons do on a prompt, and how weights move during training.

    capture(model, ids)            -> Activations   per-layer MLP neurons, attention, residual norms
    weight_stats(state)            -> {name: {...}} norm and mean |w| per weight matrix
    weight_change(prev, cur)       -> {name: {...}} ||ΔW|| / ||W|| per matrix and per output row
    read_metrics(path)             -> list[dict]    rows of a run's metrics.jsonl
    read_checkpoint(path)          -> dict          a checkpoint, read in one short open (see below)
    load_weights_shared(path)      -> (step, state) its model weights only
    RunWatcher(run_dir).refresh()                   weight snapshots as checkpoints appear

Activations are read with forward hooks registered here and removed before
returning, so the model code stays free of visualization logic (AGENTS.md
rules 7-8). Hook points, valid for both FFN types:

    MLP neurons   input of the down projection (ffn.fc2 / ffn.w2)   [B, T, d_ff]
                  = GELU(fc1 x) or SiLU(w1 x) * w3 x
    attention     input of attn.attn_dropout: the softmax probabilities
                  the model really used                              [B, H, T, T]
    residual      output of each block                               [B, T, D]

Weights are compared at checkpoint granularity only (the trainer writes
``last.pt`` every ``checkpoint.save_every`` steps); there is no per-step view.
"""

import io
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

logger = logging.getLogger(__name__)
CHECKPOINT_FILES = ("best.pt", "last.pt")


@dataclass(frozen=True)
class Activations:
    """Per-layer tensors for one sequence (batch row 0), on CPU."""

    mlp: list[torch.Tensor]  # L x [T, d_ff]
    attention: list[torch.Tensor]  # L x [H, T, T]
    residual_norm: torch.Tensor  # [L + 1, T]; row 0 is the embedding output


def capture(model: nn.Module, input_ids: torch.Tensor) -> Activations:
    """Run one no-grad forward over ``input_ids`` [1, T] and record activations."""
    if input_ids.dim() != 2 or input_ids.size(0) != 1:
        raise ValueError(f"capture expects input_ids [1, T], got {tuple(input_ids.shape)}")
    n = len(model.blocks)
    mlp: list[torch.Tensor | None] = [None] * n
    attention: list[torch.Tensor | None] = [None] * n
    residual: list[torch.Tensor | None] = [None] * (n + 1)

    def keep(store: list, index: int, use_input: bool):
        def hook(_module, inputs, output=None):
            store[index] = (inputs[0] if use_input else output)[0].detach().float().cpu()
        return hook

    handles = [model.blocks[0].register_forward_pre_hook(keep(residual, 0, use_input=True))]
    for i, block in enumerate(model.blocks):
        down = block.ffn.fc2 if hasattr(block.ffn, "fc2") else block.ffn.w2
        handles += [
            down.register_forward_pre_hook(keep(mlp, i, use_input=True)),
            block.attn.attn_dropout.register_forward_hook(keep(attention, i, use_input=True)),
            block.register_forward_hook(keep(residual, i + 1, use_input=False)),
        ]
    try:
        with torch.no_grad():
            model(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return Activations(mlp, attention, torch.stack(residual).norm(dim=-1))


# --------------------------------------------------------------- weights


def _matrices(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """2-D weight matrices (embeddings, projections, LM head); norms/biases are skipped."""
    return {k: v.float() for k, v in state.items() if v.dim() == 2}


def weight_stats(state: dict[str, torch.Tensor]) -> dict[str, dict]:
    """Frobenius norm, mean |w|, and shape of every weight matrix."""
    return {
        name: {"shape": list(w.shape), "norm": w.norm().item(), "mean_abs": w.abs().mean().item()}
        for name, w in _matrices(state).items()
    }


def weight_change(prev: dict[str, torch.Tensor], cur: dict[str, torch.Tensor]) -> dict[str, dict]:
    """Relative update ||ΔW|| / ||W_prev|| per matrix and per output row (neuron).

    Row i of a [out, in] Linear weight holds output neuron i's incoming
    weights, so its relative change says how much that neuron moved.
    """
    out = {}
    eps = 1e-12
    for name, w in _matrices(cur).items():
        before = prev.get(name)
        if before is None or before.shape != w.shape:
            continue
        before = before.float()
        delta = w - before
        out[name] = {
            "relative": (delta.norm() / (before.norm() + eps)).item(),
            "rows": delta.norm(dim=1) / (before.norm(dim=1) + eps),  # [out] float32
        }
    return out


# ------------------------------------------------------------ run files


def read_checkpoint(path: str | Path) -> dict:
    """Load a training checkpoint on CPU, holding the file open as briefly as possible.

    On Windows a file that is open in any process cannot be the target of
    ``os.replace``, and the trainer saves with ``tmp.replace(last.pt)``: a
    reader that keeps ``last.pt`` open during that moment makes the save fail.
    So the bytes are read in one call (open -> read -> close, ~1 s for 500 MB)
    and parsed from memory, instead of letting ``torch.load`` seek through the
    open file while it deserializes.
    """
    blob = io.BytesIO(Path(path).read_bytes())
    return torch.load(blob, map_location="cpu", weights_only=True)


def safe_to_read(path: str | Path, settle: float = 5.0, window: float = 60.0, live: float = 1800.0) -> bool:
    """Whether reading checkpoint ``path`` now cannot collide with the trainer's next save.

    A run is *live* when its ``metrics.jsonl`` changed in the last ``live``
    seconds; that is generous because the trainer writes nothing to it while a
    validation pass runs, and saves right after one. In a live run a checkpoint is read only in the ``window`` right
    after it was written (and has been quiet for ``settle``), when the next
    save is a full save interval (minutes) away. Finished runs are always safe.
    """
    path = Path(path)
    now = time.time()
    age = now - path.stat().st_mtime
    metrics = path.parent / "metrics.jsonl"
    running = metrics.is_file() and now - metrics.stat().st_mtime < live
    return age >= settle and (not running or age <= window)


def load_weights_shared(path: str | Path) -> tuple[int | None, dict[str, torch.Tensor]]:
    """``(step, model_state)`` of a training checkpoint, on CPU; optimizer state is dropped."""
    checkpoint = read_checkpoint(path)
    return checkpoint.get("step"), checkpoint["model_state"]


def read_metrics(path: str | Path) -> list[dict]:
    """Rows of a ``metrics.jsonl``; a half-written last line (trainer mid-append) is skipped."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return rows


class RunWatcher:
    """Weight statistics of one run, one snapshot per checkpoint write observed.

    ``refresh`` looks at the run's checkpoints; a file whose mtime changed and
    is :func:`safe_to_read` is read (on CPU, in one short open so the
    trainer's next replace is not blocked), summarized, and diffed against the previous snapshot. Only the
    newest ``model_state`` is kept to diff against, so at most one extra copy
    of the weights lives in memory; snapshots hold statistics, not weights.
    Nothing is written to disk.
    """

    def __init__(self, run_dir: str | Path, retries: int = 3):
        self.run_dir = Path(run_dir)
        self.retries = retries
        self.snapshots: list[dict] = []  # {"step", "file", "stats", "change"}
        self._seen: dict[str, float] = {}
        self._prev: dict[str, torch.Tensor] | None = None
        self._lock = threading.Lock()

    def refresh(self) -> list[dict]:
        with self._lock:
            files = [self.run_dir / name for name in CHECKPOINT_FILES if (self.run_dir / name).is_file()]
            for path in sorted(files, key=lambda p: p.stat().st_mtime):
                mtime = path.stat().st_mtime
                if self._seen.get(path.name) == mtime or not safe_to_read(path):
                    continue
                step, state = self._load(path)
                self._seen[path.name] = mtime
                if self.snapshots and self.snapshots[-1]["step"] == step:
                    continue  # e.g. best.pt and last.pt written at the same step
                change = weight_change(self._prev, state) if self._prev is not None else None
                self.snapshots.append({"step": step, "file": path.name, "stats": weight_stats(state), "change": change})
                self._prev = state
            return self.snapshots

    def _load(self, path: Path) -> tuple[int | None, dict[str, torch.Tensor]]:
        # The trainer replaces checkpoints atomically, but a read can still
        # race a write on some filesystems; retry a few times before failing.
        for attempt in range(1, self.retries + 1):
            try:
                return load_weights_shared(path)
            except (OSError, RuntimeError, EOFError) as exc:
                if attempt == self.retries:
                    raise
                logger.warning("reading %s failed (%s); retry %d/%d", path, exc, attempt, self.retries)
                time.sleep(2.0)
        raise AssertionError("unreachable")
