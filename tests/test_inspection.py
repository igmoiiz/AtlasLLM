"""Model inspection: activation capture via hooks, weight statistics, and the run watcher (CPU)."""

import json
import os
import time
from pathlib import Path

import pytest
import torch

from model.atlas_llm import AtlasLLM
from model.config import ModelConfig
from monitoring.inspection import (
    RunWatcher,
    capture,
    read_checkpoint,
    read_metrics,
    safe_to_read,
    weight_change,
    weight_stats,
)


def tiny(ffn: str = "gelu", seed: int = 0) -> AtlasLLM:
    torch.manual_seed(seed)
    return AtlasLLM(ModelConfig(vocab_size=50, context_length=16, d_model=32, n_layers=3, n_heads=4,
                                d_ff=48, ffn=ffn)).eval()


@pytest.mark.parametrize("ffn", ["gelu", "swiglu"])
def test_capture_shapes_and_leaves_no_hooks(ffn):
    model = tiny(ffn)
    ids = torch.randint(0, 50, (1, 7))
    acts = capture(model, ids)
    assert [tuple(m.shape) for m in acts.mlp] == [(7, 48)] * 3  # L x [T, d_ff]
    assert [tuple(a.shape) for a in acts.attention] == [(4, 7, 7)] * 3  # L x [H, T, T]
    assert tuple(acts.residual_norm.shape) == (4, 7)  # [L + 1, T]
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_captured_attention_is_causal_and_normalized():
    acts = capture(tiny(), torch.randint(0, 50, (1, 6)))
    for attn in acts.attention:
        assert torch.allclose(attn.sum(-1), torch.ones(4, 6), atol=1e-5)
        assert torch.all(attn.triu(diagonal=1) == 0)


def test_captured_mlp_matches_the_ffn_hidden_units():
    model = tiny()
    ids = torch.randint(0, 50, (1, 5))
    acts = capture(model, ids)
    block = model.blocks[0]
    with torch.no_grad():
        x = model._embed(ids, offset=0)
        x = x + block.attn(block.ln1(x))
        hidden = block.ffn.act(block.ffn.fc1(block.ln2(x)))[0]
    assert torch.allclose(acts.mlp[0], hidden, atol=1e-6)


def test_capture_rejects_batches():
    with pytest.raises(ValueError, match=r"\[1, T\]"):
        capture(tiny(), torch.zeros(2, 4, dtype=torch.long))


def test_weight_stats_and_change():
    a, b = tiny(seed=0).state_dict(), tiny(seed=1).state_dict()
    stats = weight_stats(a)
    assert "blocks.0.ffn.fc1.weight" in stats and "blocks.0.ln1.weight" not in stats  # 2-D only
    w = a["blocks.0.ffn.fc1.weight"]
    assert stats["blocks.0.ffn.fc1.weight"]["shape"] == [48, 32]
    assert stats["blocks.0.ffn.fc1.weight"]["norm"] == pytest.approx(w.norm().item())

    assert all(c["relative"] == 0 for c in weight_change(a, a).values())
    moved = {k: v.clone() for k, v in a.items()}
    moved["blocks.0.ffn.fc1.weight"][3] *= 2  # only neuron 3 changes, by exactly its own norm
    change = weight_change(a, moved)["blocks.0.ffn.fc1.weight"]
    assert change["rows"][3].item() == pytest.approx(1.0)
    assert change["rows"].sum().item() == pytest.approx(1.0)
    assert weight_change(a, b)["blocks.0.ffn.fc1.weight"]["relative"] > 0


def test_read_metrics_skips_a_half_written_last_line(tmp_path: Path):
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step": 1, "train_loss": 3.0}\n\n{"step": 2, "val_loss": 2.5}\n{"step": 3, "tra')
    assert read_metrics(path) == [{"step": 1, "train_loss": 3.0}, {"step": 2, "val_loss": 2.5}]
    path.write_text('{"step": 1}\nbroken\n{"step": 2}\n')
    with pytest.raises(json.JSONDecodeError):
        read_metrics(path)


def save(path: Path, model: AtlasLLM, step: int, age: float) -> None:
    torch.save({"step": step, "model_state": model.state_dict(), "optimizer_state": {}}, path)
    then = time.time() - age
    os.utime(path, (then, then))


def test_run_watcher_snapshots_each_new_checkpoint(tmp_path: Path):
    (tmp_path / "metrics.jsonl").write_text("{}\n")  # live run: reads only right after a save
    save(tmp_path / "best.pt", tiny(seed=0), step=100, age=40)
    save(tmp_path / "last.pt", tiny(seed=1), step=200, age=30)
    watcher = RunWatcher(tmp_path)
    snaps = watcher.refresh()
    assert [(s["step"], s["file"]) for s in snaps] == [(100, "best.pt"), (200, "last.pt")]
    assert snaps[0]["change"] is None and snaps[1]["change"]["lm_head.weight"]["relative"] > 0
    assert len(watcher.refresh()) == 2  # nothing changed on disk

    save(tmp_path / "last.pt", tiny(seed=2), step=300, age=0)  # still being written: wait to settle
    assert len(watcher.refresh()) == 2
    os.utime(tmp_path / "last.pt", (time.time() - 10, time.time() - 10))
    assert [s["step"] for s in watcher.refresh()] == [100, 200, 300]


def test_read_checkpoint_releases_the_file_for_an_atomic_replace(tmp_path: Path):
    # The trainer saves with tmp.replace(last.pt); on Windows that fails while
    # any process holds last.pt open, so a read must not keep it open.
    target, tmp = tmp_path / "last.pt", tmp_path / "last.pt.tmp"
    torch.save({"step": 1, "model_state": {}}, target)
    torch.save({"step": 2, "model_state": {}}, tmp)
    assert read_checkpoint(target)["step"] == 1
    tmp.replace(target)
    assert read_checkpoint(target)["step"] == 2


def test_safe_to_read_only_right_after_a_save_in_a_live_run(tmp_path: Path):
    ckpt, metrics = tmp_path / "last.pt", tmp_path / "metrics.jsonl"
    ckpt.write_bytes(b"x")
    metrics.write_text("{}\n")  # just written: the run is live

    def age(path: Path, seconds: float) -> None:
        os.utime(path, (time.time() - seconds, time.time() - seconds))

    assert not safe_to_read(ckpt)  # still settling
    age(ckpt, 30)
    assert safe_to_read(ckpt)  # fresh: the next save is a full interval away
    age(ckpt, 300)
    assert not safe_to_read(ckpt)  # the next save could be imminent
    age(metrics, 600)
    assert not safe_to_read(ckpt)  # quiet for 10 min may just be a long validation pass
    age(metrics, 3600)
    assert safe_to_read(ckpt)  # run finished: nothing will replace the file
