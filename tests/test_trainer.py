"""End-to-end training-loop smoke test."""

import numpy as np
import torch

from data_pipeline.dataloader import EpochSampler
from data_pipeline.dataset import TextDataset
from model.atlas_llm import AtlasLLM
from model.config import ModelConfig
from training.trainer import Trainer


def _write_tokens(path, tokens):
    np.asarray(tokens, dtype=np.uint16).tofile(path)


def test_trainer_reduces_loss_and_checkpoints(tmp_path):
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    _write_tokens(tmp_path / "train.bin", rng.integers(0, 20, size=4096).tolist())
    _write_tokens(tmp_path / "val.bin", rng.integers(0, 20, size=512).tolist())

    ctx = 16
    model = AtlasLLM(
        ModelConfig(vocab_size=256, context_length=ctx, d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.1, bias=False)
    )
    train_ds = TextDataset(tmp_path / "train.bin", ctx)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=4, sampler=EpochSampler(len(train_ds), seed=7))
    val_loader = torch.utils.data.DataLoader(TextDataset(tmp_path / "val.bin", ctx), batch_size=8, shuffle=False)

    config = {
        "training": {"learning_rate": 1e-2, "weight_decay": 0.1, "max_steps": 40, "warmup_steps": 5, "grad_clip": 1.0},
        "logging": {"log_every": 10, "val_every": 20, "max_val_batches": 5},
        "checkpoint": {"dir": str(tmp_path / "ckpts"), "save_every": 20},
    }
    run_dir = tmp_path / "run"
    trainer = Trainer(model, config, train_loader, val_loader, device=torch.device("cpu"), seed=7, run_dir=run_dir)
    summary = trainer.train()

    assert summary["train_loss_first"] > summary["train_loss_last"] + 0.3
    assert summary["best_val_loss"] is not None
    assert (run_dir / "last.pt").is_file()
    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "metrics.jsonl").is_file()


def test_trainer_resume_continues_from_checkpoint(tmp_path):
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    _write_tokens(tmp_path / "train.bin", rng.integers(0, 20, size=4096).tolist())
    _write_tokens(tmp_path / "val.bin", rng.integers(0, 20, size=512).tolist())

    ctx = 16
    config = {
        "training": {"learning_rate": 1e-2, "weight_decay": 0.1, "max_steps": 20, "warmup_steps": 5, "grad_clip": 1.0},
        "logging": {"log_every": 10, "val_every": 10, "max_val_batches": 5},
        "checkpoint": {"dir": str(tmp_path / "ckpts"), "save_every": 10},
    }

    def make_trainer(run_dir, max_steps):
        cfg = {**config, "training": {**config["training"], "max_steps": max_steps}}
        model = AtlasLLM(ModelConfig(vocab_size=256, context_length=ctx, d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.1, bias=False))
        train_ds = TextDataset(tmp_path / "train.bin", ctx)
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=4, sampler=EpochSampler(len(train_ds), seed=3))
        val_loader = torch.utils.data.DataLoader(TextDataset(tmp_path / "val.bin", ctx), batch_size=8, shuffle=False)
        return Trainer(model, cfg, train_loader, val_loader, device=torch.device("cpu"), seed=3, run_dir=run_dir)

    first = make_trainer(tmp_path / "run1", max_steps=20).train()
    resumed = make_trainer(tmp_path / "run2", max_steps=40).train(resume_from=first["last_checkpoint"])
    assert resumed["train_loss_first"] == first["train_loss_last"]
    assert resumed["best_val_loss"] is not None
    assert (tmp_path / "run2" / "last.pt").is_file()


def test_save_every_reads_checkpoint_section(tmp_path):
    # Regression: configs define the periodic snapshot cadence under
    # `checkpoint.save_every`, but Train used to read `logging.save_every`
    # (silently 0), so periodic last.pt snapshots never fired. Only the
    # run-end save was writing last.pt — the run-end assert in the earlier
    # tests masked the wiring bug.
    def make_trainer(cfg):
        model = AtlasLLM(ModelConfig(vocab_size=256, context_length=16, d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.1, bias=False))
        return Trainer(model, cfg, None, None, device=torch.device("cpu"), seed=1, run_dir=tmp_path)

    base = {"training": {"learning_rate": 1e-2, "max_steps": 5, "warmup_steps": 1, "grad_clip": 1.0}, "logging": {}}
    assert make_trainer(base).save_every == 0
    cfg = {**base, "checkpoint": {"dir": str(tmp_path / "ckpts"), "save_every": 7}}
    assert make_trainer(cfg).save_every == 7


def _tiny_model(ctx: int = 16) -> AtlasLLM:
    return AtlasLLM(ModelConfig(vocab_size=256, context_length=ctx, d_model=32, n_layers=1, n_heads=2, d_ff=64, dropout=0.0, bias=False))


def _resume_setup(tmp_path, n_train_tokens: int):
    rng = np.random.default_rng(11)
    _write_tokens(tmp_path / "train.bin", rng.integers(0, 20, size=n_train_tokens).tolist())
    _write_tokens(tmp_path / "val.bin", rng.integers(0, 20, size=256).tolist())
    config = {
        "training": {"learning_rate": 1e-2, "weight_decay": 0.1, "max_steps": 0, "warmup_steps": 2, "grad_clip": 1.0},
        "logging": {"log_every": 1000, "val_every": 4, "max_val_batches": 2},
        "checkpoint": {"save_every": 1000},
    }

    def make(run_dir, max_steps):
        torch.manual_seed(11)
        cfg = {**config, "training": {**config["training"], "max_steps": max_steps}}
        train_ds = TextDataset(tmp_path / "train.bin", 16)
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=4, sampler=EpochSampler(len(train_ds), seed=11))
        val_loader = torch.utils.data.DataLoader(TextDataset(tmp_path / "val.bin", 16), batch_size=4, shuffle=False)
        return Trainer(_tiny_model(), cfg, train_loader, val_loader, device=torch.device("cpu"), seed=11, run_dir=run_dir)

    return make


def test_resume_replays_exact_data_order_across_epochs(tmp_path):
    # Regression: a resumed run used to restart the epoch permutation from
    # batch 0, so every power cut replayed the head of the corpus and the tail
    # was never seen. 31 windows / batch 4 = 8 batches per epoch, so the cut at
    # step 11 lands mid-epoch-1 and the run crosses another epoch boundary.
    make = _resume_setup(tmp_path, n_train_tokens=31 * 16 + 1)
    straight = make(tmp_path / "straight", max_steps=24)
    straight.train()

    first = make(tmp_path / "part1", max_steps=24)
    first.max_steps = 11  # stop early, keep the 24-step schedule
    part1 = first.train()
    resumed = make(tmp_path / "part2", max_steps=24)
    resumed.train(resume_from=part1["last_checkpoint"])

    for name, param in straight.model.state_dict().items():
        assert torch.equal(param, resumed.model.state_dict()[name]), name


def test_epoch_sampler_permutes_per_epoch_and_skips_to_position():
    sampler = EpochSampler(10, seed=5)
    epoch0 = list(sampler)
    assert sorted(epoch0) == list(range(10))
    sampler.set_position(epoch=1, start=0)
    epoch1 = list(sampler)
    assert epoch1 != epoch0 and sorted(epoch1) == list(range(10))
    sampler.set_position(epoch=1, start=4)
    assert list(sampler) == epoch1[4:]
    assert len(sampler) == 6


def test_resume_keeps_best_val_from_checkpoint(tmp_path):
    # Regression: best_val reset to None on every resume, so the first
    # validation after a resume overwrote best.pt even when it was worse.
    make = _resume_setup(tmp_path, n_train_tokens=31 * 16 + 1)
    part1 = make(tmp_path / "part1", max_steps=8).train()
    payload = torch.load(part1["last_checkpoint"], weights_only=True)
    payload["metrics"]["best_val_loss"] = -1.0  # unbeatable earlier best
    torch.save(payload, part1["last_checkpoint"])

    summary = make(tmp_path / "part2", max_steps=16).train(resume_from=part1["last_checkpoint"])
    assert summary["best_val_loss"] == -1.0
    assert not (tmp_path / "part2" / "best.pt").exists()
    assert summary["best_checkpoint"] is None


def test_weight_decay_scope_matrices_skips_norms_biases_and_embeddings():
    from training.trainer import adamw_param_groups

    model = AtlasLLM(ModelConfig(vocab_size=64, context_length=8, d_model=16, n_layers=1, n_heads=2, d_ff=32, bias=True))
    decay, no_decay = adamw_param_groups(model, weight_decay=0.1, scope="matrices")
    decayed = {id(p) for p in decay["params"]}
    names = {name for name, p in model.named_parameters() if id(p) in decayed}
    assert names == {"blocks.0.attn.wq.weight", "blocks.0.attn.wk.weight", "blocks.0.attn.wv.weight",
                     "blocks.0.attn.wo.weight", "blocks.0.ffn.fc1.weight", "blocks.0.ffn.fc2.weight",
                     "lm_head.weight"}
    assert no_decay["weight_decay"] == 0.0
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))

    (only,) = adamw_param_groups(model, weight_decay=0.1, scope="all")
    assert len(only["params"]) == len(list(model.parameters()))


def test_weight_decay_scope_rejects_unknown():
    import pytest

    from training.trainer import adamw_param_groups

    with pytest.raises(ValueError, match="weight_decay_scope"):
        adamw_param_groups(_tiny_model(), weight_decay=0.1, scope="some")
