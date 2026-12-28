"""Instruction-tuning (SFT) tests: prompt format, loss masking, data build, init, overfit gate."""

import json
from pathlib import Path

import pytest
import torch

from data_pipeline import sft
from data_pipeline.dataloader import EpochSampler
from model.atlas_llm import AtlasLLM
from model.config import ModelConfig
from tokenizer.train_tokenizer import train_from_texts
from training.checkpoint import load_model_weights, save_checkpoint
from training.loss import lm_cross_entropy
from training.scheduler import build_lr_scheduler
from training.train import build_datasets

EXAMPLES = [
    {"instruction": "Name a red fruit.", "context": "", "response": "An apple is a red fruit."},
    {"instruction": "What color is the sky?", "context": "", "response": "The sky is blue."},
    {"instruction": "Summarize the text.", "context": "Cats sleep a lot.", "response": "Cats sleep often."},
    {"instruction": "Count to three.", "context": "", "response": "One, two, three."},
]


@pytest.fixture(scope="module")
def tokenizer():
    texts = [sft.format_prompt(e["instruction"], e["context"]) + e["response"] for e in EXAMPLES]
    return train_from_texts(texts * 4, vocab_size=300, min_frequency=2)


def _write_examples(path: Path, tokenizer, examples=EXAMPLES) -> Path:
    kept, too_long = sft.tokenize([dict(e, category="test") for e in examples], tokenizer, context_length=64)
    assert too_long == 0
    path.write_text("".join(json.dumps(e) + "\n" for e in kept), encoding="utf-8")
    return path


def test_format_prompt_adds_input_section_only_with_context() -> None:
    assert sft.format_prompt("Hi?") == "### Instruction:\nHi?\n\n### Response:\n"
    with_context = sft.format_prompt("Sum it up.", "Some text.")
    assert with_context == "### Instruction:\nSum it up.\n\n### Input:\nSome text.\n\n### Response:\n"


def test_sft_dataset_masks_prompt_and_padding(tmp_path: Path, tokenizer) -> None:
    path = _write_examples(tmp_path / "train.jsonl", tokenizer)
    ds = sft.SFTDataset(path, context_length=64, pad_id=tokenizer.pad_id)
    item = ds[0]
    example = ds.examples[0]
    prompt, response = example["prompt_ids"], example["response_ids"]
    n_inputs = len(prompt) + len(response) - 1

    assert item["input_ids"].shape == (64,) and item["targets"].shape == (64,)
    assert item["input_ids"][:n_inputs].tolist() == (prompt + response)[:-1]
    assert (item["input_ids"][n_inputs:] == tokenizer.pad_id).all()
    # Loss positions are exactly the response tokens (incl. <eos>), each
    # predicted from the token before it.
    trained = item["targets"] != sft.IGNORE_INDEX
    assert trained.sum().item() == len(response)
    assert item["targets"][trained].tolist() == response
    assert item["targets"][len(prompt) - 1].item() == response[0]
    assert response[-1] == tokenizer.eos_id


def test_sft_dataset_rejects_examples_longer_than_the_window(tmp_path: Path, tokenizer) -> None:
    path = _write_examples(tmp_path / "train.jsonl", tokenizer)
    ds = sft.SFTDataset(path, context_length=4)
    with pytest.raises(ValueError, match="fit a 4-token window"):
        ds[0]


def test_tokenize_drops_examples_that_do_not_fit(tokenizer) -> None:
    long = {"instruction": "Count.", "context": "", "response": "one two three " * 50, "category": "x"}
    kept, too_long = sft.tokenize([long, dict(EXAMPLES[0], category="x")], tokenizer, context_length=32)
    assert too_long == 1 and len(kept) == 1


def test_process_dedups_drops_empty_and_splits_deterministically(tmp_path: Path) -> None:
    rows = [dict(e, category="c") for e in EXAMPLES] * 2 + [{"instruction": "", "context": "", "response": "x"}]
    records = tmp_path / "records.jsonl"
    records.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    splits, rejected = sft.process(records, seed=42, val_fraction=0.5)
    assert rejected == {"empty": 1, "duplicate": len(EXAMPLES)}
    assert sum(len(v) for v in splits.values()) == len(EXAMPLES)
    assert sft.process(records, seed=42, val_fraction=0.5)[0] == splits


def test_build_datasets_selects_sft_format(tmp_path: Path, tokenizer) -> None:
    train = _write_examples(tmp_path / "train.jsonl", tokenizer)
    val = _write_examples(tmp_path / "val.jsonl", tokenizer)
    config = {"data": {"format": "sft", "train_path": str(train), "val_path": str(val)}}
    datasets = build_datasets(config, context_length=64)
    assert isinstance(datasets["train"], sft.SFTDataset) and len(datasets["val"]) == len(EXAMPLES)
    config["data"]["format"] = "chat"
    with pytest.raises(ValueError, match="data.format"):
        build_datasets(config, context_length=64)


def _tiny_model(vocab: int, seed: int = 0) -> AtlasLLM:
    torch.manual_seed(seed)
    return AtlasLLM(ModelConfig(vocab_size=vocab, context_length=64, d_model=64, n_layers=2,
                                n_heads=4, d_ff=128, dropout=0.0, bias=False))


def test_load_model_weights_restores_weights_only(tmp_path: Path) -> None:
    source = _tiny_model(300, seed=1)
    opt = torch.optim.AdamW(source.parameters(), lr=1e-3)
    sched = build_lr_scheduler(opt, warmup_steps=1, max_steps=10)
    path = tmp_path / "best.pt"
    save_checkpoint(path, model=source, optimizer=opt, scheduler=sched, step=7, config={}, metrics={"val_loss": 2.0})

    target = _tiny_model(300, seed=2)
    info = load_model_weights(path, target)
    assert info == {"step": 7, "metrics": {"val_loss": 2.0}}
    for a, b in zip(source.state_dict().values(), target.state_dict().values()):
        assert torch.equal(a, b)
    with pytest.raises(RuntimeError):
        load_model_weights(path, _tiny_model(400))  # vocab mismatch must fail loudly
    with pytest.raises(FileNotFoundError):
        load_model_weights(tmp_path / "missing.pt", target)


def test_sft_overfits_tiny_dataset_and_answers_from_the_prompt(tmp_path: Path, tokenizer) -> None:
    """AGENTS rule 24 for the SFT path: dataset -> mask -> model -> loss -> backward."""
    ds = sft.SFTDataset(_write_examples(tmp_path / "train.jsonl", tokenizer), 64, pad_id=tokenizer.pad_id)
    loader = torch.utils.data.DataLoader(ds, batch_size=4, sampler=EpochSampler(len(ds), seed=0))
    model = _tiny_model(tokenizer.vocab_size)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        for batch in loader:
            loss = lm_cross_entropy(model(batch["input_ids"]), batch["targets"])
            opt.zero_grad()
            loss.backward()
            opt.step()
    assert loss.item() < 0.05

    # Greedy decoding from the prompt alone reproduces the trained response.
    model.eval()
    example = ds.examples[1]
    ids = list(example["prompt_ids"])
    with torch.no_grad():
        while len(ids) < 64 and (len(ids) == len(example["prompt_ids"]) or ids[-1] != tokenizer.eos_id):
            ids.append(int(model(torch.tensor([ids]))[0, -1].argmax()))
    assert ids[len(example["prompt_ids"]):] == example["response_ids"]
