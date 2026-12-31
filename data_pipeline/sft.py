"""Instruction (SFT) data: an instruction dataset -> masked prompt/response examples.

Usage:

    python -m data_pipeline.sft --config configs/sft_dolly.yaml

Instruction data is a separate pipeline from the pretraining mixture
(DATA_PIPELINE.md, "Instruction Dataset"): it is never packed into the
pretraining stream. Stages:

    acquire   HuggingFace rows -> data/raw/<name>/records.jsonl (immutable cache)
    process   normalize, drop empty/duplicate rows, deterministic train/val split
    tokenize  prompt and response ids; drop examples longer than the context
              -> data/processed/<name>/{train,val}.jsonl + stats.json

Each example is rendered with :func:`format_prompt` and trained as

    [prompt tokens] [response tokens] <eos>

with the loss on the response and ``<eos>`` only (:class:`SFTDataset`). The
markers are plain text: the vocabulary is fixed once the base model is
pretrained, so no new special tokens can be added.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

from data_pipeline import documents

IGNORE_INDEX = -100  # lm_cross_entropy's default ignore_index

_SPLITS = ("train", "val")


def format_prompt(instruction: str, context: str = "") -> str:
    """Render the prompt the model sees; its completion is the response.

    The same function builds training examples and chat prompts, so the two
    can never drift apart.
    """
    prompt = f"### Instruction:\n{instruction.strip()}\n\n"
    if context.strip():
        prompt += f"### Input:\n{context.strip()}\n\n"
    return prompt + "### Response:\n"


def acquire(identifier: str, hf_split: str, raw_dir: Path) -> Path:
    """Download the dataset once into ``raw_dir/records.jsonl``; reuse it after."""
    records = raw_dir / "records.jsonl"
    if records.is_file():
        print(f"  [acquire] cached -> {records}")
        return records
    import datasets

    rows = datasets.load_dataset(identifier, split=hf_split)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = records.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    tmp.replace(records)
    (raw_dir / "source.json").write_text(
        json.dumps({"identifier": identifier, "hf_split": hf_split, "rows": len(rows)}, indent=2),
        encoding="utf-8",
    )
    print(f"  [acquire] {identifier}: {len(rows):,} rows -> {records}")
    return records


def process(records: Path, seed: int, val_fraction: float) -> tuple[dict[str, list[dict]], dict]:
    """Normalize rows, drop empty and exact-duplicate examples, split by content hash."""
    splits: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    rejected = {"empty": 0, "duplicate": 0}
    seen: set[str] = set()
    ratios = [("train", 1.0 - val_fraction), ("val", val_fraction)]
    with open(records, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            example = {
                "instruction": documents.normalize_text(row.get("instruction") or ""),
                "context": documents.normalize_text(row.get("context") or ""),
                "response": documents.normalize_text(row.get("response") or ""),
                "category": row.get("category") or "unknown",
            }
            if not example["instruction"] or not example["response"]:
                rejected["empty"] += 1
                continue
            doc_id = documents.document_id(
                "\x1f".join((example["instruction"], example["context"], example["response"]))
            )
            if documents.is_duplicate(doc_id, seen):
                rejected["duplicate"] += 1
                continue
            splits[documents.assign_split(doc_id, seed, ratios)].append(example)
    return splits, rejected


def tokenize(examples: list[dict], tokenizer, context_length: int) -> tuple[list[dict], int]:
    """Encode examples; drop any whose prompt + response + ``<eos>`` exceeds the window.

    A window of ``T`` inputs needs ``T + 1`` tokens (inputs plus shifted
    targets), so an example fits when ``len(prompt) + len(response) <= T + 1``.
    Long examples are dropped rather than truncated: a truncated response
    would teach the model to stop mid-answer.
    """
    kept, too_long = [], 0
    for example in examples:
        prompt_ids = tokenizer.encode(format_prompt(example["instruction"], example["context"]))
        response_ids = tokenizer.encode(example["response"], add_eos=True)
        if len(prompt_ids) + len(response_ids) > context_length + 1:
            too_long += 1
            continue
        kept.append({"prompt_ids": prompt_ids, "response_ids": response_ids, "category": example["category"]})
    return kept, too_long


def build(config: dict, records: Path | None = None) -> dict:
    """Run acquire -> process -> tokenize for ``config["sft"]``; return the stats.

    ``records`` skips acquire for data that is generated locally rather than
    downloaded (same instruction/context/response/category rows).
    """
    from tokenizer.tokenizer import AtlasTokenizer

    sft = config["sft"]
    out_dir = Path(config["data"]["train_path"]).parent
    if records is None:
        records = acquire(sft["identifier"], sft.get("hf_split", "train"), Path(sft["raw_dir"]))
    splits, rejected = process(records, int(sft.get("seed", 42)), float(sft.get("val_fraction", 0.05)))
    tokenizer = AtlasTokenizer.from_pretrained(config["data"]["tokenizer_path"])
    context_length = int(config["model"]["context_length"])

    stats = {"identifier": sft["identifier"], "context_length": context_length,
             "tokenizer_path": config["data"]["tokenizer_path"], "rejected": rejected, "splits": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in _SPLITS:
        kept, too_long = tokenize(splits[name], tokenizer, context_length)
        path = Path(config["data"][f"{name}_path"])
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as out:
            for example in kept:
                out.write(json.dumps(example) + "\n")
        tmp.replace(path)
        response_tokens = sum(len(e["response_ids"]) for e in kept)
        stats["splits"][name] = {
            "examples": len(kept),
            "dropped_too_long": too_long,
            "response_tokens": response_tokens,
            "total_tokens": response_tokens + sum(len(e["prompt_ids"]) for e in kept),
        }
        print(f"  [tokenize] {name}: {len(kept):,} examples ({too_long:,} longer than "
              f"{context_length} tokens dropped) -> {path}")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


class SFTDataset(torch.utils.data.Dataset):
    """Padded prompt/response windows with the loss masked to the response.

    Each item is ``{"input_ids": [T], "targets": [T]}``, the same contract as
    :class:`data_pipeline.dataset.TextDataset`, so the Trainer needs no change:

        sequence = prompt + response + <eos>          (length L <= T + 1)
        input_ids = sequence[:-1], right-padded with <pad>
        targets   = sequence[1:],  with IGNORE_INDEX where the target is still
                    a prompt token or padding

    Right padding needs no attention mask: the causal mask already stops
    response positions from attending to the padding after them.
    """

    def __init__(self, path: str | Path, context_length: int, pad_id: int = 0):
        self.path = Path(path)
        self.context_length = context_length
        self.pad_id = pad_id
        with open(self.path, encoding="utf-8") as f:
            self.examples = [json.loads(line) for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        example = self.examples[idx]
        sequence = example["prompt_ids"] + example["response_ids"]
        n_inputs = len(sequence) - 1
        if n_inputs > self.context_length:
            raise ValueError(
                f"{self.path} example {idx} has {len(sequence)} tokens; at most "
                f"{self.context_length + 1} fit a {self.context_length}-token window"
            )
        input_ids = torch.full((self.context_length,), self.pad_id, dtype=torch.long)
        targets = torch.full((self.context_length,), IGNORE_INDEX, dtype=torch.long)
        input_ids[:n_inputs] = torch.tensor(sequence[:-1])
        # Position i predicts sequence[i + 1]; the first response token is
        # predicted from the last prompt token, at index len(prompt) - 1.
        start = len(example["prompt_ids"]) - 1
        targets[start:n_inputs] = torch.tensor(sequence[start + 1:])
        return {"input_ids": input_ids, "targets": targets}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    build(config)
    print("\nSFT data complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
