"""Training entry point.

Usage:

    python -m training.train --config configs/debug.yaml
    python -m training.train --config configs/debug.yaml --resume checkpoints/debug/run_20260101-000000/last.pt
    python -m training.train --config configs/debug.yaml --resume auto   # newest readable checkpoint
    python -m training.train --config configs/small.yaml --steps 500   # override max_steps
    python -m training.train --config configs/sft_dolly.yaml           # fine-tune (data.format: sft)

Loads a YAML config, builds the model and dataloaders, and runs the
:class:`training.trainer.Trainer`. All run artifacts (checkpoints, metrics,
reproducibility metadata) land under ``checkpoint.dir/run_<timestamp>/``.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from data_pipeline.dataloader import EpochSampler
from data_pipeline.dataset import TextDataset
from data_pipeline.sft import SFTDataset
from model.atlas_llm import AtlasLLM
from model.config import ModelConfig
from monitoring.system import device_info
from training.checkpoint import load_model_weights, newest_readable_checkpoint
from training.trainer import Trainer


def resolve_device(request: str) -> torch.device:
    """``auto`` picks CUDA when available, else CPU."""
    if request == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(request)


def resolve_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}.get(name, torch.float32)


def write_reproducibility(run_dir: Path, config: dict, device: torch.device, seed: int, datasets: dict, resume_from: Path | None = None) -> None:
    """Record everything needed to reproduce a run (AGENTS.md rule 25)."""
    info = {
        "seed": seed,
        "model": config["model"],
        "training": config["training"],
        "data": config["data"],
        "tokenizer_path": config["data"].get("tokenizer_path"),
        "resume_from": str(resume_from) if resume_from is not None else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "device": str(device),
        "hardware": device_info(device).name,
        "dataset_windows": {name: len(ds) for name, ds in datasets.items()},
    }
    (run_dir / "reproducibility.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def resolve_resume(request: str | None, config: dict) -> Path | None:
    """Turn ``--resume`` into a checkpoint path, or ``None`` to start fresh.

    ``auto`` scans ``checkpoint.dir`` for the newest checkpoint that actually
    loads, so an interrupted run (power cut, kill) continues instead of
    restarting. A readable checkpoint is required for ``auto``; silently
    starting over would discard hours of training.
    """
    if request is None:
        return None
    if request != "auto":
        path = Path(request)
        if not path.is_file():
            raise FileNotFoundError(f"--resume checkpoint not found: {path}")
        return path
    root = config["checkpoint"].get("dir")
    if not root:
        raise KeyError("--resume auto needs checkpoint.dir in the config")
    path = newest_readable_checkpoint(root)
    if path is None:
        raise FileNotFoundError(f"--resume auto found no readable checkpoint under {root}")
    print(f"resuming from {path}")
    return path


DATA_FORMATS = ("tokens", "sft")


def build_datasets(config: dict, context_length: int) -> dict:
    """Train/val datasets for ``data.format``: ``tokens`` (packed .bin) or ``sft`` (masked .jsonl)."""
    data_format = config["data"].get("format", "tokens")
    if data_format not in DATA_FORMATS:
        raise ValueError(f"data.format must be one of {DATA_FORMATS}, got {data_format!r}")
    dataset_cls = SFTDataset if data_format == "sft" else TextDataset
    return {split: dataset_cls(config["data"][f"{split}_path"], context_length) for split in ("train", "val")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a configs/*.yaml file.")
    parser.add_argument("--resume", default=None, help="Checkpoint .pt to resume from, or 'auto' for the newest readable one.")
    parser.add_argument("--steps", type=int, default=None, help="Override training.max_steps.")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = resolve_device(config.get("device", "auto"))
    dtype = resolve_dtype(config.get("dtype", "float32"))
    seed = int(config["training"].get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    ctx = int(config["model"]["context_length"])
    batch_size = int(config["training"].get("batch_size", 2))
    datasets = build_datasets(config, ctx)
    train_loader = torch.utils.data.DataLoader(
        datasets["train"],
        batch_size=batch_size,
        sampler=EpochSampler(len(datasets["train"]), seed=seed),
    )
    val_loader = torch.utils.data.DataLoader(datasets["val"], batch_size=batch_size, shuffle=False)

    model = AtlasLLM(ModelConfig.from_dict(config["model"])).to(device=device, dtype=dtype)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} dtype={dtype} params={n_params:,}")

    if args.steps is not None:
        config["training"]["max_steps"] = args.steps

    resume_from = resolve_resume(args.resume, config)
    # A fine-tune starts from pretrained weights; a resumed fine-tune restores
    # them (and its optimizer) from its own checkpoint instead.
    init_from = config["training"].get("init_from")
    if init_from and resume_from is None:
        source = load_model_weights(init_from, model)
        print(f"initialized from {init_from} (pretrained step {source['step']})")

    run_dir = Path(config["checkpoint"]["dir"]) / f"run_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")
    write_reproducibility(run_dir, config, device, seed, datasets, resume_from=resume_from)

    trainer = Trainer(model, config, train_loader, val_loader, device=device, seed=seed, run_dir=run_dir)
    summary = trainer.train(resume_from=resume_from)

    print(f"\nFinished {config['training']['max_steps']} steps")
    print(f"  train loss: {summary['train_loss_first']:.4f} -> {summary['train_loss_last']:.4f}")
    if summary["best_val_loss"] is not None:
        print(f"  best val loss: {summary['best_val_loss']:.4f}")
    print(f"  last: {summary['last_checkpoint']}")
    if summary["best_checkpoint"]:
        print(f"  best: {summary['best_checkpoint']}")


if __name__ == "__main__":
    sys.exit(main())
