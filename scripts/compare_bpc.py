"""Compare checkpoints with different tokenizers: bits/char on held-out SFT responses.

    python -m scripts.compare_bpc --data data/processed/sft_dolly/val.jsonl \
        --data-tokenizer tokenizer/model/atlasbase_v3 \
        v2=checkpoints/atlasbase_v2/run_20260915-201403/best.pt \
        v3=checkpoints/atlasbase_v3/run_20261231-183615/best.pt

Only examples that fit every model's context under its own tokenizer are
scored, so all models see exactly the same characters.
"""

import argparse
import json

from evaluation.perplexity import bits_per_char
from inference.engine import InferenceEngine
from tokenizer.tokenizer import AtlasTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="name=checkpoint.pt")
    parser.add_argument("--data", required=True, help="SFT .jsonl with prompt_ids/response_ids")
    parser.add_argument("--data-tokenizer", required=True, help="Tokenizer that wrote --data")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    data_tok = AtlasTokenizer.from_pretrained(args.data_tokenizer)
    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    # Drop the trailing <eos> from responses: it is a token, not text.
    pairs = [(data_tok.decode(r["prompt_ids"]), data_tok.decode(r["response_ids"][:-1])) for r in rows]

    engines = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        engines[name] = InferenceEngine.from_checkpoint(path, device=args.device)
    keep = [
        pair for pair in pairs
        if all(len(e.tokenizer.encode(pair[0])) + len(e.tokenizer.encode(pair[1])) <= e.model.config.context_length
               for e in engines.values())
    ]
    print(f"{len(keep)} of {len(pairs)} examples fit every model's context")
    for name, engine in engines.items():
        bpc, chars = bits_per_char(engine.model, engine.tokenizer, keep, engine.device)
        print(f"{name:20s} bpc={bpc:.4f}  ({chars:,} chars)")


if __name__ == "__main__":
    main()
