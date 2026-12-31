"""Milestone 12 evaluation: exact-match accuracy on held-out addition problems.

    python -m evaluation.reasoning --checkpoint checkpoints/reasoning_think/run_<ts>/best.pt \
        --config configs/reasoning_think.yaml --out reports/data/reasoning/think.json

Decoding is greedy by default, so the score is deterministic; ``--temperature``
measures sampled accuracy (what GRPO's reward sees). An answer counts only
when the ``Answer:`` line after ``</think>`` equals ``a + b``; a generation that
runs out of tokens before answering is a failure, reported as truncated.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from data_pipeline.reasoning import held_out_problems, instruction, parse_answer
from data_pipeline.sft import format_prompt
from inference.engine import InferenceEngine


def evaluate(engine: InferenceEngine, pairs: list[tuple[int, int]], max_new_tokens: int = 160,
             temperature: float = 0.0, seed: int = 0) -> dict:
    """Accuracy overall and by operand length (digits of the larger operand)."""
    by_digits: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    correct = truncated = 0
    samples = []
    for i, (a, b) in enumerate(pairs):
        g = engine.generate(format_prompt(instruction(a, b)), max_new_tokens=max_new_tokens,
                            temperature=temperature, seed=seed + i)
        completion = engine.tokenizer.decode(g.token_ids[g.prompt_tokens:])
        ok = parse_answer(completion) == a + b
        correct += ok
        truncated += g.finished_reason == "max_len"
        bucket = by_digits[len(str(max(a, b)))]
        bucket[0] += ok
        bucket[1] += 1
        if i < 5:
            samples.append({"a": a, "b": b, "completion": completion, "correct": ok})
    n = len(pairs)
    return {
        "n": n,
        "accuracy": correct / n,
        "truncated": truncated,
        "by_digits": {d: {"n": t, "accuracy": c / t} for d, (c, t) in sorted(by_digits.items())},
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True, help="reasoning_*.yaml (held-out problems come from it)")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N problems")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--digits", type=int, nargs=2, metavar=("MIN", "MAX"), default=None,
                        help="Override the operand digit range (e.g. 7 8 to test longer numbers than trained)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.digits:
        config["reasoning"].update(min_digits=args.digits[0], max_digits=args.digits[1])
    pairs = held_out_problems(config)[: args.limit]
    engine = InferenceEngine.from_checkpoint(args.checkpoint, device=args.device)
    result = {"checkpoint": args.checkpoint, "temperature": args.temperature,
              "digits": [config["reasoning"]["min_digits"], config["reasoning"]["max_digits"]],
              **evaluate(engine, pairs, args.max_tokens, args.temperature)}
    print(f"accuracy {result['accuracy']:.1%} on {result['n']} problems "
          f"(truncated {result['truncated']}, T={args.temperature})")
    for d, row in result["by_digits"].items():
        print(f"  {d} digits: {row['accuracy']:.1%} (n={row['n']})")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
