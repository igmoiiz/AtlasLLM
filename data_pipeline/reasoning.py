"""Synthetic reasoning data: multi-digit addition with checkable answers.

Usage:

    python -m data_pipeline.reasoning --config configs/reasoning_think.yaml
    python -m data_pipeline.reasoning --config configs/reasoning_direct.yaml

Milestone 12 (CONTEXT.md) teaches one narrow, verifiable skill. Each problem
``a + b`` is rendered two ways from the same seed, so the two SFT runs see the
same problems and differ only in the response:

    direct   Answer: 5 7 7 8 4
    think    <think>
             3 + 1 + 0 = 4, write 4 carry 0      (one line per column,
             ...                                  right to left)
             digits: 4 8 7 7 5
             </think>
             Answer: 5 7 7 8 4

Digits are written space-separated because the v3 BPE merges runs of digits
into irregular chunks ("48213" -> "48", "21", "3"); spaced, every digit is one
token. The markers are plain text: the vocabulary is fixed after pretraining
(data_pipeline.sft). The generated rows use the instruction-data schema and
go through :func:`data_pipeline.sft.build` unchanged.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import yaml

from data_pipeline import sft

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
_ANSWER = re.compile(r"^Answer: ((?:\d )*\d)\s*$", re.MULTILINE)


def spaced(n: int) -> str:
    """``48213`` -> ``"4 8 2 1 3"``: one token per digit."""
    return " ".join(str(n))


def instruction(a: int, b: int) -> str:
    return f"What is {spaced(a)} + {spaced(b)}?"


def trace(a: int, b: int) -> str:
    """Column addition, right to left, then the result digits in written order."""
    xs, ys = str(a)[::-1], str(b)[::-1]
    lines, written, carry = [], [], 0
    for i in range(max(len(xs), len(ys))):
        x = int(xs[i]) if i < len(xs) else 0
        y = int(ys[i]) if i < len(ys) else 0
        total = x + y + carry
        lines.append(f"{x} + {y} + {carry} = {total}, write {total % 10} carry {total // 10}")
        written.append(total % 10)
        carry = total // 10
    if carry:
        lines.append(f"write {carry}")
        written.append(carry)
    lines.append("digits: " + " ".join(map(str, written)))
    return "\n".join(lines)


def response(a: int, b: int, think: bool) -> str:
    answer = f"Answer: {spaced(a + b)}"
    return f"{THINK_OPEN}\n{trace(a, b)}\n{THINK_CLOSE}\n{answer}" if think else answer


def parse_answer(completion: str) -> int | None:
    """The integer on the ``Answer:`` line, or None if there is none.

    With thinking, only text after the last ``</think>`` counts, so a number
    inside the trace is never mistaken for the answer. An unclosed trace
    (generation ran out of tokens) is a failure.
    """
    if THINK_OPEN in completion:
        if THINK_CLOSE not in completion:
            return None
        completion = completion.rsplit(THINK_CLOSE, 1)[1]
    match = _ANSWER.search(completion)
    return int(match.group(1).replace(" ", "")) if match else None


def is_correct(completion: str, a: int, b: int) -> bool:
    return parse_answer(completion) == a + b


def problems(seed: int, count: int, min_digits: int, max_digits: int) -> list[tuple[int, int]]:
    """``count`` distinct ``(a, b)`` pairs; each operand's digit count is uniform in the range."""
    rng = random.Random(seed)

    def operand() -> int:
        d = rng.randint(min_digits, max_digits)
        return rng.randint(10 ** (d - 1) if d > 1 else 0, 10**d - 1)

    seen: set[tuple[int, int]] = set()
    while len(seen) < count:
        seen.add((operand(), operand()))
    return sorted(seen, key=lambda p: rng.random())


def write_records(pairs: list[tuple[int, int]], think: bool, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as out:
        for a, b in pairs:
            row = {"instruction": instruction(a, b), "context": "", "response": response(a, b, think),
                   "category": f"add_{len(str(max(a, b)))}"}
            out.write(json.dumps(row) + "\n")
    tmp.replace(path)
    return path


def held_out_problems(config: dict) -> list[tuple[int, int]]:
    """Held-out evaluation problems: a different seed, minus any training pair."""
    gen = config["reasoning"]
    train = set(problems(gen["seed"], gen["count"], gen["min_digits"], gen["max_digits"]))
    candidates = problems(gen["test_seed"], gen["test_count"] * 2, gen["min_digits"], gen["max_digits"])
    held_out = [p for p in candidates if p not in train]
    if len(held_out) < gen["test_count"]:
        raise ValueError(f"only {len(held_out)} held-out problems; widen the digit range or lower test_count")
    return held_out[: gen["test_count"]]


def build(config: dict) -> dict:
    gen = config["reasoning"]
    pairs = problems(gen["seed"], gen["count"], gen["min_digits"], gen["max_digits"])
    records = write_records(pairs, bool(gen["think"]), Path(config["sft"]["raw_dir"]) / "records.jsonl")
    print(f"  [generate] {len(pairs):,} problems (think={gen['think']}) -> {records}")
    return sft.build(config, records=records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    stats = build(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    print(json.dumps(stats["splits"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
