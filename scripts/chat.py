"""Interactive chat REPL for a trained AtlasLLM checkpoint.

    python -m scripts.chat --checkpoint <ckpt> --config <config.yaml>
    python -m scripts.chat --checkpoint <ckpt> --safety [--policy safety/policy.yaml]
    python -m scripts.chat --checkpoint <sft ckpt> --instruct   # instruction-tuned model

Each prompt is completed with the KV cache and streamed token-by-token. With
``--safety`` the prompt and the response pass through the policy filters, which
means the response is generated in one piece (output filtering cannot retract
already-printed tokens). Type ``quit`` / ``exit`` (or Ctrl-C) to leave. Empty
lines are skipped.

The model/sampling flags, loading, and safety-warning helpers here are shared
with the browser front end (``scripts/web_chat.py``) so the two never drift.
"""

import argparse
import logging
import sys
from typing import BinaryIO

from data_pipeline.sft import format_prompt
from inference.engine import InferenceEngine
from safety.guardrails import GuardedResponse, Guardrails
from safety.policy import load_policy


def add_model_args(parser: argparse.ArgumentParser, device: str) -> None:
    """Checkpoint, mode, safety, device, and sampling-default flags."""
    parser.add_argument("--checkpoint", required=True, help="Path to a training checkpoint (.pt)")
    parser.add_argument("--config", help="Training config YAML (auto-loaded from the checkpoint when omitted)")
    parser.add_argument("--device", default=device, help=f"cpu | cuda | auto (default {device})")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, help="Seed for reproducible sampling")
    parser.add_argument(
        "--no-repeat-ngram-size", type=int, default=4,
        help="Ban ids that would repeat an n-gram of this size (default 4; 0 disables)",
    )
    parser.add_argument("--safety", action="store_true", help="Filter prompts and responses through the safety policy")
    parser.add_argument(
        "--instruct", action="store_true",
        help="Wrap each message in the SFT prompt format (for instruction-tuned checkpoints)",
    )
    parser.add_argument("--policy", help="Policy YAML (default: safety/policy.yaml)")


def generate_kwargs(args: argparse.Namespace) -> dict:
    """``engine.generate`` / ``engine.stream`` keyword arguments from the flags."""
    return {
        "max_new_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "seed": args.seed,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
    }


def load(args: argparse.Namespace, source: BinaryIO | None = None) -> tuple[InferenceEngine, Guardrails | None]:
    """Build the engine, plus guardrails when ``--safety`` is on.

    ``source`` is the checkpoint already read into memory (default: read ``--checkpoint``).
    """
    engine = InferenceEngine.from_checkpoint(
        source if source is not None else args.checkpoint, config=args.config, tokenizer=None, device=args.device
    )
    if not args.safety:
        return engine, None
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    return engine, Guardrails(engine, load_policy(args.policy) if args.policy else None)


def to_model_prompt(message: str, instruct: bool) -> str:
    """The exact string fed to the model for a user message."""
    return format_prompt(message) if instruct else message


def safety_warnings(guarded: GuardedResponse) -> list[str]:
    """Reasons of the input/output decisions that warned (did not block)."""
    return [d.reason for d in (guarded.input, guarded.output) if d is not None and d.action == "warn"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a trained AtlasLLM checkpoint.")
    add_model_args(parser, device="auto")
    args = parser.parse_args()

    engine, guardrails = load(args)
    if guardrails is not None:
        print(f"safety: on ({len(guardrails.policy.input_rules)} input rules, "
              f"{len(guardrails.policy.output_rules)} output rules)")

    print(f"AtlasLLM chat — q to quit (model: {type(engine.model).__name__})")
    while True:
        try:
            prompt = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt.strip():
            continue
        if prompt.strip().lower() in {"quit", "exit", "q"}:
            break
        prompt = to_model_prompt(prompt, args.instruct)

        sys.stdout.write("atlas> ")
        if guardrails is not None:
            guarded = guardrails.complete(prompt, **generate_kwargs(args))
            print(guarded.text.strip())
            for reason in safety_warnings(guarded):
                print(f"  [safety warning: {reason}]")
            continue
        for chunk in engine.stream(prompt, **generate_kwargs(args)):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        print()


if __name__ == "__main__":
    main()
