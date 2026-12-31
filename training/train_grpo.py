"""GRPO: reinforcement learning from a checkable reward (Milestone 12).

    python -m training.train_grpo --config configs/reasoning_grpo.yaml [--resume auto]

Each step, for ``prompts_per_step`` addition problems:

    1. sample a group of G completions from the current policy   (no grad)
    2. reward r_i = 1 if the answer is exactly a + b, else 0
    3. group-relative advantage  A_i = (r_i - mean(r)) / (std(r) + eps)
       (a group where every r_i is equal carries no signal and is skipped)
    4. loss per completion token t of sample i:
           -A_i * log pi(t)  +  beta * KL_t
       KL_t = exp(ref - logp) - (ref - logp) - 1   (k3 estimator, >= 0)
       averaged over each completion's tokens, then over completions.

One update per batch of samples, so the policy that sampled is the policy
being updated: the PPO ratio is exactly 1 and needs no clipping. ``ref`` is
the frozen starting checkpoint; the KL term keeps the policy from drifting
away from fluent output while it chases reward. Dropout is off throughout
so sampling and scoring see the same network.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import yaml

from data_pipeline.reasoning import instruction, is_correct, problems
from data_pipeline.sft import IGNORE_INDEX, format_prompt
from inference.engine import InferenceEngine
from training.checkpoint import load_checkpoint, newest_readable_checkpoint, save_checkpoint
from training.trainer import adamw_param_groups


def group_advantages(rewards: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """[G] rewards -> [G] advantages, zero when the group has no spread."""
    std = rewards.std(unbiased=False)
    if std == 0:
        return torch.zeros_like(rewards)
    return (rewards - rewards.mean()) / (std + eps)


def completion_logprobs(model, prompt_ids: list[int], completions: list[list[int]], pad_id: int,
                        device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token log-probabilities of each completion given the prompt.

    Returns ``(logp [N, L], mask [N, L])`` where L is the longest completion;
    ``mask`` is 1 on real completion tokens. Rows are right-padded, which the
    causal mask makes harmless for the positions that are scored.
    """
    n, p = len(completions), len(prompt_ids)
    length = max(len(c) for c in completions)
    seq = torch.full((n, p + length), pad_id, dtype=torch.long, device=device)
    targets = torch.full((n, length), IGNORE_INDEX, dtype=torch.long, device=device)
    for i, c in enumerate(completions):
        seq[i, :p] = torch.tensor(prompt_ids, device=device)
        seq[i, p:p + len(c)] = torch.tensor(c, device=device)
        targets[i, :len(c)] = torch.tensor(c, device=device)
    logits = model(seq[:, :-1])[:, p - 1:]  # positions predicting completion tokens: [N, L, V]
    mask = targets != IGNORE_INDEX
    logp = torch.log_softmax(logits.float(), dim=-1).gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return logp * mask, mask.float()


def grpo_loss(logp: torch.Tensor, ref_logp: torch.Tensor, mask: torch.Tensor, adv: torch.Tensor,
              beta: float) -> tuple[torch.Tensor, float]:
    """Mean over completions of the token-averaged policy-gradient + KL loss."""
    diff = (ref_logp - logp) * mask
    kl = (torch.exp(diff) - diff - 1) * mask
    per_token = -adv.unsqueeze(1) * logp + beta * kl
    per_seq = per_token.sum(1) / mask.sum(1).clamp(min=1)
    return per_seq.mean(), (kl.sum() / mask.sum()).item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", default=None, help="'auto' resumes from the newest checkpoint in checkpoint.dir")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    gen, train = config["reasoning"], config["training"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(train["seed"]))

    engine = InferenceEngine.from_checkpoint(train["init_from"], device=device)
    policy, tok = engine.model, engine.tokenizer
    ref = InferenceEngine.from_checkpoint(train["init_from"], device=device).model
    ref.requires_grad_(False)
    policy.eval()  # no dropout: sampling and scoring must see the same network
    ref.eval()
    optimizer = torch.optim.AdamW(
        adamw_param_groups(policy, float(train["weight_decay"]), str(train.get("weight_decay_scope", "all"))),
        lr=float(train["learning_rate"]),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)  # constant lr

    root = Path(config["checkpoint"]["dir"])
    start = 0
    resume = newest_readable_checkpoint(root) if args.resume == "auto" else args.resume
    if resume:
        start = load_checkpoint(resume, model=policy, optimizer=optimizer, scheduler=scheduler).step
        run_dir = Path(resume).parent
        print(f"resuming from {resume} (step {start})")
    else:
        run_dir = root / time.strftime("run_%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    pairs = problems(gen["seed"], gen["count"], gen["min_digits"], gen["max_digits"])
    rng = random.Random(int(train["seed"]) + start)
    group, per_step, beta = int(train["group_size"]), int(train["prompts_per_step"]), float(train["beta"])
    max_new = int(train["max_new_tokens"])
    temperature = float(train.get("temperature", 1.0))
    metrics_path = run_dir / "metrics.jsonl"
    for step in range(start, int(train["max_steps"])):
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        rewards_all, kls, used = [], [], 0
        for a, b in rng.sample(pairs, per_step):
            prompt = format_prompt(instruction(a, b))
            prompt_ids = engine.prompt_ids(prompt, max_new)
            completions = engine.sample_group(prompt, group, max_new, temperature, seed=rng.randrange(2**31))
            rewards = torch.tensor([float(is_correct(tok.decode(c), a, b)) for c in completions], device=device)
            rewards_all.append(rewards.mean().item())
            adv = group_advantages(rewards)
            if not adv.any():
                continue
            used += 1
            logp, mask = completion_logprobs(policy, prompt_ids, completions, tok.eos_id, device)
            with torch.no_grad():
                ref_logp, _ = completion_logprobs(ref, prompt_ids, completions, tok.eos_id, device)
            loss, kl = grpo_loss(logp, ref_logp, mask, adv, beta)
            (loss / per_step).backward()
            kls.append(kl)
        grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), float(train["grad_clip"])).item() if used else 0.0
        if used:
            optimizer.step()
        row = {"step": step + 1, "reward": sum(rewards_all) / len(rewards_all), "groups_with_signal": used,
               "kl": sum(kls) / len(kls) if kls else 0.0, "grad_norm": grad, "seconds": round(time.time() - t0, 2)}
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if (step + 1) % int(config["logging"]["log_every"]) == 0:
            print(f"step {row['step']}: reward={row['reward']:.3f} signal={used}/{per_step} "
                  f"kl={row['kl']:.4f} grad={grad:.3f} {row['seconds']}s/step", flush=True)
        if (step + 1) % int(config["checkpoint"]["save_every"]) == 0 or step + 1 == int(train["max_steps"]):
            save_checkpoint(run_dir / "last.pt", model=policy, optimizer=optimizer, scheduler=scheduler,
                            step=step + 1, config=config, metrics=row)
    print(f"Finished {train['max_steps']} steps -> {run_dir / 'last.pt'}")


if __name__ == "__main__":
    main()
