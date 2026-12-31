"""GRPO pieces: group advantages, completion log-probs, and the loss."""

import torch

from model.atlas_llm import AtlasLLM
from model.config import ModelConfig
from training.train_grpo import completion_logprobs, group_advantages, grpo_loss


def tiny_model() -> AtlasLLM:
    torch.manual_seed(0)
    return AtlasLLM(ModelConfig(vocab_size=32, context_length=16, d_model=16, n_layers=1, n_heads=2,
                                d_ff=32, dropout=0.0, bias=False)).eval()


def test_group_advantages_are_zero_without_spread():
    assert not group_advantages(torch.tensor([1.0, 1.0, 1.0])).any()
    assert not group_advantages(torch.tensor([0.0, 0.0])).any()


def test_group_advantages_favour_correct_samples():
    adv = group_advantages(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert adv[0] > 0 and (adv[1:] < 0).all()
    assert abs(adv.sum().item()) < 1e-5


def test_completion_logprobs_match_a_manual_forward():
    model = tiny_model()
    prompt, completions = [1, 2, 3], [[4, 5], [6, 7, 8]]
    logp, mask = completion_logprobs(model, prompt, completions, pad_id=0, device="cpu")
    assert logp.shape == mask.shape == (2, 3)
    assert mask.tolist() == [[1, 1, 0], [1, 1, 1]]
    full = torch.log_softmax(model(torch.tensor([prompt + [6, 7]])), dim=-1)[0]
    # Token 8 is predicted from the last position of prompt + [6, 7].
    assert torch.allclose(logp[1, 2], full[-1, 8], atol=1e-5)
    assert logp[0, 2] == 0  # padding contributes nothing


def test_loss_is_zero_when_policy_equals_reference_and_no_advantage():
    logp = torch.tensor([[-1.0, -2.0]])
    mask = torch.ones_like(logp)
    loss, kl = grpo_loss(logp, logp.clone(), mask, torch.zeros(1), beta=0.1)
    assert loss.item() == 0 and kl == 0


def test_loss_gradient_raises_logprob_of_rewarded_sample():
    logp = torch.tensor([[-1.0, -1.0], [-1.0, -1.0]], requires_grad=True)
    mask = torch.ones(2, 2)
    loss, _ = grpo_loss(logp, logp.detach().clone(), mask, torch.tensor([1.0, -1.0]), beta=0.0)
    loss.backward()
    assert (logp.grad[0] < 0).all() and (logp.grad[1] > 0).all()  # descent raises row 0
