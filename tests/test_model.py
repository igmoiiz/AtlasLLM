"""Tests for the full AtlasLLM transformer and the language-modeling loss.

Covers mandatory checks from AGENTS.md Rule 23: output shapes, causal masking
at model level, gradient flow, forward pass, loss calculation, and checkpoint
(state_dict) reload.
"""

import math

import pytest
import torch

from model.atlas_llm import AtlasLLM
from model.config import ModelConfig
from training.loss import lm_cross_entropy

V, T, B = 256, 16, 2


def make_config(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=V,
        context_length=T,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        bias=False,
    )
    base.update(overrides)
    return ModelConfig(**base)


@pytest.fixture
def model() -> AtlasLLM:
    torch.manual_seed(0)
    return AtlasLLM(make_config())


def test_forward_output_shape(model: AtlasLLM) -> None:
    logits = model(torch.randint(0, V, (B, T)))
    assert logits.shape == (B, T, V)


def test_forward_is_pure_tensor(model: AtlasLLM) -> None:
    """Model purity (AGENTS.md Rule 8): forward returns tensors, not tuples."""
    out = model(torch.randint(0, V, (B, T)))
    assert isinstance(out, torch.Tensor)


def test_logits_are_well_conditioned(model: AtlasLLM) -> None:
    logits = model(torch.randint(0, V, (B, T)))
    assert torch.all(torch.isfinite(logits))
    assert logits.dtype == torch.float32


def test_causal_at_model_level(model: AtlasLLM) -> None:
    """Changing only future tokens must not change earlier-prefix logits."""
    model.eval()
    ids = torch.randint(0, V, (B, T))
    altered = ids.clone()
    altered[:, T // 2 :] = torch.randint(0, V, (B, T - T // 2))
    out1 = model(ids)
    out2 = model(altered)
    assert torch.allclose(out1[:, : T // 2], out2[:, : T // 2], atol=1e-5, rtol=1e-5)


def test_gradient_flows_through_every_parameter(model: AtlasLLM) -> None:
    ids = torch.randint(0, V, (B, T))
    targets = torch.randint(0, V, (B, T))
    loss = lm_cross_entropy(model(ids), targets)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} did not receive a gradient"
        assert not torch.all(param.grad == 0), f"{name} has a zero gradient"


def test_loss_is_positive_scalar(model: AtlasLLM) -> None:
    ids = torch.randint(0, V, (B, T))
    targets = torch.randint(0, V, (B, T))
    loss = lm_cross_entropy(model(ids), targets)
    assert loss.dim() == 0
    assert loss.detach().item() > 0.0


def test_loss_on_constant_logits_is_log_vocab() -> None:
    """Uniform logits must give exactly log(V) (nt ~ log V at init)."""
    logits = torch.zeros(B * T, V)
    targets = torch.randint(0, V, (B * T,))
    loss = lm_cross_entropy(logits, targets)
    assert float(loss) == pytest.approx(math.log(V), rel=1e-5)


def test_loss_decreases_with_perfect_prediction() -> None:
    """A model that already predicts the targets must be at the loss floor."""
    logits = torch.randn(B * T, V)
    targets = torch.randint(0, V, (B * T,))
    perfect = logits.clone()
    perfect[torch.arange(B * T), targets] += 50.0  # strongly favor the true token
    loss_perfect = float(lm_cross_entropy(perfect, targets))
    loss_random = float(lm_cross_entropy(logits, targets))
    assert 0.0 <= loss_perfect < 0.1 < loss_random


def test_state_dict_roundtrip(model: AtlasLLM, tmp_path) -> None:
    """Save/load weights (checkpoint reload, Rule 23) preserves behavior."""
    ids = torch.randint(0, V, (B, T))
    before = model(ids)
    ckpt = tmp_path / "model.pt"
    torch.save(model.state_dict(), ckpt)
    torch.manual_seed(1)
    restored = AtlasLLM(make_config())
    assert not torch.allclose(restored(ids), before)  # different init
    restored.load_state_dict(torch.load(ckpt, weights_only=True), strict=True)
    assert torch.allclose(restored(ids), before, atol=1e-6, rtol=1e-6)


def test_deterministic_init_with_seed() -> None:
    x = torch.randint(0, V, (B, T))
    torch.manual_seed(7)
    m1 = AtlasLLM(make_config())
    torch.manual_seed(7)
    m2 = AtlasLLM(make_config())
    assert m1(x).equal(m2(x))


def test_rejects_sequence_longer_than_context() -> None:
    model = AtlasLLM(make_config())
    with pytest.raises(ValueError):
        model(torch.randint(0, V, (1, T + 1)))


def test_positional_embeddings_differ_and_are_learnable() -> None:
    torch.manual_seed(3)
    model = AtlasLLM(make_config())
    pe = model.pos_emb.pos_emb.weight  # [T, D]
    assert not torch.allclose(pe[0], pe[1])
    assert pe.requires_grad
    assert pe.shape == (T, 64)


def test_embeddings_and_head_are_not_tied(model: AtlasLLM) -> None:
    """No weight tying initially (architecture.md decision 5)."""
    assert model.lm_head.weight is not model.token_emb.token_emb.weight
    assert model.lm_head.weight.shape == (V, 64)


@pytest.mark.parametrize("d_model,n_heads", [(64, 5), (128, 3)])
def test_config_rejects_heads_that_do_not_divide_model(d_model: int, n_heads: int) -> None:
    with pytest.raises(ValueError):
        make_config(d_model=d_model, n_heads=n_heads)


def test_config_rejects_nonpositive_dimensions() -> None:
    with pytest.raises(ValueError):
        make_config(d_model=0)
    with pytest.raises(ValueError):
        make_config(n_layers=0)


# ---------------------------------------------------------------------------
# A/B architecture switches (defaults reproduce AtlasBase-v1/v2)
# ---------------------------------------------------------------------------

AB_VARIANTS = [
    dict(init="scaled"),
    dict(init="scaled", tie_embeddings=True),
    dict(positional="rope"),
    dict(ffn="swiglu", d_ff=86),
    dict(init="scaled", tie_embeddings=True, positional="rope", ffn="swiglu", d_ff=86),
]


@pytest.mark.parametrize("overrides", AB_VARIANTS)
def test_variant_forward_causality_and_gradients(overrides) -> None:
    torch.manual_seed(0)
    model = AtlasLLM(make_config(**overrides)).eval()
    ids = torch.randint(0, V, (B, T))
    logits = model(ids)
    assert logits.shape == (B, T, V) and torch.all(torch.isfinite(logits))

    changed = ids.clone()
    changed[:, T // 2 :] = (changed[:, T // 2 :] + 1) % V
    assert torch.allclose(model(changed)[:, : T // 2], logits[:, : T // 2], atol=1e-6)

    model.train()
    lm_cross_entropy(model(ids), ids).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.any(param.grad != 0), name


@pytest.mark.parametrize("overrides", AB_VARIANTS)
def test_variant_kv_cache_matches_full_forward(overrides) -> None:
    torch.manual_seed(0)
    model = AtlasLLM(make_config(**overrides)).eval()
    ids = torch.randint(0, V, (1, T))
    full = model(ids)
    pairs = [(None, None)] * model.config.n_layers
    logits, pairs = model(ids[:, :5], past_key_values=pairs)
    steps = [logits]
    for i in range(5, T):
        logits, pairs = model(ids[:, i : i + 1], past_key_values=pairs)
        steps.append(logits)
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-5)


def test_default_config_keeps_the_v2_state_dict_keys() -> None:
    """Old checkpoints must load: defaults add no parameters and no buffers."""
    keys = set(AtlasLLM(make_config()).state_dict())
    assert "pos_emb.pos_emb.weight" in keys
    assert not any("rope" in k or "w3" in k for k in keys)


def test_tied_embeddings_share_one_matrix() -> None:
    model = AtlasLLM(make_config(init="scaled", tie_embeddings=True))
    assert model.lm_head.weight is model.token_emb.token_emb.weight
    untied = AtlasLLM(make_config(init="scaled"))
    saved = V * 64
    assert sum(p.numel() for p in untied.parameters()) - sum(p.numel() for p in model.parameters()) == saved


def test_tied_embeddings_survive_state_dict_roundtrip(tmp_path) -> None:
    model = AtlasLLM(make_config(init="scaled", tie_embeddings=True))
    torch.save(model.state_dict(), tmp_path / "m.pt")
    fresh = AtlasLLM(make_config(init="scaled", tie_embeddings=True))
    fresh.load_state_dict(torch.load(tmp_path / "m.pt", weights_only=True))
    assert fresh.lm_head.weight is fresh.token_emb.token_emb.weight
    assert torch.equal(fresh.lm_head.weight, model.lm_head.weight)


def test_tied_embeddings_require_scaled_init() -> None:
    with pytest.raises(ValueError, match="tie_embeddings requires init: scaled"):
        make_config(tie_embeddings=True)


def test_scaled_init_statistics() -> None:
    torch.manual_seed(0)
    cfg = make_config(init="scaled", d_model=128, d_ff=512, n_layers=4, n_heads=4, vocab_size=4096)
    model = AtlasLLM(cfg)
    assert abs(model.token_emb.token_emb.weight.std().item() - 0.02) < 0.002
    assert abs(model.blocks[0].attn.wq.weight.std().item() - 0.02) < 0.002
    residual = 0.02 / math.sqrt(2 * cfg.n_layers)
    assert abs(model.blocks[0].attn.wo.weight.std().item() - residual) < 0.001
    assert abs(model.blocks[0].ffn.fc2.weight.std().item() - residual) < 0.001


def test_rope_has_no_positional_parameters_and_is_relative() -> None:
    from model.positional_encoding import RotaryEmbedding

    model = AtlasLLM(make_config(positional="rope"))
    assert model.pos_emb is None
    rope = RotaryEmbedding(head_dim=8, context_length=32)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    # q_m . k_n depends only on m - n: shift both positions by 7.
    a = (rope(q, offset=3) * rope(k, offset=1)).sum()
    b = (rope(q, offset=10) * rope(k, offset=8)).sum()
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(rope(q, offset=5).norm(), q.norm(), atol=1e-5)  # pure rotation


def test_swiglu_parameter_matched_to_gelu() -> None:
    gelu = AtlasLLM(make_config(d_model=512, d_ff=2048, n_heads=8))
    swiglu = AtlasLLM(make_config(d_model=512, d_ff=1365, n_heads=8, ffn="swiglu"))
    n_gelu = sum(p.numel() for p in gelu.parameters())
    n_swiglu = sum(p.numel() for p in swiglu.parameters())
    assert abs(n_gelu - n_swiglu) / n_gelu < 0.001


@pytest.mark.parametrize("field,value", [("init", "xavier"), ("positional", "alibi"), ("ffn", "relu")])
def test_config_rejects_unknown_variant(field, value) -> None:
    with pytest.raises(ValueError, match=field):
        make_config(**{field: value})


def test_rope_rejects_odd_head_dim() -> None:
    with pytest.raises(ValueError, match="even"):
        make_config(d_model=12, n_heads=4, positional="rope")
