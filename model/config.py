"""Model configuration — single source of truth for architecture hyperparameters.

All model modules receive a :class:`ModelConfig`; no architecture code reads
YAML or CLI arguments directly (AGENTS.md Rule 8, 12).
"""

from dataclasses import asdict, dataclass

INIT_SCHEMES = ("default", "scaled")
POSITIONAL_TYPES = ("learned", "rope")
FFN_TYPES = ("gelu", "swiglu")


@dataclass(frozen=True)
class ModelConfig:
    """Transformer architecture hyperparameters.

    Shapes: [B,T] -> [B,T,D] -> logits [B,T,V]
    ```

    Attributes:
        vocab_size: Vocabulary size V (LM head / embedding rows).
        context_length: Maximum sequence length T.
        d_model: Model/hidden dimension D.
        n_layers: Number of transformer blocks.
        n_heads: Number of attention heads H (must divide d_model).
        d_ff: Feed-forward inner dimension.
        dropout: Dropout rate applied inside attention and FFN.
        bias: Whether linear layers learn a bias term.
        init: ``default`` keeps PyTorch's per-layer init (embeddings N(0, 1));
            ``scaled`` uses N(0, 0.02) everywhere and N(0, 0.02 / sqrt(2L)) on
            the two residual output projections per block (GPT-2).
        tie_embeddings: share one [V, D] matrix between the token embedding
            and the LM head. Requires ``init: scaled``.
        positional: ``learned`` absolute embeddings added to the input, or
            ``rope`` rotary embeddings applied to Q and K in every layer.
        ffn: ``gelu`` two-matrix MLP, or ``swiglu`` gated three-matrix MLP
            (set ``d_ff`` to ~2/3 of the GELU value for equal parameters).

    The defaults reproduce the AtlasBase-v1/v2 architecture exactly, so older
    checkpoints and configs load unchanged.
    """

    vocab_size: int
    context_length: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    dropout: float = 0.0
    bias: bool = False
    init: str = "default"
    tie_embeddings: bool = False
    positional: str = "learned"
    ffn: str = "gelu"

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.context_length <= 0:
            raise ValueError(f"context_length must be positive, got {self.context_length}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must divide d_model ({self.d_model}) "
                "so each head gets an integer head_dim"
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if not 0.0 <= self.dropout <= 1.0:
            raise ValueError(f"dropout must be in [0, 1], got {self.dropout}")
        for field, value, allowed in (
            ("init", self.init, INIT_SCHEMES),
            ("positional", self.positional, POSITIONAL_TYPES),
            ("ffn", self.ffn, FFN_TYPES),
        ):
            if value not in allowed:
                raise ValueError(f"{field} must be one of {allowed}, got {value!r}")
        if self.positional == "rope" and (self.d_model // self.n_heads) % 2:
            raise ValueError(
                f"rope rotates pairs of dimensions, so head_dim "
                f"({self.d_model // self.n_heads}) must be even"
            )
        if self.tie_embeddings and self.init != "scaled":
            # PyTorch's default embedding init is N(0, 1); used as the LM head
            # it makes initial logits ~sqrt(D) wide. Measured on the 48M
            # config: initial loss 323.8 vs ln(V) = 9.68 expected.
            raise ValueError("tie_embeddings requires init: scaled")

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """Build from a YAML ``model:`` section, rejecting unknown fields."""
        known = set(asdict(cls(1, 1, 1, 1, 1, 1)))
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown model config field(s): {sorted(unknown)}")
        return cls(**{k: v for k, v in data.items() if k in known})
