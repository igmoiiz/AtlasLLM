"""Positional information: learned absolute embeddings or rotary (RoPE).

Learned: each position index gets its own trainable vector [T, D], added to
the token embeddings once, before the first block.

RoPE (Su et al., 2021): no parameters. Inside every attention layer, each
pair of query/key dimensions (x1, x2) at position m is rotated by the angle
m * theta_i, with theta_i = base^(-2i / head_dim):

    x1' = x1 cos(m theta_i) - x2 sin(m theta_i)
    x2' = x1 sin(m theta_i) + x2 cos(m theta_i)

A rotation preserves length, and q_m . k_n then depends only on (m - n), so
attention sees relative position directly. Only one positional system is
active per configuration (``ModelConfig.positional``).
"""

import torch
from torch import nn


class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, context_length: int, d_model: int):
        super().__init__()
        self.pos_emb = nn.Embedding(context_length, d_model)

    def forward(self, seq_len: int, device: torch.device, offset: int = 0) -> torch.Tensor:
        # positions: [T] at absolute indices [offset, offset+seq_len)
        # returns [T, D] broadcastable over the batch dim; offset lets the KV
        # cache pick up embeddings exactly where a prefill left off.
        positions = torch.arange(offset, offset + seq_len, device=device)
        return self.pos_emb(positions)


class RotaryEmbedding(nn.Module):
    """Rotate Q/K pairs by position-dependent angles (no learned parameters)."""

    def __init__(self, head_dim: int, context_length: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
        theta = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)  # [hd/2]
        angles = torch.outer(torch.arange(context_length, dtype=torch.float32), theta)  # [T, hd/2]
        # Recomputable from the config, so kept out of the state_dict.
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        # x: [B, H, T, hd] at absolute positions [offset, offset + T)
        t = x.size(-2)
        cos = self.cos[offset : offset + t].to(x.dtype)  # [T, hd/2]
        sin = self.sin[offset : offset + t].to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]  # interleaved pairs, [B, H, T, hd/2]
        rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return rotated.flatten(-2)  # re-interleave -> [B, H, T, hd]
