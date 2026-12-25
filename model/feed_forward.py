"""Feed-forward networks.

    FeedForward:  FFN(x) = dropout(GELU(xW1 + b1)W2 + b2)
    SwiGLU:       FFN(x) = dropout((SiLU(xW1) * xW3)W2)        (Shazeer, 2020)

SwiGLU has three matrices instead of two, so a parameter-matched comparison
uses d_ff_swiglu ~= 2/3 * d_ff_gelu.
"""

import torch
from torch import nn


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float, bias: bool):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D] -> [B, T, D]
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float, bias: bool):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=bias)  # gate branch
        self.w3 = nn.Linear(d_model, d_ff, bias=bias)  # value branch
        self.w2 = nn.Linear(d_ff, d_model, bias=bias)  # down projection
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D] -> gate, value [B, T, d_ff] -> [B, T, D]
        gate = nn.functional.silu(self.w1(x))
        return self.dropout(self.w2(gate * self.w3(x)))
