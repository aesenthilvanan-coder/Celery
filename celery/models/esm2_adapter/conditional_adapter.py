"""FiLM-style conditioning adapter on sequence embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConditionalAdapter(nn.Module):
    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.to_scale_shift = nn.Linear(cond_dim, dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, D)
        cond: (B, C) broadcast per layer
        """
        scale, shift = self.to_scale_shift(cond).chunk(2, dim=-1)
        scale = scale.unsqueeze(1)
        shift = shift.unsqueeze(1)
        return x * (1 + torch.tanh(scale)) + shift
