"""Small MLP mapping oncogenomic summary features to a risk embedding."""

from __future__ import annotations

import torch
import torch.nn as nn


class OncogenicRiskEncoder(nn.Module):
    def __init__(self, in_dim: int = 32, hidden: int = 64, out_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
