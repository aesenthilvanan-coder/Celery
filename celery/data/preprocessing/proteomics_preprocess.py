"""Normalize proteomics intensities (log2 + z-score per run)."""

from __future__ import annotations

import numpy as np
import torch


def log2_normalize(x: torch.Tensor, pseudocount: float = 1.0) -> torch.Tensor:
    return torch.log2(x + pseudocount)


def zscore(x: torch.Tensor, dim: int = 0, eps: float = 1e-8) -> torch.Tensor:
    m = x.mean(dim=dim, keepdim=True)
    s = x.std(dim=dim, keepdim=True).clamp_min(eps)
    return (x - m) / s
