"""Build low-dimensional oncogenic risk features from marker tables."""

from __future__ import annotations

import torch


def markers_to_score(marker_values: torch.Tensor, invert_indices: list[int] | None = None) -> torch.Tensor:
    """Average expression with optional inversion for tumor suppressors."""
    x = marker_values.clone()
    if invert_indices:
        for i in invert_indices:
            if 0 <= i < x.shape[-1]:
                x[..., i] = 1.0 - x[..., i]
    return x.mean(dim=-1)
