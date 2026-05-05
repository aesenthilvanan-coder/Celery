"""Structural supervision helpers."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mse_plddt(pred: torch.Tensor, target: torch.Tensor | None) -> torch.Tensor:
    if target is None:
        return pred.new_tensor(0.0)
    return F.mse_loss(pred / 100.0, target / 100.0)
