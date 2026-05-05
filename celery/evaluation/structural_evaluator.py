"""Heuristic structural evaluation from pLDDT tensors."""

from __future__ import annotations

import torch


def mean_plddt(plddt: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    if mask is None:
        return float(plddt.mean())
    m = mask.bool()
    if not m.any():
        return float(plddt.mean())
    return float(plddt[m].mean())
