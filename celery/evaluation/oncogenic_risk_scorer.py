"""Wrap DiscriminatorBank oncology head for a batch."""

from __future__ import annotations

import torch

from celery.models.discriminators.discriminator_bank import DiscriminatorBank


@torch.no_grad()
def mean_oncogenic_probability(
    disc: DiscriminatorBank,
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> float:
    disc.eval()
    out = disc(token_ids, attention_mask)
    return float(out["oncology"]["oncogenic_probability"].mean().item())
