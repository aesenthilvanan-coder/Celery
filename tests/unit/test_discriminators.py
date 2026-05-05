"""Discriminator bank unit tests."""

import torch

from celery.models.discriminators.discriminator_bank import DiscriminatorBank


def test_discriminator_bank_forward() -> None:
    disc = DiscriminatorBank()
    B, L = 2, 40
    cycle = torch.arange(5, 25)
    tok = torch.stack([cycle[(torch.arange(L) + b) % len(cycle)] for b in range(B)], dim=0)
    mask = torch.ones(B, L, dtype=torch.bool)
    out = disc(tok, mask)
    assert out["safety_score"].shape == (B,)
    assert out["passes_safety_gate"].shape == (B,)
    assert out["structural"]["aggregation_risk"].shape == (B,)
    assert out["structural"]["domain_interference_risk"].shape == (B,)
    assert out["aggregation_risk"].shape == (B,)
    assert out["domain_interference_risk"].shape == (B,)
