"""Integration tests for generator + discriminator bank."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from celery.models.xeno_architect import XenoArchitect


def _fixed_aa_tokens(batch: int, length: int) -> torch.Tensor:
    """Fixed AA token IDs (canonical range) for shape/propagation tests."""
    cycle = torch.arange(5, 25)
    rows = []
    for b in range(batch):
        rows.append(cycle[(torch.arange(length) + b) % len(cycle)])
    return torch.stack(rows, dim=0)


@pytest.fixture(scope="module")
def small_model() -> XenoArchitect:
    return XenoArchitect(
        n_genes=128,
        latent_dim=64,
        condition_dim=64,
        n_generator_heads=2,
        n_generator_layers=2,
        n_discriminator_heads=2,
        n_discriminator_layers=2,
    )


class TestFullDesignPipeline:
    def test_generator_runs_without_error(self, small_model: XenoArchitect) -> None:
        small_model.eval()
        cond = torch.full((2, 64), 0.01, dtype=torch.float32)
        with torch.no_grad():
            output = small_model.generator.generate(
                conditioning_vector=cond,
                max_new_tokens=30,
                temperature=1.0,
            )
        assert "generated_tokens" in output
        assert output["generated_tokens"].shape[0] == 2

    def test_discriminator_runs_on_generated(self, small_model: XenoArchitect) -> None:
        small_model.eval()
        B, L = 2, 40
        token_ids = _fixed_aa_tokens(B, L)
        attn_mask = torch.ones(B, L, dtype=torch.bool)
        with torch.no_grad():
            output = small_model.discriminator_bank(token_ids, attn_mask)
        assert "safety_score" in output
        assert "passes_safety_gate" in output
        assert output["safety_score"].shape == (B,)
        assert output["passes_safety_gate"].shape == (B,)

    def test_safety_scores_bounded(self, small_model: XenoArchitect) -> None:
        small_model.eval()
        B, L = 4, 50
        token_ids = _fixed_aa_tokens(B, L)
        attn_mask = torch.ones(B, L, dtype=torch.bool)
        with torch.no_grad():
            output = small_model.discriminator_bank(token_ids, attn_mask)
        safety = output["safety_score"].numpy()
        assert np.all(safety >= 0.0)
        assert np.all(safety <= 1.0)

    def test_oncogenic_probability_bounded(self, small_model: XenoArchitect) -> None:
        small_model.eval()
        B, L = 4, 50
        token_ids = _fixed_aa_tokens(B, L)
        attn_mask = torch.ones(B, L, dtype=torch.bool)
        with torch.no_grad():
            output = small_model.discriminator_bank(token_ids, attn_mask)
        onco_p = output["oncology"]["oncogenic_probability"].numpy()
        assert np.all(onco_p >= 0.0)
        assert np.all(onco_p <= 1.0)
