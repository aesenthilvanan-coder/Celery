"""Unit tests for DomainWeaver."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from celery.data.preprocessing.sequence_tokenizer import AA_VOCAB_SIZE
from celery.models.generator.domain_weaver import DomainWeaver, pLDDTHead


def _aa_tokens(batch: int, length: int) -> torch.Tensor:
    cycle = torch.arange(5, 25)
    return torch.stack([cycle[(torch.arange(length) + b) % len(cycle)] for b in range(batch)], dim=0)


class TestDomainWeaver:
    @pytest.fixture
    def weaver(self) -> DomainWeaver:
        return DomainWeaver(
            latent_dim=128,
            condition_dim=128,
            n_heads=4,
            n_layers=2,
            max_seq_len=100,
        )

    def test_forward_pass_shapes(self, weaver: DomainWeaver) -> None:
        B, L = 2, 50
        input_tokens = _aa_tokens(B, L)
        conditioning = torch.full((B, 128), 0.02, dtype=torch.float32)
        outputs = weaver(input_tokens, conditioning)
        assert outputs["token_logits"].shape == (B, L, AA_VOCAB_SIZE)
        assert outputs["plddt_scores"].shape == (B, L)
        assert outputs["instability_scores"].shape == (B, L)
        assert outputs["domain_assignment_logits"].shape == (B, L, 4)

    def test_plddt_scores_in_range(self, weaver: DomainWeaver) -> None:
        B, L = 2, 30
        input_tokens = _aa_tokens(B, L)
        conditioning = torch.full((B, 128), 0.02, dtype=torch.float32)
        outputs = weaver(input_tokens, conditioning)
        plddt = outputs["plddt_scores"]
        assert plddt.min() >= 0.0
        assert plddt.max() <= 100.0

    def test_instability_scores_in_range(self, weaver: DomainWeaver) -> None:
        B, L = 2, 30
        input_tokens = _aa_tokens(B, L)
        conditioning = torch.full((B, 128), 0.02, dtype=torch.float32)
        outputs = weaver(input_tokens, conditioning)
        inst = outputs["instability_scores"]
        assert inst.min() >= 0.0
        assert inst.max() <= 1.0

    def test_generate_produces_valid_tokens(self, weaver: DomainWeaver) -> None:
        B = 2
        conditioning = torch.full((B, 128), 0.02, dtype=torch.float32)
        torch.manual_seed(0)
        gen_output = weaver.generate(conditioning_vector=conditioning, max_new_tokens=20)
        tokens = gen_output["generated_tokens"]
        assert tokens.shape[0] == B
        assert tokens.shape[1] <= 22
        assert tokens.min() >= 0
        assert tokens.max() < AA_VOCAB_SIZE

    def test_domain_conditioning_affects_output(self, weaver: DomainWeaver) -> None:
        B = 4
        conditioning = torch.full((B, 128), 0.02, dtype=torch.float32)
        tokens = _aa_tokens(B, 20)
        out_a = weaver(tokens, conditioning, domain_id=0)
        out_b = weaver(tokens, conditioning, domain_id=1)
        assert not torch.allclose(out_a["token_logits"], out_b["token_logits"])


class TestpLDDTHead:
    def test_output_range(self) -> None:
        head = pLDDTHead(dim=64, n_bins=50)
        features = torch.full((4, 30, 64), 0.03, dtype=torch.float32)
        output = head(features)
        scores = output["plddt_scores"]
        assert scores.shape == (4, 30)
        assert scores.min() >= 0.0
        assert scores.max() <= 100.0

    def test_logits_sum_to_one(self) -> None:
        head = pLDDTHead(dim=64, n_bins=50)
        features = torch.full((2, 10, 64), 0.03, dtype=torch.float32)
        output = head(features)
        probs = F.softmax(output["plddt_logits"], dim=-1)
        sums = probs.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
