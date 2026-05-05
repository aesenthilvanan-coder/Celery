"""
Unit tests for utils, callbacks, loss helpers, augmentation, preprocessing,
delivery helpers, and inference helpers.  Brings 0 % coverage modules into scope.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import pytest


# ---------------------------------------------------------------------------
# celery.utils
# ---------------------------------------------------------------------------

class TestAminoAcidUtils:
    def test_compute_sequence_statistics_basic(self) -> None:
        from celery.utils.amino_acid_utils import compute_sequence_statistics
        stats = compute_sequence_statistics("MKTAYIAKQRGSEKLP")
        assert "molecular_weight_Da" in stats
        assert stats["sequence_length"] == 16
        assert 0.0 <= stats["idp_fraction"] <= 1.0

    def test_compute_sequence_statistics_empty(self) -> None:
        from celery.utils.amino_acid_utils import compute_sequence_statistics
        assert compute_sequence_statistics("") == {}

    def test_validate_sequence_valid(self) -> None:
        from celery.utils.amino_acid_utils import validate_sequence_characters
        ok, inv = validate_sequence_characters("MKTAYIAKQR")
        assert ok is True
        assert inv == []

    def test_validate_sequence_invalid(self) -> None:
        from celery.utils.amino_acid_utils import validate_sequence_characters
        ok, inv = validate_sequence_characters("MKTAYIAKQR12")
        assert ok is False
        assert "1" in inv


class TestRNAUtils:
    def test_dna_to_rna(self) -> None:
        from celery.utils.rna_utils import dna_to_rna
        assert dna_to_rna("ATGCTT") == "AUGCUU"

    def test_gc_fraction(self) -> None:
        from celery.utils.rna_utils import gc_fraction
        assert gc_fraction("GCGCGC") == pytest.approx(1.0)
        assert gc_fraction("AUAUAU") == pytest.approx(0.0)
        assert gc_fraction("") == pytest.approx(0.0)


class TestStructureUtils:
    def test_coil_annotation(self) -> None:
        from celery.utils.structure_utils import coil_annotation_when_unknown
        s = coil_annotation_when_unknown(10)
        assert s == "CCCCCCCCCC"
        assert len(s) == 10


class TestLoggingUtils:
    def test_setup_logging_does_not_crash(self) -> None:
        from celery.utils.logging_utils import setup_logging
        setup_logging("WARNING")

    def test_get_logger_returns_something(self) -> None:
        from celery.utils.logging_utils import get_logger
        log = get_logger("test_module")
        assert log is not None


# ---------------------------------------------------------------------------
# celery.data.augmentation
# ---------------------------------------------------------------------------

class TestAugmentation:
    def test_random_mask_aa_length_preserved(self) -> None:
        from celery.data.augmentation.sequence_augmentation import random_mask_aa
        seq = "MKTAYIAKQRGSEKLPWFHD"
        result = random_mask_aa(seq, p=0.0)
        assert result == seq.upper()
        result_p1 = random_mask_aa(seq, p=1.0)
        assert len(result_p1) == len(seq)

    def test_jitter_expression_shape_and_nonneg(self) -> None:
        from celery.data.augmentation.expression_augmentation import jitter_expression
        x = torch.ones(8, 32)
        out = jitter_expression(x, sigma=0.1)
        assert out.shape == x.shape
        assert (out >= 0).all()

    def test_augmentation_init_exports(self) -> None:
        from celery.data.augmentation import random_mask_aa, jitter_expression
        assert callable(random_mask_aa)
        assert callable(jitter_expression)


# ---------------------------------------------------------------------------
# celery.data.preprocessing helpers
# ---------------------------------------------------------------------------

class TestPreprocessingHelpers:
    def test_markers_to_score_basic(self) -> None:
        from celery.data.preprocessing.oncogenic_feature_extractor import markers_to_score
        x = torch.tensor([[0.1, 0.9, 0.5]])
        score = markers_to_score(x)
        assert score.shape == (1,)
        assert abs(score.item() - 0.5) < 0.01

    def test_markers_to_score_invert(self) -> None:
        from celery.data.preprocessing.oncogenic_feature_extractor import markers_to_score
        x = torch.tensor([[0.0, 1.0]])
        score_no_inv = markers_to_score(x)
        score_inv = markers_to_score(x, invert_indices=[1])
        assert score_no_inv.item() > score_inv.item()

    def test_log2_normalize(self) -> None:
        from celery.data.preprocessing.proteomics_preprocess import log2_normalize
        x = torch.tensor([0.0, 1.0, 3.0])
        out = log2_normalize(x, pseudocount=1.0)
        assert out.shape == x.shape
        assert out[0].item() == pytest.approx(0.0)

    def test_zscore(self) -> None:
        from celery.data.preprocessing.proteomics_preprocess import zscore
        x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        z = zscore(x, dim=0)
        assert z.shape == x.shape

    def test_scrna_preprocess_exports_loader(self) -> None:
        from celery.data.preprocessing.scrna_preprocess import ScRNALoader
        assert ScRNALoader is not None


# ---------------------------------------------------------------------------
# celery.data.datasets
# ---------------------------------------------------------------------------

class TestDatasetsInit:
    def test_datasets_exports_build_batches(self) -> None:
        from celery.data.datasets import build_batches_from_files, save_batches, load_batches
        assert callable(build_batches_from_files)
        assert callable(save_batches)
        assert callable(load_batches)


# ---------------------------------------------------------------------------
# celery.training.callbacks
# ---------------------------------------------------------------------------

class TestCallbacks:
    def test_save_checkpoint(self, tmp_path: Path) -> None:
        from celery.training.callbacks.checkpoint_callback import save_checkpoint
        payload = {"step": 1, "loss": 0.42}
        p = tmp_path / "ckpt" / "model.pt"
        save_checkpoint(p, payload)
        loaded = torch.load(p, weights_only=False)
        assert loaded["step"] == 1

    def test_log_safety_gate_does_not_crash(self) -> None:
        from celery.training.callbacks.safety_gate_callback import log_safety_gate
        log_safety_gate(step=10, passes=True, score=0.92)

    def test_log_metrics_no_wandb(self) -> None:
        from celery.training.callbacks.wandb_callback import log_metrics
        log_metrics({"loss": 0.5}, step=1)

    def test_callbacks_init_exports(self) -> None:
        from celery.training.callbacks import save_checkpoint, log_safety_gate, log_metrics
        assert callable(save_checkpoint)
        assert callable(log_safety_gate)
        assert callable(log_metrics)


# ---------------------------------------------------------------------------
# celery.training.losses
# ---------------------------------------------------------------------------

class TestGANLosses:
    def test_hinge_discriminator_loss(self) -> None:
        from celery.training.losses.gan_losses import hinge_discriminator_loss
        real_logit = torch.tensor([0.8, 1.2, 0.9])
        fake_logit = torch.tensor([-0.5, -1.0, -0.3])
        loss = hinge_discriminator_loss(real_logit, fake_logit)
        assert loss.item() >= 0.0

    def test_hinge_generator_loss(self) -> None:
        from celery.training.losses.gan_losses import hinge_generator_loss
        gen_logit = torch.tensor([0.5, -0.2, 0.8])
        loss = hinge_generator_loss(gen_logit)
        assert loss.item() < 0.0  # -mean of positive logits < 0

    def test_hinge_generator_loss_negative_input(self) -> None:
        from celery.training.losses.gan_losses import hinge_generator_loss
        gen_logit = torch.tensor([-1.0, -2.0, -3.0])
        loss = hinge_generator_loss(gen_logit)
        assert loss.item() > 0.0  # -mean of negative logits > 0


class TestStructuralLosses:
    def test_mse_plddt_with_target(self) -> None:
        from celery.training.losses.structural_losses import mse_plddt
        pred = torch.full((4, 30), 80.0)
        target = torch.full((4, 30), 85.0)
        loss = mse_plddt(pred, target)
        assert loss.item() > 0.0

    def test_mse_plddt_none_target(self) -> None:
        from celery.training.losses.structural_losses import mse_plddt
        pred = torch.full((4, 30), 80.0)
        loss = mse_plddt(pred, None)
        assert loss.item() == pytest.approx(0.0)


class TestSafetyLosses:
    def test_safety_losses_exports_class(self) -> None:
        from celery.training.losses.safety_losses import SafetyRegularizationLoss
        assert SafetyRegularizationLoss is not None


# ---------------------------------------------------------------------------
# celery.delivery helpers
# ---------------------------------------------------------------------------

class TestMRNAOptimizer:
    def test_codon_optimize_cdna_length(self) -> None:
        from celery.delivery.mrna_optimizer import codon_optimize_cdna
        protein = "MKTAYIAKQR"
        cdna = codon_optimize_cdna(protein)
        # 3 nt per residue + 3 nt stop
        assert len(cdna) == (len(protein) + 1) * 3

    def test_codon_optimize_starts_with_atg(self) -> None:
        from celery.delivery.mrna_optimizer import codon_optimize_cdna
        cdna = codon_optimize_cdna("MKTAY")
        assert cdna.startswith("ATG")

    def test_codon_optimize_ends_with_stop(self) -> None:
        from celery.delivery.mrna_optimizer import codon_optimize_cdna
        cdna = codon_optimize_cdna("MKTAY", stop="TGA")
        assert cdna.endswith("TGA")


class TestPayloadPackager:
    def test_package_dual_payload(self) -> None:
        from celery.delivery.payload_packager import package_dual_payload, PayloadBundle
        bundle = package_dual_payload("MKTAY", "AUGCAUGC")
        assert isinstance(bundle, PayloadBundle)
        assert bundle.protein_sequence == "MKTAY"
        assert bundle.xtr_sequence == "AUGCAUGC"


# ---------------------------------------------------------------------------
# celery.inference helpers
# ---------------------------------------------------------------------------

class TestInferenceHelpers:
    def test_context_resolver_known_type(self) -> None:
        from celery.inference.context_resolver import cell_type_id
        assert cell_type_id("keratinocyte") == 0

    def test_context_resolver_unknown_type(self) -> None:
        from celery.inference.context_resolver import cell_type_id
        assert cell_type_id("xyzzy") == 99

    def test_package_assembler(self) -> None:
        from celery.inference.package_assembler import package_to_dict
        from dataclasses import dataclass

        @dataclass
        class FakePkg:
            design_id: str = "XENO-001"
            score: float = 0.9

        d = package_to_dict(FakePkg())
        assert d["design_id"] == "XENO-001"
        assert d["score"] == pytest.approx(0.9)

    def test_output_formatter_json(self, tmp_path: Path) -> None:
        from celery.inference.output_formatter import write_json, write_fasta
        p = tmp_path / "out.json"
        write_json(p, {"key": "val"})
        data = json.loads(p.read_text())
        assert data["key"] == "val"

    def test_output_formatter_fasta(self, tmp_path: Path) -> None:
        from celery.inference.output_formatter import write_fasta
        p = tmp_path / "out.fasta"
        write_fasta(p, "XENO-001", "MKTAYIAKQRMKTAY")
        content = p.read_text()
        assert content.startswith(">XENO-001")
        assert "MKTAY" in content


# ---------------------------------------------------------------------------
# celery.evaluation helpers
# ---------------------------------------------------------------------------

class TestEvaluationHelpers:
    def test_oncogenic_risk_scorer(self) -> None:
        from celery.evaluation.oncogenic_risk_scorer import mean_oncogenic_probability
        from celery.models.discriminators.discriminator_bank import DiscriminatorBank
        disc = DiscriminatorBank()
        disc.eval()
        B, L = 2, 30
        cycle = torch.arange(5, 25)
        tok = torch.stack([cycle[(torch.arange(L) + b) % 20] for b in range(B)])
        mask = torch.ones(B, L, dtype=torch.bool)
        score = mean_oncogenic_probability(disc, tok, mask)
        assert 0.0 <= score <= 1.0

    def test_benchmark_suite_model_scale(self) -> None:
        from celery.evaluation.benchmark_suite import report_model_scale
        result = report_model_scale(device="cpu")
        assert "total_parameters" in result
        assert result["total_parameters"] > 0

    def test_benchmark_suite_timed_forward(self) -> None:
        from celery.evaluation.benchmark_suite import timed_forward_on_batch
        from celery.models.xeno_architect import XenoArchitect

        model = XenoArchitect(
            n_genes=64, latent_dim=64, condition_dim=64,
            n_generator_heads=2, n_generator_layers=2,
        ).eval()
        B, G, L = 2, 64, 20
        cycle = torch.arange(5, 25)
        batch = {
            "scrna_gene_ids": torch.arange(G).unsqueeze(0).expand(B, -1),
            "scrna_expression": torch.rand(B, G),
            "scrna_mask": torch.ones(B, G, dtype=torch.bool),
            "proteomics": {},
            "telomere_features": torch.rand(B, 10),
            "cell_type_ids": torch.zeros(B, dtype=torch.long),
            "oncogenic_score": torch.full((B,), 0.05),
            "real_token_ids": torch.stack([cycle[(torch.arange(L) + b) % 20] for b in range(B)]),
        }
        result = timed_forward_on_batch(model, batch, device="cpu")
        assert "forward_seconds" in result
        assert result["forward_seconds"] >= 0.0

    def test_inline_reporter_flatten_number(self) -> None:
        from celery.evaluation.inline_reporter import _flatten_numeric
        pairs = _flatten_numeric("loss", 0.42)
        assert len(pairs) == 1
        assert pairs[0][0] == "loss"

    def test_inline_reporter_flatten_tensor(self) -> None:
        from celery.evaluation.inline_reporter import _flatten_numeric
        t = torch.tensor([1.0, 2.0, 3.0])
        pairs = _flatten_numeric("scores", t)
        keys = {p[0] for p in pairs}
        assert "scores.min" in keys
        assert "scores.mean" in keys
        assert "scores.max" in keys

    def test_inline_reporter_flatten_dict(self) -> None:
        from celery.evaluation.inline_reporter import _flatten_numeric
        pairs = _flatten_numeric("d", {"a": 1.0, "b": 2.0})
        keys = {p[0] for p in pairs}
        assert "d.a" in keys
        assert "d.b" in keys

    def test_inline_reporter_flatten_list_of_numbers(self) -> None:
        from celery.evaluation.inline_reporter import _flatten_numeric
        pairs = _flatten_numeric("vals", [1.0, 2.0, 3.0])
        keys = {p[0] for p in pairs}
        assert "vals.count" in keys
        assert "vals.mean" in keys

    def test_inline_reporter_flatten_bool(self) -> None:
        from celery.evaluation.inline_reporter import _flatten_numeric
        pairs = _flatten_numeric("flag", True)
        assert pairs == [("flag", "1")]
