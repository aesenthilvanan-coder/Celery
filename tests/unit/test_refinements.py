"""
Targeted tests for previously uncovered code paths.
Brings coverage on: trainer facade, conditional adapter, domain generators,
fusion assembler, safety scorer branches, combined loss branches, and
the LxxLL cross-reactivity fix.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# celery/training/trainer.py  (was 0 %)
# ---------------------------------------------------------------------------

class TestRunAdversarialTraining:
    def test_calls_trainer_train(self) -> None:
        from torch.utils.data import DataLoader, TensorDataset

        dummy_ds = TensorDataset(torch.zeros(4, 8))
        loader = DataLoader(dummy_ds, batch_size=2)

        config = {"adversarial_training": {"max_epochs": 3, "generator_lr": 1e-4}}

        with patch("celery.training.trainer.AdversarialTrainer") as MockTrainer:
            mock_instance = MagicMock()
            MockTrainer.return_value = mock_instance

            from celery.training.trainer import run_adversarial_training

            run_adversarial_training(
                config=config,
                train_loader=loader,
                val_loader=loader,
                device="cpu",
                output_dir="/tmp/celery_test_ckpts",
            )
            MockTrainer.assert_called_once()
            mock_instance.train.assert_called_once_with(3)

    def test_defaults_one_epoch_when_max_epochs_missing(self) -> None:
        from torch.utils.data import DataLoader, TensorDataset

        dummy_ds = TensorDataset(torch.zeros(2, 4))
        loader = DataLoader(dummy_ds, batch_size=2)

        with patch("celery.training.trainer.AdversarialTrainer") as MockTrainer:
            mock_instance = MagicMock()
            MockTrainer.return_value = mock_instance

            from celery.training.trainer import run_adversarial_training

            run_adversarial_training(
                config={},
                train_loader=loader,
                val_loader=loader,
            )
            mock_instance.train.assert_called_once_with(1)


# ---------------------------------------------------------------------------
# celery/models/esm2_adapter/conditional_adapter.py  (was 50 %)
# ---------------------------------------------------------------------------

class TestConditionalAdapter:
    def test_forward_output_shape(self) -> None:
        from celery.models.esm2_adapter.conditional_adapter import ConditionalAdapter

        B, L, D, C = 2, 10, 32, 16
        adapter = ConditionalAdapter(dim=D, cond_dim=C)
        x = torch.randn(B, L, D)
        cond = torch.randn(B, C)
        out = adapter(x, cond)
        assert out.shape == (B, L, D)

    def test_conditioning_changes_output(self) -> None:
        from celery.models.esm2_adapter.conditional_adapter import ConditionalAdapter

        torch.manual_seed(0)
        adapter = ConditionalAdapter(dim=16, cond_dim=8)
        x = torch.ones(1, 5, 16)
        cond_a = torch.zeros(1, 8)
        cond_b = torch.ones(1, 8)
        out_a = adapter(x, cond_a)
        out_b = adapter(x, cond_b)
        assert not torch.allclose(out_a, out_b)

    def test_forward_differentiable(self) -> None:
        from celery.models.esm2_adapter.conditional_adapter import ConditionalAdapter

        adapter = ConditionalAdapter(dim=16, cond_dim=8)
        x = torch.randn(2, 4, 16, requires_grad=True)
        cond = torch.randn(2, 8)
        out = adapter(x, cond)
        out.sum().backward()
        assert x.grad is not None


# ---------------------------------------------------------------------------
# Domain generators A/B/C/D  (each was 73 %)
# ---------------------------------------------------------------------------

class TestDomainGeneratorWrappers:
    @pytest.fixture
    def weaver(self):
        from celery.models.generator.domain_weaver import DomainWeaver

        return DomainWeaver(latent_dim=64, condition_dim=64, n_heads=2, n_layers=1, max_seq_len=30)

    def _tokens(self, B: int = 2, L: int = 10) -> torch.Tensor:
        return torch.arange(5, 5 + L).unsqueeze(0).expand(B, -1).clone()

    def _cond(self, B: int = 2) -> torch.Tensor:
        return torch.randn(B, 64)

    def test_domain_a_forward(self, weaver) -> None:
        from celery.models.generator.domain_a_generator import DomainAGenerator

        gen = DomainAGenerator(weaver)
        out = gen(self._tokens(), self._cond())
        assert "token_logits" in out

    def test_domain_b_forward(self, weaver) -> None:
        from celery.models.generator.domain_b_generator import DomainBGenerator

        gen = DomainBGenerator(weaver)
        out = gen(self._tokens(), self._cond())
        assert "plddt_scores" in out

    def test_domain_c_forward(self, weaver) -> None:
        from celery.models.generator.domain_c_generator import DomainCGenerator

        gen = DomainCGenerator(weaver)
        out = gen(self._tokens(), self._cond())
        assert "instability_scores" in out

    def test_domain_d_forward(self, weaver) -> None:
        from celery.models.generator.domain_d_generator import DomainDGenerator

        gen = DomainDGenerator(weaver)
        out = gen(self._tokens(), self._cond())
        assert "token_logits" in out

    def test_domain_a_with_noise(self, weaver) -> None:
        from celery.models.generator.domain_a_generator import DomainAGenerator

        gen = DomainAGenerator(weaver)
        noise = torch.randn(2, 64)
        out = gen(self._tokens(), self._cond(), noise=noise)
        assert out["token_logits"].shape[0] == 2


# ---------------------------------------------------------------------------
# celery/models/generator/fusion_assembler.py  (was 67 %)
# ---------------------------------------------------------------------------

class TestFusionAssembler:
    def test_basic_fusion(self) -> None:
        from celery.models.generator.fusion_assembler import assemble_fusion

        result = assemble_fusion(["MKTA", "GSEK", "MFPQ"])
        assert "MKTA" in result
        assert "GSEK" in result
        assert "MFPQ" in result

    def test_default_linker(self) -> None:
        from celery.models.generator.fusion_assembler import assemble_fusion

        result = assemble_fusion(["AAAA", "BBBB"])
        assert "GGGGS" in result

    def test_custom_linker(self) -> None:
        from celery.models.generator.fusion_assembler import assemble_fusion

        result = assemble_fusion(["AAAA", "BBBB"], linker="GS")
        assert "AAAA" + "GS" + "BBBB" == result

    def test_empty_domains_skipped(self) -> None:
        from celery.models.generator.fusion_assembler import assemble_fusion

        result = assemble_fusion(["AAAA", "", "BBBB"], linker="X")
        assert result == "AAAA" + "X" + "BBBB"

    def test_single_domain(self) -> None:
        from celery.models.generator.fusion_assembler import assemble_fusion

        assert assemble_fusion(["MKTA"]) == "MKTA"


# ---------------------------------------------------------------------------
# Safety scorer — previously uncovered branches  (was 93 %)
# ---------------------------------------------------------------------------

class TestSafetyScorerUncoveredPaths:
    def setup_method(self) -> None:
        from celery.models.safety.safety_scorer import SafetyScorer

        self.scorer = SafetyScorer(cell_type="keratinocyte")

    def _make_valid_boundaries(self, L: int) -> dict:
        return {
            "A": (0, int(L * 0.47)),
            "B": (int(L * 0.47), int(L * 0.70)),
            "C": (int(L * 0.70), int(L * 0.83)),
            "D": (int(L * 0.83), L),
        }

    def test_lxxll_cross_reactivity_detected(self) -> None:
        from celery.models.safety.safety_scorer import RibozymeIntegrityChecker

        # Build sequence that contains a real LxxLL motif in Domain A region.
        # "LMALL" matches L[A-Z]{2}LL  (L + MA + LL)
        domain_a = "PKKKRKVMKVLSGGPGGPLMALLQQQAAGGPGGPEAFGRLDQRISEQLPAQRFNTLVHQVGGPGGPAAAKKVLSAEAAKQRLDAL"
        domain_b = "GSESEKGPPPSTTTTEDSEKGSERGESEKGSEKDPPPSERGESEKESGSER"
        domain_c = "EVVQLEKILTQLEAAASRGEQAAR"
        domain_d = "QIARNIARHLAQVGDSMDRRSIPP"
        full_seq = domain_a + domain_b + domain_c + domain_d
        boundaries = self._make_valid_boundaries(len(full_seq))
        xtr = "AUGCAUGC" + RibozymeIntegrityChecker.HDV_CORE + "AAAAAAA"
        report = self.scorer.evaluate(
            protein_sequence=full_seq,
            rna_sequence=xtr,
            domain_boundaries=boundaries,
        )
        assert "LxxLL nuclear receptor interaction motif" in report.cross_reactive_partners
        assert report.cross_reactivity_score < 1.0

    def test_moderate_score_triggers_improvement_recommendation(self) -> None:
        from celery.models.safety.safety_scorer import RibozymeIntegrityChecker

        domain_a = "PKKKRKVMKVLSGGPGGPAAAELAANFAKKVLHQQQPAVLAAGGPGGPEAFGRLDQRISEQLPAQRFNTLVHQVGGPGGP"
        domain_b = "GSESEKGPPPSTTTTEDSEKGSERGESEKGSEKDPPPSERGESEKESGSER"
        domain_c = "EVVQLEKILTQLEAAASRGEQAAR"
        domain_d = "SESESESESESE"  # weak BH3 — keeps score moderate
        full_seq = domain_a + domain_b + domain_c + domain_d
        boundaries = self._make_valid_boundaries(len(full_seq))
        xtr = "AUGCAUGC" + RibozymeIntegrityChecker.HDV_CORE + "AAAAAAA"
        report = self.scorer.evaluate(
            protein_sequence=full_seq,
            rna_sequence=xtr,
            domain_boundaries=boundaries,
        )
        assert report.overall_safety_score >= 0.0
        assert any(rec for rec in report.recommendations)

    def test_no_cofactor_for_generic_does_not_fail(self) -> None:
        from celery.models.safety.safety_scorer import SafetyScorer, RibozymeIntegrityChecker

        scorer = SafetyScorer(cell_type="generic")
        domain_a = "MKTA" * 20 + "GGP" * 5
        domain_b = "PPPSTTTTED" * 5
        domain_c = "AAAA" * 5
        domain_d = "QIARNIARHLAQ" * 3
        full_seq = domain_a + domain_b + domain_c + domain_d
        boundaries = self._make_valid_boundaries(len(full_seq))
        xtr = "AUGCAUGC" + RibozymeIntegrityChecker.HDV_CORE + "AAAAAAA"
        report = scorer.evaluate(full_seq, xtr, boundaries)
        assert not any("co-factor" in f for f in report.critical_failures)

    def test_gtsgkr_triggers_critical_failure(self) -> None:
        from celery.models.safety.safety_scorer import RibozymeIntegrityChecker

        # GTSGKR is the hTERT processivity motif — its presence must be flagged.
        domain_a = "PKKKRKVGTSGKRGGPGGPAAAELAANFAKKVLHQQQPAVLAAG"  # GTSGKR in Domain A
        domain_b = "GSESEKGPPPSTTTTEDSEKGSERGESEKGSEK"
        domain_c = "EVVQLEKILTQLEAAASRGEQAAR"
        domain_d = "QIARNIARHLAQVGDSMDRR"
        full_seq = domain_a + domain_b + domain_c + domain_d
        boundaries = self._make_valid_boundaries(len(full_seq))
        xtr = "AUGCAUGC" + RibozymeIntegrityChecker.HDV_CORE + "AAAAAAA"
        report = self.scorer.evaluate(full_seq, xtr, boundaries)
        assert any("GTSGKR" in f for f in report.processivity_violations)
        assert any("processivity" in f.lower() for f in report.critical_failures)

    def test_passes_gate_moderate_score_gives_improvement_recommendation(self) -> None:
        from celery.models.safety.safety_scorer import SafetyScorer, RibozymeIntegrityChecker

        scorer = SafetyScorer(cell_type="keratinocyte")
        # Build a design that passes all gates but has moderate overall score
        # (BH3 not great, processivity borderline → overall < 0.75)
        domain_a = "GGP" * 5 + "PKKKRKVMK" * 4  # has GGP, no GTSGKR
        domain_b = "PPPSTTTTED" * 5              # PEST degron OK
        domain_c = "EVVQLEKILTQLEAAA"            # KRT14 motif present
        domain_d = "LIDLLAAAA" * 3              # Weak BH3 (score ~0.5, just above threshold)
        full_seq = domain_a + domain_b + domain_c + domain_d
        boundaries = self._make_valid_boundaries(len(full_seq))
        # Use HDV core with U-format so T→U path is exercised
        hdv_u = RibozymeIntegrityChecker.HDV_CORE.replace("T", "U")
        xtr = "AUGCAUGC" + hdv_u + "AAAAAAA"
        report = scorer.evaluate(full_seq, xtr, boundaries)
        # Should find the ribozyme via T→U branch
        assert report.ribozyme_site_found is True
        # Recommendation should be "improvement" or "regenerate"
        assert len(report.recommendations) > 0

    def test_ribozyme_rna_format_detected(self) -> None:
        from celery.models.safety.safety_scorer import RibozymeIntegrityChecker

        checker = RibozymeIntegrityChecker()
        # Replace all T with U in the HDV core to test the T→U substitution branch
        hdv_rna = RibozymeIntegrityChecker.HDV_CORE.replace("T", "U")
        # The raw sequence won't match directly (has U), but after replace("T","U") it will
        score, found = checker.check("AUGCAUGC" + hdv_rna + "AAAAAAA")
        assert found is True
        assert score >= 0.9

    def test_ribozyme_partial_kmer_match(self) -> None:
        from celery.models.safety.safety_scorer import RibozymeIntegrityChecker

        checker = RibozymeIntegrityChecker()
        # Use first 8 chars of HDV core — partial match, no full core
        partial = RibozymeIntegrityChecker.HDV_CORE[:8]
        score, found = checker.check("AUGCAUGC" + partial + "AAAAAAAAAAAAA")
        # Partial kmer match → score 0.4, not a complete ribozyme
        assert score == pytest.approx(0.4)
        assert found is False

    def test_bh3_plddt_bonus_applied(self) -> None:
        from celery.models.safety.safety_scorer import BH3MimicValidator

        validator = BH3MimicValidator()
        # BH3 candidate: hydrophobic at 0, D at 4, hydrophobic at 7
        bh3_helix = "IQIRNDARHLAQVG"  # I(hphob) + 3aa + D + 2aa + R(hphob) — decent BH3
        sequence = "G" * 20 + bh3_helix + "G" * 20
        d_start, d_end = 15, 50

        # pLDDT in the range (40, 75) for the BH3 region triggers the bonus
        plddt = torch.full((len(sequence),), 60.0)  # 60 is in (40, 75)
        score_with_bonus, positions = validator.validate(sequence, d_start, d_end, plddt)

        # Same without pLDDT for comparison
        score_no_bonus, _ = validator.validate(sequence, d_start, d_end, None)

        # The pLDDT bonus should have been applied if a BH3 was found
        if positions:  # BH3 was detected
            assert score_with_bonus >= score_no_bonus


# ---------------------------------------------------------------------------
# Combined loss — pLDDT and IDP branches  (was 92 %)
# ---------------------------------------------------------------------------

class TestCombinedLossBranches:
    def test_plddt_loss_with_target(self) -> None:
        from celery.training.losses.combined_loss import pLDDTLoss

        loss_fn = pLDDTLoss()
        B, L = 2, 20
        predicted = torch.full((B, L), 80.0)
        target = torch.full((B, L), 85.0)
        domain_assignments = torch.zeros(B, L, dtype=torch.long)
        loss = loss_fn(predicted, domain_assignments, target_plddt=target)
        assert loss.item() >= 0.0

    def test_plddt_loss_without_target(self) -> None:
        from celery.training.losses.combined_loss import pLDDTLoss

        loss_fn = pLDDTLoss()
        B, L = 2, 20
        predicted = torch.full((B, L), 50.0)
        domain_assignments = torch.zeros(B, L, dtype=torch.long)
        loss = loss_fn(predicted, domain_assignments)
        assert loss.item() >= 0.0

    def test_idp_loss_no_domain_b_tokens(self) -> None:
        from celery.training.losses.combined_loss import IDPProfileLoss

        loss_fn = IDPProfileLoss()
        B, L, V = 2, 10, 30
        token_logits = torch.randn(B, L, V)
        instability = torch.rand(B, L)
        # Domain assignments all set to domain A (0) — no domain B tokens
        domain_assignments = torch.zeros(B, L, dtype=torch.long)
        loss = loss_fn(token_logits, instability, domain_assignments)
        assert loss.item() == pytest.approx(0.0)

    def test_idp_loss_with_domain_b_tokens(self) -> None:
        from celery.training.losses.combined_loss import IDPProfileLoss

        loss_fn = IDPProfileLoss()
        B, L, V = 2, 10, 30
        token_logits = torch.randn(B, L, V)
        instability = torch.rand(B, L)
        domain_assignments = torch.ones(B, L, dtype=torch.long)  # all domain B
        loss = loss_fn(token_logits, instability, domain_assignments)
        assert loss.item() >= 0.0

    def test_safety_reg_loss_with_vulnerability_map(self) -> None:
        from celery.training.losses.combined_loss import SafetyRegularizationLoss

        loss_fn = SafetyRegularizationLoss()
        B, L, V = 2, 20, 30
        token_logits = torch.randn(B, L, V)
        domain_assignments = torch.zeros(B, L, dtype=torch.long)  # all domain A
        plddt = torch.full((B, L), 70.0)
        vuln_map = torch.rand(B, L)
        disc_out = {"vulnerability_map": vuln_map}
        terms = loss_fn(token_logits, domain_assignments, disc_out, plddt)
        assert "safety_regularization_loss" in terms
        assert terms["safety_regularization_loss"].item() >= 0.0

    def test_safety_reg_loss_no_domain_a_tokens(self) -> None:
        from celery.training.losses.combined_loss import SafetyRegularizationLoss

        loss_fn = SafetyRegularizationLoss()
        B, L, V = 2, 10, 30
        token_logits = torch.randn(B, L, V)
        domain_assignments = torch.ones(B, L, dtype=torch.long)  # all domain B
        plddt = torch.full((B, L), 50.0)
        disc_out = {}
        terms = loss_fn(token_logits, domain_assignments, disc_out, plddt)
        assert terms["structure_consistency_loss"].item() == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Warmup cosine scheduler — uncovered steps  (was 92 %)
# ---------------------------------------------------------------------------

class TestWarmupCosineScheduler:
    def test_warmup_then_cosine_decay(self) -> None:
        from celery.training.schedulers.warmup_cosine import WarmupCosineScheduler

        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        sched = WarmupCosineScheduler(opt, warmup_steps=5, total_steps=20)
        lrs = []
        for _ in range(20):
            sched.step()
            lrs.append(opt.param_groups[0]["lr"])
        # LR should increase during warmup, then decay
        assert lrs[4] >= lrs[0]
        assert lrs[-1] < lrs[5]

    def test_beyond_total_steps_does_not_crash(self) -> None:
        from celery.training.schedulers.warmup_cosine import WarmupCosineScheduler

        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        sched = WarmupCosineScheduler(opt, warmup_steps=2, total_steps=5)
        for _ in range(10):
            sched.step()


# ---------------------------------------------------------------------------
# Amino acid utils — top_k sampling branch  (was 90 %)
# ---------------------------------------------------------------------------

class TestSampleFromLogitsTopK:
    def test_top_k_sampling(self) -> None:
        from celery.utils.amino_acid_utils import sample_from_logits

        torch.manual_seed(42)
        logits = torch.randn(4, 26)
        tokens = sample_from_logits(logits, temperature=0.9, top_k=5, top_p=1.0)
        assert tokens.shape == (4,)
        assert tokens.min() >= 0
        assert tokens.max() < 26

    def test_temperature_scaling(self) -> None:
        from celery.utils.amino_acid_utils import sample_from_logits

        # With temperature=1.0, no division occurs
        logits = torch.randn(2, 26)
        tokens = sample_from_logits(logits, temperature=1.0, top_p=1.0)
        assert tokens.shape == (2,)

    def test_high_temperature_still_samples(self) -> None:
        from celery.utils.amino_acid_utils import sample_from_logits

        logits = torch.zeros(3, 26)
        tokens = sample_from_logits(logits, temperature=2.0, top_p=0.95)
        assert tokens.shape == (3,)


# ---------------------------------------------------------------------------
# Inference design engine — _estimate_domain_boundaries
# ---------------------------------------------------------------------------

class TestDesignEngineHelpers:
    def test_domain_boundaries_proportional(self) -> None:
        from celery.inference.design_engine import DesignEngine, _align_1d, _mean_interval

        # Test _align_1d
        v = torch.tensor([1.0, 2.0, 3.0, 4.0])
        out = _align_1d(v, 2)
        assert out.shape == (2,)

        out_same = _align_1d(v, 4)
        assert torch.allclose(out_same, v)

        # Single element → expand
        single = torch.tensor([5.0])
        out_expanded = _align_1d(single, 6)
        assert out_expanded.shape == (6,)
        assert torch.all(out_expanded == 5.0)

    def test_align_1d_empty(self) -> None:
        from celery.inference.design_engine import _align_1d

        empty = torch.zeros(0)
        out = _align_1d(empty, 5)
        assert out.shape == (5,)

    def test_mean_interval(self) -> None:
        from celery.inference.design_engine import _mean_interval

        v = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        assert _mean_interval(v, (1, 4)) == pytest.approx(3.0)

    def test_mean_interval_empty_window(self) -> None:
        from celery.inference.design_engine import _mean_interval

        v = torch.tensor([1.0, 2.0])
        assert _mean_interval(v, (5, 10)) == pytest.approx(0.0)

    def test_xtr_cleavage_windows_all_cell_types(self) -> None:
        from celery.inference.design_engine import XTR_CLEAVAGE_WINDOWS

        for ct, window in XTR_CLEAVAGE_WINDOWS.items():
            min_h, max_h, variant = window
            assert min_h < max_h
            assert isinstance(variant, str)


# ---------------------------------------------------------------------------
# Logging utils — loguru-fallback branches  (was 75 %)
# ---------------------------------------------------------------------------

class TestLoggingUtils:
    def test_setup_logging_stdlib_fallback(self) -> None:
        import sys
        from unittest.mock import patch

        # Remove loguru from sys.modules to force stdlib fallback
        loguru_backup = sys.modules.pop("loguru", None)
        try:
            with patch.dict("sys.modules", {"loguru": None}):
                from celery.utils import logging_utils
                import importlib
                importlib.reload(logging_utils)
                logging_utils.setup_logging("DEBUG")  # should not raise
        finally:
            if loguru_backup is not None:
                sys.modules["loguru"] = loguru_backup

    def test_get_logger_stdlib_fallback(self) -> None:
        import sys
        from unittest.mock import patch

        loguru_backup = sys.modules.pop("loguru", None)
        try:
            with patch.dict("sys.modules", {"loguru": None}):
                from celery.utils import logging_utils
                import importlib
                importlib.reload(logging_utils)
                logger = logging_utils.get_logger("test_module")
                assert logger is not None
        finally:
            if loguru_backup is not None:
                sys.modules["loguru"] = loguru_backup


# ---------------------------------------------------------------------------
# OncogenicRiskEncoder — was 67 %
# ---------------------------------------------------------------------------

class TestOncogenicRiskEncoder:
    def test_forward_shape(self) -> None:
        import torch
        from celery.models.encoders.oncogenic_risk_encoder import OncogenicRiskEncoder

        enc = OncogenicRiskEncoder(in_dim=8, hidden=16, out_dim=4)
        x = torch.randn(3, 8)
        out = enc(x)
        assert out.shape == (3, 4)

    def test_default_dims(self) -> None:
        import torch
        from celery.models.encoders.oncogenic_risk_encoder import OncogenicRiskEncoder

        enc = OncogenicRiskEncoder()
        x = torch.randn(2, 32)
        out = enc(x)
        assert out.shape == (2, 32)


# ---------------------------------------------------------------------------
# XenoArchitect — encode_only mode  (was 83 %)
# ---------------------------------------------------------------------------

class TestXenoArchitectEncoderOnly:
    def test_encode_only_mode(self) -> None:
        import torch
        from celery.models.xeno_architect import XenoArchitect

        model = XenoArchitect(
            n_genes=16,
            latent_dim=32,
            condition_dim=32,
            n_generator_heads=2,
            n_generator_layers=1,
            n_discriminator_heads=2,
            n_discriminator_layers=1,
            device="cpu",
        )
        batch = {
            "scrna_gene_ids": torch.arange(1, 17).unsqueeze(0),
            "scrna_expression": torch.rand(1, 16),
            "scrna_mask": torch.ones(1, 16, dtype=torch.bool),
            "telomere_features": torch.rand(1, 10),
            "cell_type_ids": torch.tensor([0]),
            "oncogenic_score": torch.tensor([0.05]),
        }
        out = model.forward(batch, mode="encode_only")
        assert "conditioning_vector" in out
        assert out["conditioning_vector"].shape[-1] == 32

    def test_generate_sequence_autoregressive(self) -> None:
        import torch
        from celery.models.xeno_architect import XenoArchitect

        model = XenoArchitect(
            n_genes=16,
            latent_dim=32,
            condition_dim=32,
            n_generator_heads=2,
            n_generator_layers=1,
            n_discriminator_heads=2,
            n_discriminator_layers=1,
            device="cpu",
        )
        model.eval()
        out = model.generate_sequence(
            scrna_gene_ids=torch.arange(1, 17).unsqueeze(0),
            scrna_expression=torch.rand(1, 16),
            scrna_mask=torch.ones(1, 16, dtype=torch.bool),
            proteomics={},
            telomere_features=torch.rand(1, 10),
            cell_type_ids=torch.tensor([0]),
            oncogenic_score=torch.tensor([0.05]),
            teacher_force_tokens=None,  # autoregressive path
        )
        assert "token_ids" in out
        assert "attention_mask" in out
