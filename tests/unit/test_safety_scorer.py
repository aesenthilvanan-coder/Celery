"""Unit tests for the Safety Scorer."""

from __future__ import annotations

import torch

from celery.models.safety.safety_scorer import (
    BH3MimicValidator,
    DegronValidator,
    RibozymeIntegrityChecker,
    SafetyScorer,
)


class TestDegronValidator:
    def setup_method(self) -> None:
        self.validator = DegronValidator()

    def test_pest_sequence_detected(self) -> None:
        sequence = "A" * 50 + "PPPSTTTTED" + "A" * 50
        score, degron_type = self.validator.validate(sequence, domain_b_start=40, domain_b_end=70)
        assert degron_type is not None
        assert score > 0.5

    def test_no_degron_returns_zero(self) -> None:
        sequence = "AAAAAAAAAAAAAAAAAAAAAA"
        score, degron_type = self.validator.validate(sequence, domain_b_start=0, domain_b_end=20)
        assert score == 0.0
        assert degron_type is None

    def test_idp_composition_gets_partial_credit(self) -> None:
        # ESKGDPQ contains a PEST motif, so the validator correctly finds a canonical
        # degron and returns a higher score. Use a sequence that is IDP-like but
        # genuinely lacks any canonical degron pattern.
        sequence = "A" * 40 + ("GSERGSE" * 6) + "A" * 40
        instability = torch.ones(len(sequence)) * 0.8
        score, degron_type = self.validator.validate(
            sequence,
            domain_b_start=40,
            domain_b_end=82,
            instability_scores=instability,
        )
        # GSERGSE has high IDP fraction but no canonical PEST/D-box/KEN motif,
        # so it falls back to IDP_COMPOSITIONAL credit.
        assert score > 0.0  # should get some credit for high IDP composition
        assert degron_type in ("IDP_COMPOSITIONAL", None)  # no canonical degron

    def test_disordered_region_boosts_score(self) -> None:
        sequence = "A" * 50 + "PPPSTTTTED" + "A" * 50
        instability = torch.zeros(110)
        instability[50:60] = 0.9
        score_with_disorder, _ = self.validator.validate(sequence, 40, 70, instability_scores=instability)
        instability[50:60] = 0.1
        score_without_disorder, _ = self.validator.validate(sequence, 40, 70, instability_scores=instability)
        assert score_with_disorder > score_without_disorder


class TestRibozymeIntegrityChecker:
    def setup_method(self) -> None:
        self.checker = RibozymeIntegrityChecker()

    def test_hdv_core_detected(self) -> None:
        sequence = "AUGCAUGC" + RibozymeIntegrityChecker.HDV_CORE + "AAAAAAA"
        score, found = self.checker.check(sequence)
        assert found is True
        assert score > 0.8

    def test_hdv_variants_detected(self) -> None:
        for core in RibozymeIntegrityChecker.HDV_VARIANT_CORES:
            score, found = self.checker.check("AUGCAUGC" + core + "AAAAAAA")
            assert found is True
            assert score > 0.8

    def test_hammerhead_detected(self) -> None:
        sequence = "AUGCAUGC" + RibozymeIntegrityChecker.HH_CORE + "AAAAAAA"
        score, found = self.checker.check(sequence)
        assert found is True
        assert score > 0.7

    def test_empty_sequence_fails(self) -> None:
        score, found = self.checker.check("AAAUUUGGGCCC")
        assert found is False
        assert score < 0.5


class TestBH3MimicValidator:
    def setup_method(self) -> None:
        self.validator = BH3MimicValidator()

    def test_canonical_bh3_detected(self) -> None:
        bid_bh3 = "QIARNIARHLAQVGDSMDRSIPPG"
        score, _positions = self.validator.validate("G" * 20 + bid_bh3 + "G" * 20, 15, 50)
        assert score > 0.4

    def test_no_hydrophobic_residues_fails(self) -> None:
        all_polar = "SESEDESEDESE"
        score, _ = self.validator.validate(all_polar, domain_d_start=0, domain_d_end=12)
        assert score < 0.3


class TestSafetyScorer:
    def setup_method(self) -> None:
        self.scorer = SafetyScorer(cell_type="keratinocyte")

    def test_complete_design_passes(self) -> None:
        domain_a = ("MKVLSGGPGGPAAAELAANFAKKVLHQQQPAVLAAGGGPGGP" * 7)[:300]
        domain_b = ("AAAPPPSTTTTED" * 12)[:150]
        domain_c = ("EVVQLEAAAA" * 9)[:85]
        domain_d = ("QIARNIARHLAQVGDSMDRS" * 4)[:80]
        full_seq = domain_a + domain_b + domain_c + domain_d
        xtr = "AUGCAUGC" + RibozymeIntegrityChecker.HDV_CORE + "AAAAAAA"
        boundaries = {"A": (0, 300), "B": (300, 450), "C": (450, 535), "D": (535, 615)}
        report = self.scorer.evaluate(
            protein_sequence=full_seq,
            rna_sequence=xtr,
            domain_boundaries=boundaries,
        )
        assert report.ribozyme_integrity_score > 0.7
        assert not any("Ribozyme" in f for f in report.critical_failures)

    def test_missing_ribozyme_fails(self) -> None:
        sequence = "MKVLSAAA" * 80
        report = self.scorer.evaluate(
            protein_sequence=sequence,
            rna_sequence="AAAUUUGGGCCC",
            domain_boundaries={
                "A": (0, 300),
                "B": (300, 450),
                "C": (450, 535),
                "D": (535, 615),
            },
        )
        assert any("Ribozyme" in f for f in report.critical_failures)
        assert not report.passes_safety_gate
