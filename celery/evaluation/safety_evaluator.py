"""Run SafetyScorer on a design dict."""

from __future__ import annotations

from typing import Any

from celery.models.safety.safety_scorer import SafetyReport, SafetyScorer


def evaluate_safety(
    cell_type: str,
    protein: str,
    rna: str,
    boundaries: dict[str, tuple[int, int]],
    plddt: Any | None = None,
    instability: Any | None = None,
) -> SafetyReport:
    scorer = SafetyScorer(cell_type=cell_type)
    return scorer.evaluate(
        protein_sequence=protein,
        rna_sequence=rna,
        domain_boundaries=boundaries,
        plddt_scores=plddt,
        instability_scores=instability,
    )
