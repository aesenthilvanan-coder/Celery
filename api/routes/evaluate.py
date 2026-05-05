"""Evaluate sequence safety."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from celery.evaluation.safety_evaluator import evaluate_safety

router = APIRouter(prefix="/evaluate", tags=["evaluate"])


class EvaluateBody(BaseModel):
    sequence: str
    cell_type: str = Field(default="generic")
    rna_sequence: str = Field(..., min_length=1)


@router.post("")
def post_evaluate(body: EvaluateBody) -> dict:
    L = len(body.sequence)
    boundaries = {
        "A": (0, int(L * 0.47)),
        "B": (int(L * 0.47), int(L * 0.70)),
        "C": (int(L * 0.70), int(L * 0.83)),
        "D": (int(L * 0.83), L),
    }
    report = evaluate_safety(
        cell_type=body.cell_type,
        protein=body.sequence,
        rna=body.rna_sequence,
        boundaries=boundaries,
    )
    return {
        "passes_safety_gate": report.passes_safety_gate,
        "overall_safety_score": report.overall_safety_score,
        "critical_failures": report.critical_failures,
        "warnings": report.warnings,
    }
