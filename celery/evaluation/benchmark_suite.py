"""Deterministic model statistics (parameter counts, optional timed forward pass)."""

from __future__ import annotations

import time
from typing import Any

import torch

from celery.models.xeno_architect import XenoArchitect


def report_model_scale(device: str = "cpu") -> dict[str, float]:
    m = XenoArchitect(device=device).eval()
    n = sum(p.numel() for p in m.parameters())
    return {"total_parameters": float(n)}


@torch.no_grad()
def timed_forward_on_batch(
    model: XenoArchitect,
    batch: dict[str, torch.Tensor],
    device: str,
) -> dict[str, float]:
    """One teacher-forced forward pass; wall time only (not a quality benchmark)."""
    model.eval()
    b = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    t0 = time.perf_counter()
    _ = model.generate_sequence(
        b["scrna_gene_ids"],
        b["scrna_expression"],
        b["scrna_mask"],
        b.get("proteomics", {}),
        b["telomere_features"],
        b["cell_type_ids"],
        b["oncogenic_score"],
        teacher_force_tokens=b["real_token_ids"],
    )
    dt = time.perf_counter() - t0
    return {"forward_seconds": float(dt)}


def run_benchmark_report(
    device: str = "cpu",
    batch: dict[str, Any] | None = None,
    model: XenoArchitect | None = None,
) -> dict[str, float]:
    out = report_model_scale(device=device)
    if batch is not None and model is not None:
        out.update(timed_forward_on_batch(model, batch, device=device))
    return out
