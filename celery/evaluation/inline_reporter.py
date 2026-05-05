"""Inline validation reporting for generated candidates."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from numbers import Number
from typing import Any

import torch

from celery.models.safety.safety_scorer import SafetyReport


def _format_number(value: float) -> str:
    return f"{value:.6g}"


def _flatten_numeric(prefix: str, value: Any) -> list[tuple[str, str]]:
    if torch.is_tensor(value):
        tensor = value.detach().cpu()
        if tensor.numel() == 0:
            return [(f"{prefix}.numel", "0")]
        numeric = tensor.float()
        if tensor.numel() == 1:
            return [(prefix, _format_number(float(numeric.reshape(-1)[0].item())))]
        return [
            (f"{prefix}.numel", str(int(tensor.numel()))),
            (f"{prefix}.min", _format_number(float(numeric.min().item()))),
            (f"{prefix}.mean", _format_number(float(numeric.mean().item()))),
            (f"{prefix}.max", _format_number(float(numeric.max().item()))),
        ]
    if isinstance(value, dict):
        items: list[tuple[str, str]] = []
        for key in sorted(value):
            items.extend(_flatten_numeric(f"{prefix}.{key}", value[key]))
        return items
    if is_dataclass(value):
        return _flatten_numeric(prefix, asdict(value))
    if isinstance(value, bool):
        return [(prefix, "1" if value else "0")]
    if isinstance(value, Number):
        return [(prefix, _format_number(float(value)))]
    if isinstance(value, (list, tuple)):
        numeric_values = [float(v) for v in value if isinstance(v, Number)]
        if numeric_values:
            values = torch.tensor(numeric_values, dtype=torch.float32)
            return [
                (f"{prefix}.count", str(len(numeric_values))),
                (f"{prefix}.min", _format_number(float(values.min().item()))),
                (f"{prefix}.mean", _format_number(float(values.mean().item()))),
                (f"{prefix}.max", _format_number(float(values.max().item()))),
            ]
        return [(f"{prefix}.count", str(len(value)))]
    return []


def print_candidate_report(
    pkg: Any,
    disc_output: dict,
    safety_report: SafetyReport,
    rank: int,
    cell_type: str,
) -> None:
    fields: list[tuple[str, str]] = [
        ("rank", str(rank)),
        ("cell_type", cell_type),
        ("design_id", getattr(pkg, "design_id", "unknown")),
        ("safety.degron_type_found", safety_report.degron_type_found or "None"),
        ("pkg.xtr_ribozyme_variant", getattr(pkg, "xtr_ribozyme_variant", "unknown")),
    ]
    fields.extend(_flatten_numeric("disc.oncology", disc_output.get("oncology", {})))
    fields.extend(_flatten_numeric("disc.structural", disc_output.get("structural", {})))
    fields.extend(
        _flatten_numeric(
            "disc.constitutive_activity",
            disc_output.get("constitutive_activity", {}),
        )
    )
    fields.extend(_flatten_numeric("disc.safety_score", disc_output.get("safety_score")))
    fields.extend(_flatten_numeric("disc.passes_safety_gate", disc_output.get("passes_safety_gate")))
    fields.extend(_flatten_numeric("safety", safety_report))
    fields.extend(
        [
            (
                "pkg.predicted_cleavage_time_hours",
                _format_number(float(getattr(pkg, "predicted_cleavage_time_hours", 0.0))),
            ),
            (
                "pkg.predicted_activity_window_hours",
                _format_number(float(getattr(pkg, "predicted_activity_window_hours", 0.0))),
            ),
            (
                "pkg.overall_safety_score",
                _format_number(float(getattr(pkg, "overall_safety_score", 0.0))),
            ),
            ("pkg.recommended_delivery_vehicle", getattr(pkg, "recommended_delivery_vehicle", "")),
        ]
    )
    joined = " | ".join(f"{key}={value}" for key, value in fields)
    print(f"CANDIDATE_REPORT | {joined}", flush=True)
