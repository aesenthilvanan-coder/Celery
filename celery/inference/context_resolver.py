"""Resolve cell_type string into registry identifiers."""

from __future__ import annotations

from celery.models.encoders.cell_state_fusion import CELL_TYPE_REGISTRY


def cell_type_id(cell_type: str) -> int:
    return int(CELL_TYPE_REGISTRY.get(cell_type.lower(), CELL_TYPE_REGISTRY["generic"]))
