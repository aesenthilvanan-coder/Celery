"""Context helpers — list supported cell types."""

from __future__ import annotations

from fastapi import APIRouter

from celery.models.encoders.cell_state_fusion import CELL_TYPE_REGISTRY

router = APIRouter(prefix="/context", tags=["context"])


@router.get("/cell_types")
def list_cell_types() -> dict:
    return {"cell_types": sorted(CELL_TYPE_REGISTRY.keys())}
