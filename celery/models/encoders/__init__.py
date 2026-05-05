"""Encoder modules for Celery."""

from celery.models.encoders.cell_state_fusion import (
    CELL_TYPE_REGISTRY,
    CellStateFusionEncoder,
)
from celery.models.encoders.oncogenic_risk_encoder import OncogenicRiskEncoder
from celery.models.encoders.proteomics_encoder import ProteomicsEncoder
from celery.models.encoders.scrna_encoder import ScRNAEncoder

__all__ = [
    "CellStateFusionEncoder",
    "CELL_TYPE_REGISTRY",
    "OncogenicRiskEncoder",
    "ProteomicsEncoder",
    "ScRNAEncoder",
]
