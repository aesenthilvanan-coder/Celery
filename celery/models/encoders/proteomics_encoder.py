"""Proteomics encoder — same transformer backbone as scRNA for vector inputs."""

from __future__ import annotations

from celery.models.encoders.scrna_encoder import ScRNAEncoder

__all__ = ["ProteomicsEncoder"]


class ProteomicsEncoder(ScRNAEncoder):
    """Encodes protein abundance vectors as pseudo gene tokens."""
