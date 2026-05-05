"""Pydantic schemas for design API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class DesignRequest(BaseModel):
    """Client-supplied conditioning tensors (no server-side random fallbacks)."""

    cell_type: str = Field(..., description="Target cell context key")
    n_genes: int = Field(..., ge=8, description="Must match training / scrna HVG width")
    scrna_embedding: list[float] = Field(..., description="Length-256 cell RNA embedding")
    proteomics_embedding: list[float] = Field(..., description="Length-256 proteomics embedding")
    telomere_features: list[float] = Field(..., description="Length-10 telomere biology vector")
    oncogenic_score: float = Field(0.0, ge=0.0, le=1.0)
    n_candidates: int = Field(8, ge=1, le=256)
    temperature: float = Field(0.8, ge=0.1, le=2.0)
    top_p: float = Field(0.9, ge=0.1, le=1.0)
    min_safety_score: float = Field(0.5, ge=0.0, le=1.0)
    max_oncogenic_probability: float = Field(0.15, ge=0.0, le=1.0)
    checkpoint: Optional[str] = Field(None, description="Path to model checkpoint")

    @field_validator("scrna_embedding")
    @classmethod
    def _v_scrna(cls, v: list[float]) -> list[float]:
        if len(v) != 256:
            raise ValueError("scrna_embedding must have length 256")
        return v

    @field_validator("proteomics_embedding")
    @classmethod
    def _v_prot(cls, v: list[float]) -> list[float]:
        if len(v) != 256:
            raise ValueError("proteomics_embedding must have length 256")
        return v

    @field_validator("telomere_features")
    @classmethod
    def _v_telo(cls, v: list[float]) -> list[float]:
        if len(v) != 10:
            raise ValueError("telomere_features must have length 10")
        return v
