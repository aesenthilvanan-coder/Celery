"""API response models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class DesignResponse(BaseModel):
    designs: list[dict[str, Any]]
    n_returned: int
