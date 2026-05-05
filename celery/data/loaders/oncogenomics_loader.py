"""Load oncogenomic risk features (COSMIC / mutation burden summaries)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Union

import torch

logger = logging.getLogger(__name__)


class OncogenomicsLoader:
    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)

    def load_vector(self, dim: int = 32) -> torch.Tensor:
        if not self.path.exists():
            raise FileNotFoundError(f"Oncogenomics file not found: {self.path}")
        raw = json.loads(self.path.read_text())
        feats = raw.get("features", raw) if isinstance(raw, dict) else raw
        if not isinstance(feats, list):
            feats = [float(feats)]
        t = torch.tensor(feats, dtype=torch.float32)
        if t.numel() < dim:
            t = torch.cat([t, torch.zeros(dim - t.numel())])
        return t[:dim]
