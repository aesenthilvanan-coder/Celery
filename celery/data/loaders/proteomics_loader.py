"""Load tabular proteomics / abundance matrices (TMT, DIA, label-free)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import torch

logger = logging.getLogger(__name__)


class ProteomicsLoader:
    """Loads protein intensity tables and returns a tensor suitable for encoders."""

    def __init__(self, path: Union[str, Path], min_valid_fraction: float = 0.5) -> None:
        self.path = Path(path)
        self.min_valid_fraction = min_valid_fraction
        self._df: Optional[pd.DataFrame] = None

    def load(self) -> "ProteomicsLoader":
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        suffix = self.path.suffix.lower()
        if suffix in {".tsv", ".txt"}:
            self._df = pd.read_csv(self.path, sep="\t")
        elif suffix == ".csv":
            self._df = pd.read_csv(self.path)
        elif suffix in {".parquet"}:
            self._df = pd.read_parquet(self.path)
        else:
            raise ValueError(f"Unsupported proteomics format: {suffix}")
        logger.info("Loaded proteomics table: %s rows", len(self._df))
        return self

    def to_expression_vector(self, max_proteins: int = 3000) -> torch.Tensor:
        if self._df is None:
            raise RuntimeError("Call .load() first")
        numeric = self._df.select_dtypes(include=[np.number])
        if numeric.shape[1] == 0:
            vec = torch.zeros(max_proteins)
            return vec
        vals = numeric.iloc[0].values.astype(np.float32)[:max_proteins]
        if len(vals) < max_proteins:
            pad = np.zeros(max_proteins - len(vals), dtype=np.float32)
            vals = np.concatenate([vals, pad])
        return torch.tensor(vals, dtype=torch.float32)
