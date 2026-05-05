"""Aggregate telomere biology features (shelterin, DDR) from tabular or JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

import torch


def load_telomere_feature_row(path: Union[str, Path], expected_dim: int = 10) -> torch.Tensor:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Telomere features file not found: {p}")
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text())
        vec = data.get("vector", data.get("features", []))
        t = torch.tensor(vec, dtype=torch.float32)
    else:
        import pandas as pd

        df = pd.read_csv(p)
        t = torch.tensor(df.select_dtypes(include=["number"]).iloc[0].values, dtype=torch.float32)
    if t.numel() < expected_dim:
        t = torch.cat([t, torch.zeros(expected_dim - t.numel())])
    return t[:expected_dim]
