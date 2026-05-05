"""ScRNALoader unit tests."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np


def test_load_minimal_h5ad(tmp_path: Path) -> None:
    from celery.data.loaders.scrna_loader import ScRNALoader

    rng = np.random.default_rng(0)
    X = rng.poisson(2, (80, 600)).astype(np.float32)
    adata = ad.AnnData(X)
    adata.var_names = [f"G{i}" for i in range(adata.n_vars)]
    p = tmp_path / "t.h5ad"
    adata.write_h5ad(p)
    loader = ScRNALoader(p, cell_type="generic")
    loader.load()
    assert loader.adata is not None
    assert loader.adata.n_obs == 80
