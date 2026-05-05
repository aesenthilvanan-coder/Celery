"""DesignEngine requires a checkpoint and real scRNA-derived conditioning."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import torch

from celery.data.pipelines.build_training_batches import build_batches_from_files, load_batches, save_batches
from celery.inference.design_engine import DesignEngine
from celery.models.xeno_architect import XenoArchitect


def _h5ad_fasta(tmp: Path) -> tuple[Path, Path]:
    h5 = tmp / "c.h5ad"
    rng = np.random.default_rng(2)
    X = rng.poisson(2, (40, 300)).astype(np.float32)
    adata = ad.AnnData(X)
    adata.var_names = [f"G{i}" for i in range(300)]
    adata.write_h5ad(h5)
    fa = tmp / "p.fasta"
    fa.write_text(">1\nMKVLWAIVLFGDWGCVGCAPHEGGGGPGGPAAAELAANFAKKVLHQQQPAVLAAGGGPGGP\n")
    return h5, fa


def test_design_engine_with_checkpoint_and_scrna(tmp_path: Path) -> None:
    h5, fa = _h5ad_fasta(tmp_path)
    train, val = build_batches_from_files(
        h5,
        fa,
        "generic",
        cells_per_batch=4,
        scrna_min_cells=2,
        scrna_min_genes=5,
        scrna_n_hvg=100,
    )
    bp = tmp_path / "b.pt"
    save_batches(bp, train, val)
    _, _, n_genes = load_batches(bp)

    device = "cpu"
    model = XenoArchitect(
        n_genes=n_genes,
        latent_dim=32,
        condition_dim=32,
        n_generator_heads=2,
        n_generator_layers=1,
        n_discriminator_heads=2,
        n_discriminator_layers=1,
        device=device,
    )
    ck = tmp_path / "m.pt"
    torch.save({"model_state_dict": model.state_dict(), "n_genes": n_genes}, ck)

    engine = DesignEngine(model, checkpoint_path=str(ck), device=device)
    pkgs = engine.design(
        cell_type="generic",
        conditioning_data={
            "scrna_h5ad": str(h5),
            "scrna_min_cells": 2,
            "scrna_min_genes": 5,
            "scrna_n_hvg": 100,
        },
        n_candidates=2,
        min_safety_score=0.0,
        max_oncogenic_probability=1.0,
    )
    assert isinstance(pkgs, list)
