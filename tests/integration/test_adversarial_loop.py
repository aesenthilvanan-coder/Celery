"""Training uses batches built only from real files (h5ad + FASTA)."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np

from celery.data.pipelines.build_training_batches import build_batches_from_files, save_batches
from scripts.train_celery import run_training


def _write_h5ad_and_fasta(tmp: Path) -> tuple[Path, Path]:
    h5 = tmp / "cells.h5ad"
    rng = np.random.default_rng(1)
    X = rng.poisson(2, (40, 300)).astype(np.float32)
    adata = ad.AnnData(X)
    adata.var_names = [f"G{i}" for i in range(300)]
    adata.write_h5ad(h5)
    fa = tmp / "proteins.fasta"
    fa.write_text(">design1\nMKVLWAIVLFGDWGCVGCAPHEGGGGPGGPAAAELAANFAKKVLHQQQPAVLAAGGGPGGP\n")
    return h5, fa


def test_preprocess_and_train_roundtrip(tmp_path: Path) -> None:
    h5, fa = _write_h5ad_and_fasta(tmp_path)
    train, val = build_batches_from_files(
        h5,
        fa,
        "generic",
        cells_per_batch=4,
        max_protein_length=64,
        scrna_min_cells=2,
        scrna_min_genes=5,
        scrna_n_hvg=100,
    )
    bp = tmp_path / "training_batches.pt"
    save_batches(bp, train, val)
    cfg = {
        "adversarial_training": {
            "max_epochs": 1,
            "warmup_steps": 1,
            "lr_ratio": 1,
            "output_dir": str(tmp_path / "ckpt"),
            "batches_path": str(bp),
        }
    }
    run_training(cfg)
    assert (tmp_path / "ckpt" / "best_model.pt").is_file()
