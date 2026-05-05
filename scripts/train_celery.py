"""Training entrypoint: loads real batch tensors from disk (see preprocess_all)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader, Dataset

import argparse
import ast

from celery.data.pipelines.build_training_batches import load_batches
from celery.models.xeno_architect import XenoArchitect
from celery.training.adversarial_trainer import AdversarialTrainer

logger = logging.getLogger(__name__)


class _BatchListDataset(Dataset):
    def __init__(self, batches: list[dict[str, torch.Tensor]]) -> None:
        self._batches = batches

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._batches[idx]


def _collate_single(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return batch[0]


def run_training(cfg: dict[str, Any], resume_from: Optional[str] = None) -> None:
    if resume_from:
        raise NotImplementedError("Checkpoint resume is not implemented yet.")
    inner = cfg.get("adversarial_training", cfg)
    batches_path = inner.get("batches_path") or cfg.get("batches_path")
    if not batches_path:
        raise ValueError(
            "Training requires `batches_path` in config (path to .pt from preprocess_all). "
            "Run: python scripts/preprocess_all.py --h5ad ... --fasta ... --cell-type ... --output ..."
        )
    train_batches, val_batches, n_genes_file = load_batches(batches_path)
    if not train_batches:
        raise ValueError("No training batches in file.")
    n_genes = int(n_genes_file)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = XenoArchitect(
        n_genes=n_genes,
        latent_dim=64,
        condition_dim=64,
        n_generator_heads=2,
        n_generator_layers=2,
        n_discriminator_heads=2,
        n_discriminator_layers=2,
        device=device,
    )
    train_loader = DataLoader(
        _BatchListDataset(train_batches),
        batch_size=1,
        shuffle=True,
        collate_fn=_collate_single,
    )
    val_loader = DataLoader(
        _BatchListDataset(val_batches),
        batch_size=1,
        shuffle=False,
        collate_fn=_collate_single,
    )
    trainer = AdversarialTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        device=device,
        output_dir=str(inner.get("output_dir", "checkpoints")),
        use_wandb=False,
    )
    epochs = int(inner.get("max_epochs", 2))
    logger.info("Training for %s epochs from %s", epochs, batches_path)
    trainer.train(epochs)
    Path(inner.get("output_dir", "checkpoints")).mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches-path", type=str, required=True, help="Path to batches .pt")
    parser.add_argument("--max-epochs", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    args = parser.parse_args()
    
    cfg = {
        "batches_path": args.batches_path,
        "max_epochs": args.max_epochs,
        "output_dir": args.output_dir
    }
    run_training(cfg)
