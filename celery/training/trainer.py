"""High-level trainer facade wrapping AdversarialTrainer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from celery.models.xeno_architect import XenoArchitect
from celery.training.adversarial_trainer import AdversarialTrainer


def run_adversarial_training(
    config: dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str = "cpu",
    output_dir: str = "checkpoints/",
    use_wandb: bool = False,
) -> None:
    adv = config.get("adversarial_training", config)
    model = XenoArchitect(device=device)
    trainer = AdversarialTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        output_dir=output_dir,
        use_wandb=use_wandb,
    )
    trainer.train(int(adv.get("max_epochs", 1)))
