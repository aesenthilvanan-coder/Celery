"""Optional Weights & Biases logging."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def log_metrics(metrics: dict[str, Any], step: int | None = None) -> None:
    try:
        import wandb

        wandb.log(metrics, step=step)
    except Exception as exc:
        logger.debug("wandb.log skipped: %s", exc)
