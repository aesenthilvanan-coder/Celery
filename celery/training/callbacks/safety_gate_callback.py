"""Safety gate logging hook (extend to push metrics to W&B or other backends)."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def log_safety_gate(step: int, passes: bool, score: float) -> None:
    logger.info("step=%s safety_gate=%s score=%.4f", step, passes, score)
