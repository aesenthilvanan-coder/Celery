"""Gaussian jitter for scRNA expression augmentation."""

from __future__ import annotations

import numpy as np


def jitter_expression(expr: np.ndarray, noise_std: float = 0.05) -> np.ndarray:
    """Add Gaussian noise and clip to non-negative."""
    return np.clip(expr + np.random.normal(0.0, noise_std, size=expr.shape), 0.0, None)
