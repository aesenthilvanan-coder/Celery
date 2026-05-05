"""Thin wrappers around safety regularization in combined_loss."""

from __future__ import annotations

from celery.training.losses.combined_loss import SafetyRegularizationLoss

__all__ = ["SafetyRegularizationLoss"]
