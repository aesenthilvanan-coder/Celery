"""Degron motif prediction — delegates to rule-based DegronValidator."""

from celery.models.safety.safety_scorer import DegronValidator

__all__ = ["DegronValidator"]
