"""Sequence-level functional summaries from primary sequence."""

from __future__ import annotations

from celery.utils.amino_acid_utils import compute_sequence_statistics


def summarize_sequence(seq: str) -> dict[str, float]:
    return compute_sequence_statistics(seq)
