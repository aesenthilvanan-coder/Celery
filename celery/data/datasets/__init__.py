"""
Training batches are built from files via `celery.data.pipelines.build_training_batches`.
This package intentionally does not ship random-tensor Dataset classes.
"""

from celery.data.pipelines.build_training_batches import build_batches_from_files, load_batches, save_batches

__all__ = ["build_batches_from_files", "save_batches", "load_batches"]
