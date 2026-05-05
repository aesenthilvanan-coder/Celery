"""Pytest configuration."""

from __future__ import annotations

import os

# Avoid OpenMP duplicate-runtime abort on macOS when torch + numpy both link libomp.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pytest
import torch


@pytest.fixture(scope="session")
def torch_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
