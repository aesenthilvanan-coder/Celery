"""Save checkpoints to disk."""

from __future__ import annotations

from pathlib import Path

import torch


def save_checkpoint(path: Path | str, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
