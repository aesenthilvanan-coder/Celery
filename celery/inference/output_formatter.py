"""FASTA / JSON formatting helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def write_fasta(path: Path, header: str, sequence: str, width: int = 60) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f">{header}\n"]
    for i in range(0, len(sequence), width):
        lines.append(sequence[i : i + width] + "\n")
    path.write_text("".join(lines), encoding="utf-8")
