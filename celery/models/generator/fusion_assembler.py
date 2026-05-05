"""Concatenate domain segments into a single fusion protein string."""

from __future__ import annotations


def assemble_fusion(domains: list[str], linker: str = "GGGGS" * 2) -> str:
    return linker.join(d for d in domains if d)
