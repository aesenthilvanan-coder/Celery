"""RNA sequence helpers."""

from __future__ import annotations


def dna_to_rna(seq: str) -> str:
    return seq.upper().replace("T", "U")


def gc_fraction(seq: str) -> float:
    s = seq.upper().replace("T", "U")
    if not s:
        return 0.0
    gc = sum(1 for c in s if c in "GC")
    return gc / len(s)
