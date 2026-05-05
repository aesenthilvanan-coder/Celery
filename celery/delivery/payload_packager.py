"""Pair protein and xTR sequences for dual-payload packaging."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PayloadBundle:
    protein_sequence: str
    xtr_sequence: str


def package_dual_payload(protein_sequence: str, xtr_sequence: str) -> PayloadBundle:
    return PayloadBundle(protein_sequence=protein_sequence, xtr_sequence=xtr_sequence)
