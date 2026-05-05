"""Random amino acid masking for sequence augmentation."""

from __future__ import annotations

import random

AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")


def random_mask_aa(sequence: str, mask_prob: float = 0.15, mask_token: str = "X") -> str:
    """Randomly replace residues with a mask token."""
    return "".join(
        mask_token if random.random() < mask_prob else aa
        for aa in sequence
    )
