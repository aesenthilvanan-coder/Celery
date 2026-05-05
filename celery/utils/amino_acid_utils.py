"""Utility functions for amino acid sequence operations."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int = 0,
) -> torch.Tensor:
    """Sample next tokens from logits using nucleus (top-p) sampling."""
    if temperature != 1.0:
        logits = logits / max(temperature, 1e-8)

    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        values, _ = logits.topk(top_k, dim=-1)
        min_values = values[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < min_values, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = logits.sort(dim=-1, descending=True)
        sorted_probs = sorted_logits.softmax(dim=-1)
        cumulative_probs = sorted_probs.cumsum(dim=-1)
        sorted_remove = cumulative_probs - sorted_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove_mask = sorted_remove.scatter(1, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove_mask, float("-inf"))

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def compute_sequence_statistics(sequence: str) -> dict[str, float]:
    """Compute basic biophysical statistics for a protein sequence."""
    from celery.data.preprocessing.sequence_tokenizer import AA_PROPERTIES

    if not sequence:
        return {}

    residue_masses = {
        "A": 89.1,
        "R": 174.2,
        "N": 132.1,
        "D": 133.1,
        "C": 121.2,
        "Q": 146.2,
        "E": 147.1,
        "G": 75.1,
        "H": 155.2,
        "I": 131.2,
        "L": 131.2,
        "K": 146.2,
        "M": 149.2,
        "F": 165.2,
        "P": 115.1,
        "S": 105.1,
        "T": 119.1,
        "W": 204.2,
        "Y": 181.2,
        "V": 117.1,
    }
    seq = sequence.upper()
    mw = sum(residue_masses.get(aa, 110.0) for aa in seq)
    mw -= (len(seq) - 1) * 18.02

    hydro_sum = sum(AA_PROPERTIES.get(aa, {"hydrophobic": 0})["hydrophobic"] for aa in seq)
    avg_hydrophobicity = hydro_sum / len(seq)

    pos_aa = seq.count("R") + seq.count("K") + seq.count("H") * 0.1
    neg_aa = seq.count("D") + seq.count("E")
    net_charge = pos_aa - neg_aa

    idp_aa = set("GSEKRQP")
    idp_fraction = sum(1 for aa in seq if aa in idp_aa) / len(seq)

    return {
        "molecular_weight_Da": mw,
        "sequence_length": len(seq),
        "average_hydrophobicity": avg_hydrophobicity,
        "estimated_net_charge_pH74": net_charge,
        "idp_fraction": idp_fraction,
        "cys_count": seq.count("C"),
        "pro_count": seq.count("P"),
    }


def validate_sequence_characters(sequence: str) -> tuple[bool, list[str]]:
    valid_chars = set("ACDEFGHIKLMNPQRSTVWYBZJUOX")
    invalid = [c for c in sequence.upper() if c not in valid_chars]
    return len(invalid) == 0, invalid
