"""cDNA / mRNA coding sequence from a protein string using a fixed codon table."""

from __future__ import annotations

# Single preferred codon per amino acid (human-biased common choices; not a full CAI optimizer).
_CODON: dict[str, str] = {
    "A": "GCT",
    "C": "TGT",
    "D": "GAC",
    "E": "GAG",
    "F": "TTC",
    "G": "GGC",
    "H": "CAT",
    "I": "ATT",
    "K": "AAG",
    "L": "CTG",
    "M": "ATG",
    "N": "AAC",
    "P": "CCT",
    "Q": "CAG",
    "R": "CGG",
    "S": "TCC",
    "T": "ACC",
    "V": "GTG",
    "W": "TGG",
    "Y": "TAC",
    "X": "GCT",
    "B": "AAC",
    "Z": "GAG",
    "J": "CTG",
    "U": "TGC",
    "O": "TGC",
}


def codon_optimize_cdna(protein_sequence: str, stop: str = "TAA") -> str:
    """Concatenate one codon per residue plus a DNA stop codon."""
    parts: list[str] = []
    for aa in protein_sequence.upper().strip():
        if aa.isspace():
            continue
        parts.append(_CODON.get(aa, "GCT"))
    parts.append(stop)
    return "".join(parts)
