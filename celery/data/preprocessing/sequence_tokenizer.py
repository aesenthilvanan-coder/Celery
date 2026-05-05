"""
Amino acid and nucleotide sequence tokenizer for Celery.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

AA_VOCAB = {
    "<PAD>": 0,
    "<MASK>": 1,
    "<CLS>": 2,
    "<SEP>": 3,
    "<UNK>": 4,
    "A": 5,
    "R": 6,
    "N": 7,
    "D": 8,
    "C": 9,
    "Q": 10,
    "E": 11,
    "G": 12,
    "H": 13,
    "I": 14,
    "L": 15,
    "K": 16,
    "M": 17,
    "F": 18,
    "P": 19,
    "S": 20,
    "T": 21,
    "W": 22,
    "Y": 23,
    "V": 24,
    "X": 25,
    "B": 26,
    "Z": 27,
    "J": 28,
    "U": 29,
    "O": 30,
}

AA_VOCAB_INV = {v: k for k, v in AA_VOCAB.items()}
AA_VOCAB_SIZE = len(AA_VOCAB)

RNA_VOCAB = {
    "<PAD>": 0,
    "<MASK>": 1,
    "<CLS>": 2,
    "<SEP>": 3,
    "A": 4,
    "U": 5,
    "C": 6,
    "G": 7,
    "m1psi": 8,
    "5mC": 9,
    "m6A": 10,
    "N": 11,
}
RNA_VOCAB_INV = {v: k for k, v in RNA_VOCAB.items()}
RNA_VOCAB_SIZE = len(RNA_VOCAB)

AA_PROPERTIES = {
    "A": {"hydrophobic": 1.8, "charge": 0, "size": 1.0, "helix_propensity": 1.45},
    "R": {"hydrophobic": -4.5, "charge": 1, "size": 3.0, "helix_propensity": 0.98},
    "N": {"hydrophobic": -3.5, "charge": 0, "size": 2.0, "helix_propensity": 0.77},
    "D": {"hydrophobic": -3.5, "charge": -1, "size": 2.0, "helix_propensity": 0.98},
    "C": {"hydrophobic": 2.5, "charge": 0, "size": 1.5, "helix_propensity": 0.77},
    "Q": {"hydrophobic": -3.5, "charge": 0, "size": 2.5, "helix_propensity": 1.11},
    "E": {"hydrophobic": -3.5, "charge": -1, "size": 2.5, "helix_propensity": 1.53},
    "G": {"hydrophobic": -0.4, "charge": 0, "size": 0.5, "helix_propensity": 0.53},
    "H": {"hydrophobic": -3.2, "charge": 0, "size": 2.5, "helix_propensity": 1.00},
    "I": {"hydrophobic": 4.5, "charge": 0, "size": 2.0, "helix_propensity": 1.00},
    "L": {"hydrophobic": 3.8, "charge": 0, "size": 2.0, "helix_propensity": 1.34},
    "K": {"hydrophobic": -3.9, "charge": 1, "size": 3.0, "helix_propensity": 1.07},
    "M": {"hydrophobic": 1.9, "charge": 0, "size": 2.5, "helix_propensity": 1.20},
    "F": {"hydrophobic": 2.8, "charge": 0, "size": 3.0, "helix_propensity": 1.12},
    "P": {"hydrophobic": -1.6, "charge": 0, "size": 1.5, "helix_propensity": 0.59},
    "S": {"hydrophobic": -0.8, "charge": 0, "size": 1.5, "helix_propensity": 0.79},
    "T": {"hydrophobic": -0.7, "charge": 0, "size": 1.5, "helix_propensity": 0.77},
    "W": {"hydrophobic": -0.9, "charge": 0, "size": 4.0, "helix_propensity": 1.02},
    "Y": {"hydrophobic": -1.3, "charge": 0, "size": 3.5, "helix_propensity": 0.61},
    "V": {"hydrophobic": 4.2, "charge": 0, "size": 1.5, "helix_propensity": 1.06},
}

KNOWN_DEGRON_PATTERNS = {
    "PEST": r"[P][^WFYCMLIVH]{1,10}[ST][^WFYCMLIVH]{1,10}[ED]",
    "D-box": r"R..L",
    "KEN-box": r"KEN",
    "CRL4": r"[DE]{2,}[ST]",
    "SCF-box": r"[ST]P[^P][^P]",
    "SPOP": r"[ST][ST]TS",
    "PCNA_PIP_box": r"Q[^WFYCMLIVH]{1,3}[QL][^WFYCMLIVH]{2}[FY][FY]",
    "CRL1_FBW7": r"[LI]P[ST]P",
    "cyclin_docking": r"[RK]{2}[^WFYCMLIVH]{4}L",
}


@dataclass
class TokenizedProtein:
    sequence: str
    token_ids: torch.Tensor
    attention_mask: torch.Tensor
    property_features: torch.Tensor
    domain_labels: Optional[torch.Tensor] = None

    def __len__(self) -> int:
        return len(self.sequence)


@dataclass
class TokenizedRNA:
    sequence: str
    token_ids: torch.Tensor
    attention_mask: torch.Tensor
    modification_mask: torch.Tensor
    ribozyme_positions: list[int] = field(default_factory=list)


class ProteinTokenizer:
    def __init__(self, max_length: int = 1200) -> None:
        self.max_length = max_length
        self.vocab = AA_VOCAB
        self.vocab_inv = AA_VOCAB_INV
        self.vocab_size = AA_VOCAB_SIZE
        self.pad_token_id = AA_VOCAB["<PAD>"]
        self.mask_token_id = AA_VOCAB["<MASK>"]
        self.cls_token_id = AA_VOCAB["<CLS>"]
        self.sep_token_id = AA_VOCAB["<SEP>"]

    def encode(
        self,
        sequence: str,
        add_special_tokens: bool = True,
        domain_labels: Optional[list[int]] = None,
    ) -> TokenizedProtein:
        sequence = sequence.upper().strip()
        clean_seq = ""
        for char in sequence:
            clean_seq += char if char in self.vocab else "X"
        sequence = clean_seq

        tokens: list[int] = []
        if add_special_tokens:
            tokens.append(self.cls_token_id)
        for aa in sequence:
            tokens.append(self.vocab.get(aa, self.vocab["<UNK>"]))
        if add_special_tokens:
            tokens.append(self.sep_token_id)

        max_tokens = self.max_length + (2 if add_special_tokens else 0)
        if len(tokens) > max_tokens:
            tokens = (
                tokens[: max_tokens - 1] + [self.sep_token_id]
                if add_special_tokens
                else tokens[:max_tokens]
            )

        seq_len = len(tokens)
        token_ids = torch.zeros(self.max_length + 2, dtype=torch.long)
        token_ids[:seq_len] = torch.tensor(tokens, dtype=torch.long)

        attention_mask = torch.zeros(self.max_length + 2, dtype=torch.bool)
        attention_mask[:seq_len] = True

        residues = list(sequence[: self.max_length])
        props: list[list[float]] = []
        for aa in residues:
            p = AA_PROPERTIES.get(
                aa,
                {"hydrophobic": 0, "charge": 0, "size": 0, "helix_propensity": 0},
            )
            props.append([p["hydrophobic"], p["charge"], p["size"], p["helix_propensity"]])
        while len(props) < self.max_length + 2:
            props.append([0.0, 0.0, 0.0, 0.0])
        property_features = torch.tensor(props[: self.max_length + 2], dtype=torch.float32)

        domain_label_tensor = None
        if domain_labels is not None:
            domain_label_tensor = torch.zeros(self.max_length + 2, dtype=torch.long)
            offset = 1 if add_special_tokens else 0
            for i, label in enumerate(domain_labels[: self.max_length]):
                domain_label_tensor[i + offset] = label

        return TokenizedProtein(
            sequence=sequence,
            token_ids=token_ids,
            attention_mask=attention_mask,
            property_features=property_features,
            domain_labels=domain_label_tensor,
        )

    def decode(self, token_ids: torch.Tensor, skip_special: bool = True) -> str:
        special_ids = {self.pad_token_id, self.mask_token_id, self.cls_token_id, self.sep_token_id}
        seq = ""
        for tid in token_ids.tolist():
            aa = self.vocab_inv.get(tid, "X")
            if skip_special and tid in special_ids:
                continue
            seq += aa
        return seq

    def batch_encode(
        self,
        sequences: list[str],
        domain_labels_list: Optional[list[list[int]]] = None,
    ) -> dict[str, torch.Tensor]:
        encoded = [
            self.encode(
                seq,
                domain_labels=domain_labels_list[i] if domain_labels_list else None,
            )
            for i, seq in enumerate(sequences)
        ]
        return {
            "token_ids": torch.stack([e.token_ids for e in encoded]),
            "attention_mask": torch.stack([e.attention_mask for e in encoded]),
            "property_features": torch.stack([e.property_features for e in encoded]),
        }


class RNATokenizer:
    RIBOZYME_CONSENSUS = (
        "GGCCGGCATGGTCCCAGCCTCCTCGCTGGCGCCGGCTGGGCAACATGCTTCGGCATGGCG"
    )

    def __init__(self, max_length: int = 200) -> None:
        self.max_length = max_length
        self.vocab = RNA_VOCAB
        self.vocab_inv = RNA_VOCAB_INV
        self.vocab_size = RNA_VOCAB_SIZE

    def encode(self, sequence: str) -> TokenizedRNA:
        tokens: list[int] = []
        mods: list[bool] = []
        ribozyme_positions: list[int] = []
        clean_sequence = ""
        i = 0
        raw = sequence
        sequence = sequence.upper()
        while i < len(sequence):
            if sequence[i] == "[":
                end = sequence.find("]", i)
                if end == -1:
                    raise ValueError(f"Unclosed modification bracket at position {i}")
                # Preserve bracket spelling for vocab (e.g. m1psi, not M1PSI).
                mod_name = raw[i + 1 : end]
                mod_key = mod_name if mod_name in self.vocab else mod_name.lower()
                if mod_key in self.vocab:
                    tokens.append(self.vocab[mod_key])
                    mods.append(True)
                    clean_sequence += "U"
                else:
                    tokens.append(self.vocab["N"])
                    mods.append(False)
                    clean_sequence += "N"
                i = end + 1
            else:
                nt = sequence[i]
                tokens.append(self.vocab.get(nt, self.vocab["N"]))
                mods.append(False)
                clean_sequence += nt
                i += 1

        ribozyme_core = "GGCCGGCAT"
        idx = clean_sequence.find(ribozyme_core)
        if idx != -1:
            ribozyme_positions = list(range(idx, min(idx + 9, len(clean_sequence))))

        tokens = tokens[: self.max_length]
        mods = mods[: self.max_length]
        seq_len = len(tokens)

        token_ids = torch.zeros(self.max_length, dtype=torch.long)
        token_ids[:seq_len] = torch.tensor(tokens, dtype=torch.long)

        attention_mask = torch.zeros(self.max_length, dtype=torch.bool)
        attention_mask[:seq_len] = True

        modification_mask = torch.zeros(self.max_length, dtype=torch.bool)
        for j, is_mod in enumerate(mods):
            modification_mask[j] = is_mod

        return TokenizedRNA(
            sequence=clean_sequence,
            token_ids=token_ids,
            attention_mask=attention_mask,
            modification_mask=modification_mask,
            ribozyme_positions=ribozyme_positions,
        )
