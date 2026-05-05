"""Tokenizer tests."""

from __future__ import annotations

import torch

from celery.data.preprocessing.sequence_tokenizer import ProteinTokenizer, RNATokenizer


def test_protein_encode_decode_roundtrip() -> None:
    tok = ProteinTokenizer(max_length=32)
    seq = "MKTAYIAKQR"
    t = tok.encode(seq, add_special_tokens=True)
    assert t.token_ids.shape[0] == tok.max_length + 2
    decoded = tok.decode(t.token_ids, skip_special=True)
    assert decoded.startswith("MKTAYIAKQR")


def test_rna_encode_mods() -> None:
    tok = RNATokenizer(max_length=64)
    t = tok.encode("AUG[m1psi]GC")
    assert t.attention_mask[:4].all()
    assert t.modification_mask[3]
