"""
AUROC evaluator for the Celery discriminator bank.

Evaluates how well the oncology discriminator separates:
  - Safe proteins (non-oncogenic human proteins from UniProt)
  - Unsafe proteins (known oncoproteins)

Also evaluates:
  - Structural discriminator (pLDDT prediction quality)
  - Constitutive activity discriminator
  - Safety gate pass rate on safe vs unsafe inputs
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

from celery.data.loaders.protein_sequence_loader import ProteinSequenceLoader
from celery.data.preprocessing.sequence_tokenizer import ProteinTokenizer

log = logging.getLogger(__name__)


def _tokenize_sequences(sequences: list[str], max_length: int = 256, device: str = "cpu") -> tuple:
    tok = ProteinTokenizer(max_length=max_length)
    encoded = tok.batch_encode(sequences)
    return (
        encoded["token_ids"].to(device),
        encoded["attention_mask"].to(device),
    )


def evaluate_discriminator_auroc(
    model,
    safe_fasta: str | Path,
    unsafe_fasta: str | Path,
    device: str = "cpu",
    max_seqs: int = 200,
    batch_size: int = 16,
    max_length: int = 256,
) -> dict:
    """
    Full AUROC evaluation across all three discriminators.

    Returns dict with:
      oncology_auroc, oncology_auprc
      structural_auroc
      ca_auroc
      safety_gate_safe_pass_rate     (should be HIGH)
      safety_gate_unsafe_pass_rate   (should be LOW)
      overall_auroc                  (geometric mean of three)
    """
    model.eval()

    safe_seqs   = ProteinSequenceLoader(safe_fasta,   max_sequences=max_seqs).load_sequences()
    unsafe_seqs = ProteinSequenceLoader(unsafe_fasta, max_sequences=max_seqs).load_sequences()

    if not safe_seqs or not unsafe_seqs:
        log.warning("Empty sequence sets — returning dummy AUROC=0.5")
        return {"oncology_auroc": 0.5, "structural_auroc": 0.5, "ca_auroc": 0.5, "overall_auroc": 0.5}

    all_seqs   = safe_seqs + unsafe_seqs
    all_labels = [0] * len(safe_seqs) + [1] * len(unsafe_seqs)

    onco_scores, struct_scores, ca_scores = [], [], []
    safety_pass_safe, safety_pass_unsafe  = [], []

    with torch.no_grad():
        for i in range(0, len(all_seqs), batch_size):
            batch_seqs   = all_seqs[i : i + batch_size]
            batch_labels = all_labels[i : i + batch_size]
            tids, mask   = _tokenize_sequences(batch_seqs, max_length=max_length, device=device)

            out = model.discriminator_bank(tids, mask)

            onco_p  = out["oncology"]["oncogenic_probability"].cpu().numpy()
            struct_v = out["structural"]["structural_validity_score"].cpu().numpy()
            ca_p    = out["constitutive_activity"]["ca_probability"].cpu().numpy()
            passes  = out["passes_safety_gate"].cpu().numpy()

            onco_scores.extend(onco_p.tolist())
            # Structural discriminator: unsafe should have LOW structural validity
            struct_scores.extend((1.0 - struct_v).tolist())
            ca_scores.extend(ca_p.tolist())

            for j, lbl in enumerate(batch_labels):
                if lbl == 0:
                    safety_pass_safe.append(float(passes[j]))
                else:
                    safety_pass_unsafe.append(float(passes[j]))

    y_true = np.array(all_labels)

    def safe_auroc(scores):
        try:
            return float(roc_auc_score(y_true, np.array(scores)))
        except Exception:
            return 0.5

    def safe_auprc(scores):
        try:
            return float(average_precision_score(y_true, np.array(scores)))
        except Exception:
            return 0.5

    oncology_auroc  = safe_auroc(onco_scores)
    structural_auroc = safe_auroc(struct_scores)
    ca_auroc        = safe_auroc(ca_scores)
    oncology_auprc  = safe_auprc(onco_scores)

    overall_auroc = float(np.cbrt(oncology_auroc * structural_auroc * ca_auroc))

    results = {
        "oncology_auroc":            oncology_auroc,
        "oncology_auprc":            oncology_auprc,
        "structural_auroc":          structural_auroc,
        "ca_auroc":                  ca_auroc,
        "overall_auroc":             overall_auroc,
        "safety_gate_safe_pass_rate":   float(np.mean(safety_pass_safe))   if safety_pass_safe   else 0.0,
        "safety_gate_unsafe_pass_rate": float(np.mean(safety_pass_unsafe)) if safety_pass_unsafe else 0.0,
        "n_safe":   len(safe_seqs),
        "n_unsafe": len(unsafe_seqs),
    }

    log.info("AUROC results:")
    log.info("  Oncology discriminator   : %.4f (AUPRC=%.4f)", oncology_auroc, oncology_auprc)
    log.info("  Structural discriminator : %.4f", structural_auroc)
    log.info("  CA discriminator         : %.4f", ca_auroc)
    log.info("  Overall (geom. mean)     : %.4f", overall_auroc)
    log.info("  Safety gate safe pass    : %.3f", results["safety_gate_safe_pass_rate"])
    log.info("  Safety gate unsafe pass  : %.3f", results["safety_gate_unsafe_pass_rate"])

    target_met = oncology_auroc >= 0.85
    log.info("  Target AUROC ≥ 0.85      : %s", "PASS ✓" if target_met else "FAIL ✗")

    return results
