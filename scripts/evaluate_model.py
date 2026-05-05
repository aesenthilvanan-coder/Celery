"""Load a checkpoint and report discriminator + safety metrics on a protein sequence."""

from __future__ import annotations

import argparse
import logging

import torch

from celery.data.preprocessing.sequence_tokenizer import ProteinTokenizer
from celery.evaluation.safety_evaluator import evaluate_safety
from celery.models.xeno_architect import XenoArchitect

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--sequence", required=True, help="Protein amino-acid sequence")
    parser.add_argument("--rna", required=True, help="xTR RNA sequence (IUPAC or bracket mods)")
    parser.add_argument("--cell-type", default="generic")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    try:
        ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    except TypeError:
        ckpt = torch.load(args.checkpoint, map_location=args.device)
    n_genes = int(ckpt.get("n_genes", 128))
    model = XenoArchitect(
        n_genes=n_genes,
        latent_dim=64,
        condition_dim=64,
        n_generator_heads=2,
        n_generator_layers=2,
        n_discriminator_heads=2,
        n_discriminator_layers=2,
        device=args.device,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tok = ProteinTokenizer()
    enc = tok.encode(args.sequence, add_special_tokens=True)
    L = int(enc.attention_mask.sum().item())
    token_ids = enc.token_ids[:L].unsqueeze(0).to(args.device)
    attn = enc.attention_mask[:L].unsqueeze(0).to(args.device)

    with torch.no_grad():
        out = model.discriminator_bank(token_ids, attn)

    Lp = len(args.sequence)
    boundaries = {
        "A": (0, int(Lp * 0.47)),
        "B": (int(Lp * 0.47), int(Lp * 0.70)),
        "C": (int(Lp * 0.70), int(Lp * 0.83)),
        "D": (int(Lp * 0.83), Lp),
    }
    report = evaluate_safety(
        cell_type=args.cell_type,
        protein=args.sequence,
        rna=args.rna,
        boundaries=boundaries,
    )

    logger.info("Oncogenic P (mean batch): %s", float(out["oncology"]["oncogenic_probability"].mean()))
    logger.info("Safety score: %s", float(out["safety_score"].mean()))
    logger.info("Rule safety overall: %s pass=%s", report.overall_safety_score, report.passes_safety_gate)


if __name__ == "__main__":
    main()
