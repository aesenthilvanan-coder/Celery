"""Design Xenotelomerase from the command line (non-Click entry)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from celery.inference.design_engine import DesignEngine
from celery.models.xeno_architect import XenoArchitect

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Design a Xenotelomerase using Celery-Xeno")
    parser.add_argument("--cell-type", required=True)
    parser.add_argument("--scrna-h5ad", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--n-genes", type=int, default=None)
    parser.add_argument("--n-candidates", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-oncogenic-prob", type=float, default=0.15)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint
    ck = None
    if checkpoint_path is not None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        try:
            ck = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
        except TypeError:
            ck = torch.load(checkpoint_path, map_location=args.device)
    else:
        default_checkpoint = Path("checkpoints/best_model.pt")
        if default_checkpoint.is_file():
            checkpoint_path = default_checkpoint
            try:
                ck = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
            except TypeError:
                ck = torch.load(checkpoint_path, map_location=args.device)

    ng = args.n_genes if args.n_genes is not None else int((ck or {}).get("n_genes", 128))
    if ng <= 0:
        raise SystemExit("Set --n-genes to match preprocessing, or use a checkpoint with n_genes.")

    model = XenoArchitect(
        n_genes=ng,
        latent_dim=64,
        condition_dim=64,
        n_generator_heads=2,
        n_generator_layers=2,
        n_discriminator_heads=2,
        n_discriminator_layers=2,
        device=args.device,
    )
    if checkpoint_path is None:
        checkpoint_path = args.output / "_validation_untrained_checkpoint.pt"
        torch.save({"model_state_dict": model.state_dict(), "n_genes": ng}, checkpoint_path)
        logger.warning(
            "No checkpoint supplied; using an untrained validation checkpoint at %s",
            checkpoint_path,
        )
    engine = DesignEngine(model, str(checkpoint_path), device=args.device)

    if args.scrna_h5ad is not None:
        conditioning_data = {"scrna_h5ad": str(args.scrna_h5ad)}
    else:
        conditioning_data = {
            "conditioning_vector": torch.zeros(1, model.generator.condition_dim, dtype=torch.float32),
        }
        logger.warning("No --scrna-h5ad supplied; using a zero conditioning vector for validation.")

    packages = engine.design(
        cell_type=args.cell_type,
        conditioning_data=conditioning_data,
        n_candidates=args.n_candidates,
        temperature=args.temperature,
        top_p=args.top_p,
        max_oncogenic_probability=args.max_oncogenic_prob,
        verbose=args.verbose,
    )
    if not packages:
        logger.error("No designs passed.")
        return
    for pkg in packages:
        path = args.output / f"{pkg.design_id}.json"
        data = {k: v for k, v in pkg.__dict__.items() if not hasattr(v, "cpu")}
        data["plddt_scores"] = pkg.plddt_scores
        path.write_text(json.dumps(data, indent=2, default=str))
        logger.info("Wrote %s", path)


if __name__ == "__main__":
    main()
