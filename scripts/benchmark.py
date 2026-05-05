"""Report model size and optionally one timed forward pass from a batches .pt file."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from celery.data.pipelines.build_training_batches import load_batches
from celery.evaluation.benchmark_suite import report_model_scale, timed_forward_on_batch
from celery.models.xeno_architect import XenoArchitect

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint for timed forward")
    parser.add_argument("--batches-path", default=None, help="training_batches.pt for one batch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    rep = report_model_scale(device=args.device)
    logger.info("Parameter count: %s", int(rep["total_parameters"]))

    if args.checkpoint and Path(args.checkpoint).is_file() and args.batches_path:
        try:
            ck = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        except TypeError:
            ck = torch.load(args.checkpoint, map_location=args.device)
        n_genes = int(ck.get("n_genes", 128))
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
        model.load_state_dict(ck["model_state_dict"])
        train, _, _ = load_batches(args.batches_path)
        t = timed_forward_on_batch(model, train[0], args.device)
        rep.update(t)
        logger.info("Forward time (s): %.4f", t["forward_seconds"])

    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
