"""Build training batch tensors from raw scRNA-seq (.h5ad) and protein FASTA."""

from __future__ import annotations

import argparse
import logging

from celery.data.pipelines.build_training_batches import build_batches_from_files, save_batches

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build training_batches.pt from real h5ad + FASTA (no random tensors)."
    )
    parser.add_argument("--h5ad", type=str, required=True, help="Path to .h5ad or .loom")
    parser.add_argument("--fasta", type=str, required=True, help="Path to protein FASTA")
    parser.add_argument("--cell-type", type=str, required=True)
    parser.add_argument("--output", type=str, default="data/processed/training_batches.pt")
    parser.add_argument("--cells-per-batch", type=int, default=4)
    parser.add_argument("--max-protein-length", type=int, default=64)
    args = parser.parse_args()

    train, val = build_batches_from_files(
        args.h5ad,
        args.fasta,
        args.cell_type,
        cells_per_batch=args.cells_per_batch,
        max_protein_length=args.max_protein_length,
    )
    save_batches(args.output, train, val)
    logger.info("Done: %s", args.output)


if __name__ == "__main__":
    main()
