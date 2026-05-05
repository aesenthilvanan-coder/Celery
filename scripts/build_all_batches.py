"""Build and save training batches for all four cell types."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch, logging
from pathlib import Path
from celery.data.pipelines.build_training_batches import build_batches_from_files, save_batches

logging.basicConfig(level=logging.WARNING)

RAW  = Path("data/raw")
PROC = Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)

CELL_TYPES = {
    "keratinocyte":    RAW / "keratinocyte.h5ad",
    "lung_epithelial": RAW / "lung_epithelial.h5ad",
    "hepatocyte":      RAW / "hepatocyte.h5ad",
    "fibroblast":      RAW / "fibroblast.h5ad",
}

for ct, h5ad in CELL_TYPES.items():
    out = PROC / (ct + "_batches.pt")
    if out.exists():
        print(f"  {ct}: already exists, skipping")
        continue
    print(f"Building batches for {ct}...")
    try:
        train, val = build_batches_from_files(
            h5ad_path=h5ad,
            fasta_path=RAW / "safe_proteins.fasta",
            cell_type=ct,
            cells_per_batch=8,
            max_protein_length=256,
            scrna_min_cells=5,
            scrna_min_genes=20,
            scrna_n_hvg=512,
        )
        save_batches(out, train, val)
        print(f"  {ct}: {len(train)} train + {len(val)} val, n_genes={train[0]['scrna_expression'].shape[1]}")
    except Exception as e:
        import traceback
        print(f"  {ct}: FAILED")
        traceback.print_exc()

print("\nAll batch files:")
for f in sorted(PROC.glob("*_batches.pt")):
    obj = torch.load(f, map_location="cpu", weights_only=False)
    print(f"  {f.name}: train={len(obj['train'])}  val={len(obj['val'])}  n_genes={obj['n_genes']}")
