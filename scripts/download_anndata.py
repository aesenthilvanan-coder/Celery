"""Download PBMC3k h5ad using scanpy for local training data."""

import logging
from pathlib import Path

import scanpy as sc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main() -> None:
    dest = Path("data/raw/pbmc3k.h5ad")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        logger.info("Already exists: %s", dest)
        return
    
    logger.info("Downloading PBMC3k dataset via scanpy...")
    adata = sc.datasets.pbmc3k()
    
    # Needs some basic preprocessing to have 'X' in expected shape/type
    logger.info("Saving to %s", dest)
    adata.write_h5ad(dest)
    logger.info("Done.")

if __name__ == "__main__":
    main()
