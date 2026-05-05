"""Download public datasets (minimal subset)."""

from __future__ import annotations

import argparse
import logging
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

DATA_SOURCES = {
    "swissprot": {
        "url": "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
        "dest": "data/raw/swissprot/uniprot_sprot.fasta.gz",
    },
}


def download_with_progress(url: str, dest: str) -> None:
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        logger.info("Already exists: %s", dest_path)
        return
    logger.info("Downloading %s → %s", url, dest_path)
    urllib.request.urlretrieve(url, dest_path)
    logger.info("Downloaded: %s", dest_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=list(DATA_SOURCES.keys()))
    args = parser.parse_args()
    keys = args.datasets or list(DATA_SOURCES.keys())
    for k in keys:
        download_with_progress(DATA_SOURCES[k]["url"], DATA_SOURCES[k]["dest"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
