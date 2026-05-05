"""Load protein sequences from FASTA for supervised pretraining."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


def iter_fasta(path: Path) -> Iterator[tuple[str, str]]:
    import gzip
    header: str | None = None
    chunks: list[str] = []
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if header is not None:
            yield header, "".join(chunks)


class ProteinSequenceLoader:
    def __init__(self, fasta_path: str | Path, max_sequences: int = 10_000) -> None:
        self.fasta_path = Path(fasta_path)
        self.max_sequences = max_sequences

    def load_sequences(self) -> list[str]:
        if not self.fasta_path.exists():
            raise FileNotFoundError(self.fasta_path)
        out: list[str] = []
        for _hid, seq in iter_fasta(self.fasta_path):
            out.append(seq)
            if len(out) >= self.max_sequences:
                break
        logger.info("Loaded %s protein sequences", len(out))
        return out
