"""
Build adversarial training batches from real scRNA-seq (.h5ad) and protein FASTA.

Tensors are derived from file contents only (expression matrix, sequences).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

from celery.data.loaders.protein_sequence_loader import ProteinSequenceLoader
from celery.data.loaders.scrna_loader import ScRNALoader
from celery.data.preprocessing.sequence_tokenizer import ProteinTokenizer
from celery.models.encoders.cell_state_fusion import CELL_TYPE_REGISTRY

logger = logging.getLogger(__name__)


def _fixed_token_and_domain(
    seq: str,
    tokenizer: ProteinTokenizer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    enc = tokenizer.encode(seq, add_special_tokens=True)
    L = tokenizer.max_length + 2
    ids = enc.token_ids[:L].clone()
    attn = enc.attention_mask[:L].clone()
    dom = torch.full((L,), -1, dtype=torch.long)
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    aa_positions = [
        p
        for p in range(L)
        if bool(attn[p].item()) and int(ids[p].item()) not in (cls_id, sep_id, pad_id)
    ]
    total = len(aa_positions)
    if total == 0:
        raise ValueError("No amino-acid tokens after encoding; check FASTA sequence.")
    a_end = max(1, int(total * 0.47))
    b_end = max(a_end + 1, int(total * 0.70))
    c_end = max(b_end + 1, int(total * 0.83))
    for j, pos in enumerate(aa_positions):
        if j < a_end:
            dom[pos] = 0
        elif j < b_end:
            dom[pos] = 1
        elif j < c_end:
            dom[pos] = 2
        else:
            dom[pos] = 3
    return ids, attn, dom


def build_batches_from_files(
    h5ad_path: str | Path,
    fasta_path: str | Path,
    cell_type: str,
    *,
    cells_per_batch: int = 4,
    max_protein_length: int = 64,
    scrna_min_cells: int = 5,
    scrna_min_genes: int = 20,
    scrna_n_hvg: int = 128,
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """
    Returns (train_batches, val_batches) for AdversarialTrainer.

    Gene expression rows come from processed AnnData HVG matrix.
    Protein tokens come from FASTA sequences (cycled by row index).
    """
    h5ad_path = Path(h5ad_path)
    fasta_path = Path(fasta_path)
    if not h5ad_path.is_file():
        raise FileNotFoundError(h5ad_path)
    if not fasta_path.is_file():
        raise FileNotFoundError(fasta_path)

    sequences = ProteinSequenceLoader(fasta_path, max_sequences=10_000).load_sequences()
    if not sequences:
        raise ValueError(f"No sequences read from {fasta_path}")

    loader = ScRNALoader(
        h5ad_path,
        cell_type=cell_type,
        min_cells=scrna_min_cells,
        min_genes=scrna_min_genes,
        n_highly_variable_genes=min(scrna_n_hvg, 3000),
        target_n_cells=5000,
        hvg_flavor="seurat",
    )
    loader.load().preprocess()
    vecs = loader.extract_cell_context_vectors()
    global_expr = vecs["global_expression"]
    n_cells, n_genes = global_expr.shape
    if n_cells < 2:
        raise ValueError("Need at least two cells after preprocessing to build batches.")
    if n_genes < 8:
        raise ValueError("Need at least eight HVG dimensions; relax filters or use more genes.")

    gene_ids_row = torch.arange(1, n_genes + 1, dtype=torch.long)
    cell_type_id = CELL_TYPE_REGISTRY.get(cell_type.lower(), CELL_TYPE_REGISTRY["generic"])
    tokenizer = ProteinTokenizer(max_length=max_protein_length)

    def make_batch(row_start: int, row_end: int) -> dict[str, torch.Tensor]:
        b = row_end - row_start
        expr = global_expr[row_start:row_end].clone()
        gid = gene_ids_row.unsqueeze(0).expand(b, -1)
        mask = torch.ones(b, n_genes, dtype=torch.bool)
        telo = vecs["telomere_biology"][row_start:row_end].clone()
        if telo.shape[1] < 10:
            telo = torch.cat([telo, torch.zeros(b, 10 - telo.shape[1], dtype=telo.dtype)], dim=1)
        elif telo.shape[1] > 10:
            telo = telo[:, :10]
        onco = vecs["oncogenic_score"][row_start:row_end].clone()
        ct = torch.full((b,), cell_type_id, dtype=torch.long)
        tok_rows: list[torch.Tensor] = []
        dom_rows: list[torch.Tensor] = []
        attn_rows: list[torch.Tensor] = []
        for i in range(b):
            seq = sequences[(row_start + i) % len(sequences)]
            ids, attn, dom = _fixed_token_and_domain(seq, tokenizer)
            tok_rows.append(ids)
            attn_rows.append(attn)
            dom_rows.append(dom)
        return {
            "scrna_gene_ids": gid,
            "scrna_expression": expr,
            "scrna_mask": mask,
            "telomere_features": telo,
            "cell_type_ids": ct,
            "oncogenic_score": onco,
            "real_token_ids": torch.stack(tok_rows, dim=0),
            "real_attention_mask": torch.stack(attn_rows, dim=0),
            "domain_assignments": torch.stack(dom_rows, dim=0),
            "proteomics": {},
        }

    batches: list[dict[str, torch.Tensor]] = []
    step = cells_per_batch
    for start in range(0, n_cells - step + 1, step):
        batches.append(make_batch(start, start + step))

    if not batches:
        raise RuntimeError("No batches constructed.")

    n_val = max(1, len(batches) // 10)
    val_batches = batches[:n_val]
    train_batches = batches[n_val:] or batches
    if not train_batches:
        train_batches = batches
        val_batches = batches[-1:]
    return train_batches, val_batches


def save_batches(path: str | Path, train: list[dict[str, Any]], val: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_genes = int(train[0]["scrna_expression"].shape[1])
    torch.save({"train": train, "val": val, "n_genes": n_genes}, path)
    logger.info(
        "Wrote %s train batches, %s val batches, n_genes=%s to %s",
        len(train),
        len(val),
        n_genes,
        path,
    )


def load_batches(path: str | Path) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]], int]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "train" in obj and "val" in obj:
        n_genes = int(obj.get("n_genes", obj["train"][0]["scrna_expression"].shape[1]))
        return obj["train"], obj["val"], n_genes
    if isinstance(obj, list):
        n = max(1, len(obj) // 10)
        n_genes = int(obj[n]["scrna_expression"].shape[1]) if obj else 128
        return obj[n:], obj[:n], n_genes
    raise ValueError(f"Unrecognized batches file layout: {path}")
