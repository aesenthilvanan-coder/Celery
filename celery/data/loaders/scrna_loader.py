"""
Single-cell RNA-seq data loader for Celery.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import anndata as ad
import numpy as np
import scanpy as sc
import torch

logger = logging.getLogger(__name__)

ONCOGENIC_MARKERS = [
    "MYC",
    "CCND1",
    "BCL2",
    "KRAS",
    "EGFR",
    "TP53",
    "CDKN2A",
    "TERT",
    "CDK4",
    "MDM2",
    "PCNA",
    "KI67",
    # HSC / leukemia markers
    "ABL1",
    "FLT3",
    "NPM1",
    "RUNX1",
    # Intestinal / CRC markers
    "APC",
    "CTNNB1",
    "SMAD4",
    "CDH1",
]

TUMOR_SUPPRESSOR_MARKERS = {"TP53", "CDKN2A", "APC", "RUNX1", "SMAD4", "CDH1"}

HEALTHY_STATE_MARKERS = {
    "keratinocyte": ["KRT14", "KRT5", "KRT1", "KRT10", "IVL", "FLG", "DSG1"],
    "lung_epithelial": ["NKX2-1", "SFTPC", "SFTPB", "AGER", "HOPX", "CLDN18"],
    "fibroblast": ["COL1A1", "COL1A2", "VIM", "FAP", "PDGFRA"],
    "hepatocyte": ["ALB", "APOE", "CYP3A4", "HNF4A", "TTR"],
    "cardiomyocyte": ["MYH7", "MYH6", "TNNT2", "ACTC1", "NKX2-5"],
    "neuron": ["MAP2", "TUBB3", "SYP", "SNAP25", "RBFOX3"],
    "intestinal_epithelial": [
        "EPCAM",
        "CDH1",
        "KRT18",
        "KRT8",
        "VIL1",
        "MUC2",
        "CHGA",
        "LGR5",
        "OLFM4",
        "ASCL2",
    ],
    "hematopoietic_stem_cell": [
        "CD34",
        "CD38",
        "THY1",
        "PROM1",
        "ITGA6",
        "MLLT3",
        "MECOM",
        "HLF",
        "AVP",
        "CRHBP",
    ],
    "generic": ["GAPDH"],
}

SHELTERIN_MARKERS = ["TERF1", "TERF2", "TERF2IP", "TINF2", "ACD", "POT1"]

DDR_MARKERS = [
    "BRCA1",
    "BRCA2",
    "ATM",
    "ATR",
    "H2AFX",
    "TP53BP1",
    "RAD51",
    "CHEK1",
    "CHEK2",
]


class ScRNALoader:
    def __init__(
        self,
        data_path: Union[str, Path],
        cell_type: str,
        min_cells: int = 200,
        min_genes: int = 500,
        max_mito_fraction: float = 0.20,
        target_n_cells: int = 5000,
        n_highly_variable_genes: int = 3000,
        normalize_total_counts: float = 1e4,
        hvg_flavor: str = "seurat",
    ) -> None:
        self.data_path = Path(data_path)
        self.cell_type = cell_type.lower()
        self.min_cells = min_cells
        self.min_genes = min_genes
        self.max_mito_fraction = max_mito_fraction
        self.target_n_cells = target_n_cells
        self.n_hvg = n_highly_variable_genes
        self.normalize_total = normalize_total_counts
        self.hvg_flavor = hvg_flavor
        self._adata: Optional[ad.AnnData] = None
        self._processed: bool = False

    def load(self) -> ScRNALoader:
        logger.info("Loading scRNA-seq data from %s", self.data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path does not exist: {self.data_path}")

        suffix = self.data_path.suffix
        if suffix == ".h5ad":
            self._adata = ad.read_h5ad(self.data_path)
        elif suffix == ".loom":
            self._adata = ad.read_loom(self.data_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Use .h5ad or .loom")

        logger.info("Loaded AnnData: %s cells x %s genes", self._adata.n_obs, self._adata.n_vars)
        return self

    def preprocess(self) -> ScRNALoader:
        if self._adata is None:
            raise RuntimeError("Must call .load() before .preprocess()")

        adata = self._adata.copy()

        logger.info("Running quality control filters...")
        sc.pp.filter_cells(adata, min_genes=self.min_genes)
        sc.pp.filter_genes(adata, min_cells=self.min_cells)

        adata.var["mt"] = adata.var_names.str.startswith("MT-")
        sc.pp.calculate_qc_metrics(
            adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
        )

        n_before = adata.n_obs
        adata = adata[adata.obs["pct_counts_mt"] < (self.max_mito_fraction * 100)]
        logger.info("Filtered %s high-mito cells (%s remaining)", n_before - adata.n_obs, adata.n_obs)

        logger.info("Normalizing expression data...")
        sc.pp.normalize_total(adata, target_sum=self.normalize_total)
        sc.pp.log1p(adata)
        adata.layers["log_norm"] = adata.X.copy()

        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=self.n_hvg,
            batch_key=None,
            flavor=self.hvg_flavor,
        )

        sc.pp.scale(adata, max_value=10)
        # n_pcs = min(50, adata.n_obs - 1, adata.n_vars - 1)
        # n_pcs = max(2, n_pcs)
        # sc.pp.pca(adata, n_comps=n_pcs)
        # n_neighbors = max(2, min(15, adata.n_obs - 1))
        # n_pcs_neighbors = max(2, min(n_pcs, adata.n_obs - 1, adata.n_vars - 1))
        # sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs_neighbors)
        # sc.tl.umap(adata)
        # sc.tl.leiden(
        #     adata,
        #     resolution=0.5,
        #     flavor="igraph",
        #     n_iterations=2,
        #     directed=False,
        # )

        if adata.n_obs > self.target_n_cells:
            sc.pp.subsample(adata, n_obs=self.target_n_cells, random_state=42)
            logger.info("Subsampled to %s cells", self.target_n_cells)

        self._adata = adata
        self._processed = True
        logger.info("Preprocessing complete.")
        return self

    def extract_cell_context_vectors(self) -> dict[str, torch.Tensor]:
        if not self._processed:
            raise RuntimeError("Must call .preprocess() before extracting features")

        adata = self._adata
        results: dict[str, torch.Tensor] = {}

        onco_expr = self._get_gene_scores(adata, ONCOGENIC_MARKERS)
        tumor_suppressor_idx = [
            i for i, g in enumerate(ONCOGENIC_MARKERS) if g in TUMOR_SUPPRESSOR_MARKERS
        ]
        if tumor_suppressor_idx:
            onco_expr[:, tumor_suppressor_idx] = 1.0 - onco_expr[:, tumor_suppressor_idx]
        oncogenic_score = onco_expr.mean(axis=1)
        results["oncogenic_score"] = torch.tensor(oncogenic_score, dtype=torch.float32)

        healthy_markers = HEALTHY_STATE_MARKERS.get(self.cell_type, HEALTHY_STATE_MARKERS["generic"])
        healthy_expr = self._get_gene_scores(adata, healthy_markers)
        healthy_confidence = healthy_expr.mean(axis=1)
        results["healthy_confidence"] = torch.tensor(healthy_confidence, dtype=torch.float32)

        telo_expr = self._get_gene_scores(adata, SHELTERIN_MARKERS)
        results["telomere_biology"] = torch.tensor(telo_expr, dtype=torch.float32)

        ddr_expr = self._get_gene_scores(adata, DDR_MARKERS)
        ddr_score = ddr_expr.mean(axis=1)
        results["ddr_score"] = torch.tensor(ddr_score, dtype=torch.float32)

        hvg_mask = adata.var["highly_variable"].values
        log_norm = adata.layers["log_norm"]
        if hasattr(log_norm, "toarray"):
            global_expr = log_norm[:, hvg_mask].toarray()
        else:
            global_expr = np.asarray(log_norm[:, hvg_mask])
        results["global_expression"] = torch.tensor(global_expr, dtype=torch.float32)

        logger.info(
            "Extracted context vectors for %s cells, oncogenic_score range: [%.3f, %.3f]",
            adata.n_obs,
            float(oncogenic_score.min()),
            float(oncogenic_score.max()),
        )
        return results

    def _get_gene_scores(self, adata: ad.AnnData, gene_list: list[str]) -> np.ndarray:
        available = [g for g in gene_list if g in adata.var_names]
        missing = [g for g in gene_list if g not in adata.var_names]
        if missing:
            logger.debug("Genes not found in dataset: %s", missing)

        if not available:
            return np.zeros((adata.n_obs, len(gene_list)), dtype=np.float32)

        idxs = [adata.var_names.get_loc(g) for g in available]
        log_norm = adata.layers["log_norm"]
        if hasattr(log_norm, "toarray"):
            expr = log_norm[:, idxs].toarray()
        else:
            expr = np.asarray(log_norm[:, idxs])

        gene_min = expr.min(axis=0, keepdims=True)
        gene_max = expr.max(axis=0, keepdims=True)
        denom = np.where((gene_max - gene_min) > 1e-8, gene_max - gene_min, 1.0)
        expr_norm = (expr - gene_min) / denom

        full = np.zeros((adata.n_obs, len(gene_list)), dtype=np.float32)
        for i, g in enumerate(gene_list):
            if g in available:
                full[:, i] = expr_norm[:, available.index(g)]
        return full

    def get_population_summary(self) -> dict[str, float]:
        vectors = self.extract_cell_context_vectors()
        onco = vectors["oncogenic_score"].numpy()
        healthy = vectors["healthy_confidence"].numpy()

        healthy_mask = (onco < 0.3) & (healthy > 0.5)
        n_healthy = int(healthy_mask.sum())
        if n_healthy < 50:
            logger.warning("Only %s healthy cells found. Using all cells for population summary.", n_healthy)
            healthy_mask = np.ones(len(onco), dtype=bool)

        summary: dict[str, float] = {
            "mean_oncogenic_score": float(onco[healthy_mask].mean()),
            "mean_healthy_confidence": float(healthy[healthy_mask].mean()),
            "mean_ddr_score": float(vectors["ddr_score"].numpy()[healthy_mask].mean()),
            "n_healthy_cells": int(healthy_mask.sum()),
            "n_total_cells": int(len(onco)),
        }

        telo = vectors["telomere_biology"].numpy()[healthy_mask]
        for i, gene in enumerate(SHELTERIN_MARKERS):
            summary[f"shelterin_{gene}"] = float(telo[:, i].mean())

        return summary

    @property
    def adata(self) -> ad.AnnData:
        if self._adata is None:
            raise RuntimeError("Data not loaded yet.")
        return self._adata
