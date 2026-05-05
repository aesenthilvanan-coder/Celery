"""
Celery-Xeno CLI. Installed as `celery-xeno` to avoid PyPI name clash with Celery (task queue).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

BANNER = """
[cyan]celery-xeno[/cyan] — Xenotelomerase design framework v0.1.0
"""


@click.group()
@click.version_option("0.1.0", prog_name="celery-xeno")
def cli() -> None:
    """Context-locked Xenotelomerase design (research software)."""


@cli.command("design")
@click.option("--cell-type", required=True)
@click.option("--checkpoint", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option("--scrna-h5ad", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option(
    "--scrna-min-cells",
    type=int,
    default=200,
    show_default=True,
    help="Gene filter: keep genes detected in at least this many cells (Scanpy filter_genes).",
)
@click.option(
    "--scrna-min-genes",
    type=int,
    default=500,
    show_default=True,
    help="Cell filter: keep cells with at least this many genes (must be ≤ matrix width).",
)
@click.option(
    "--scrna-n-hvg",
    type=int,
    default=3000,
    show_default=True,
    help="Highly variable genes (must match checkpoint n_genes after preprocessing).",
)
@click.option("--scrna-hvg-flavor", default="seurat", show_default=True)
@click.option("--n-genes", type=int, default=None, help="If omitted, read from checkpoint n_genes.")
@click.option("--n-candidates", default=8, type=int, show_default=True)
@click.option("--temperature", default=0.8, type=float, show_default=True)
@click.option("--max-oncogenic-prob", default=0.15, type=float, show_default=True)
@click.option("--output", default="outputs/", type=click.Path())
def design_cmd(
    cell_type: str,
    checkpoint: str,
    scrna_h5ad: str,
    scrna_min_cells: int,
    scrna_min_genes: int,
    scrna_n_hvg: int,
    scrna_hvg_flavor: str,
    n_genes: int | None,
    n_candidates: int,
    temperature: float,
    max_oncogenic_prob: float,
    output: str,
) -> None:
    """Generate candidate designs (requires checkpoint and real scRNA matrix)."""
    console.print(BANNER)
    import torch

    from celery.inference.design_engine import DesignEngine
    from celery.models.xeno_architect import XenoArchitect

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        ck = torch.load(checkpoint, map_location=device, weights_only=False)
    except TypeError:
        ck = torch.load(checkpoint, map_location=device)
    ng = n_genes if n_genes is not None else int(ck.get("n_genes", 0))
    if ng <= 0:
        raise click.ClickException(
            "Could not determine n_genes: pass --n-genes matching your preprocessing HVG width, "
            "or train with a checkpoint that stores n_genes."
        )

    model = XenoArchitect(
        n_genes=ng,
        latent_dim=64,
        condition_dim=64,
        n_generator_heads=2,
        n_generator_layers=2,
        n_discriminator_heads=2,
        n_discriminator_layers=2,
        device=device,
    )
    engine = DesignEngine(model, checkpoint_path=checkpoint, device=device)
    packages = engine.design(
        cell_type=cell_type,
        conditioning_data={
            "scrna_h5ad": scrna_h5ad,
            "scrna_min_cells": scrna_min_cells,
            "scrna_min_genes": scrna_min_genes,
            "scrna_n_hvg": scrna_n_hvg,
            "scrna_hvg_flavor": scrna_hvg_flavor,
        },
        n_candidates=n_candidates,
        temperature=temperature,
        max_oncogenic_probability=max_oncogenic_prob,
    )
    if not packages:
        console.print("[red]No packages passed gates.[/red]")
        sys.exit(1)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    for pkg in packages:
        path = out / f"{pkg.design_id}.json"
        data = {k: v for k, v in pkg.__dict__.items() if not hasattr(v, "cpu")}
        data["plddt_scores"] = pkg.plddt_scores
        path.write_text(json.dumps(data, indent=2, default=str))
    console.print(f"[green]Wrote {len(packages)} package(s) to {out}[/green]")


@cli.command("evaluate")
@click.option("--sequence", required=True)
@click.option("--cell-type", required=True)
@click.option("--rna", "rna_sequence", required=True, help="xTR / RNA sequence for ribozyme checks")
def evaluate_cmd(sequence: str, cell_type: str, rna_sequence: str) -> None:
    """Run rule-based safety scoring on a protein + RNA pair."""
    console.print(BANNER)
    from celery.models.safety.safety_scorer import SafetyScorer

    L = len(sequence)
    boundaries = {
        "A": (0, int(L * 0.47)),
        "B": (int(L * 0.47), int(L * 0.70)),
        "C": (int(L * 0.70), int(L * 0.83)),
        "D": (int(L * 0.83), L),
    }
    scorer = SafetyScorer(cell_type=cell_type)
    report = scorer.evaluate(
        protein_sequence=sequence,
        rna_sequence=rna_sequence,
        domain_boundaries=boundaries,
    )
    table = Table(title="Safety axes")
    table.add_column("Axis")
    table.add_column("Score", justify="right")
    for name, val in [
        ("Degron", report.degron_validity_score),
        ("Ribozyme", report.ribozyme_integrity_score),
        ("BH3", report.bh3_mimic_score),
        ("Cofactor", report.cofactor_specificity_score),
        ("Processivity", report.processivity_cap_score),
        ("Cross-react", report.cross_reactivity_score),
    ]:
        table.add_row(name, f"{val:.3f}")
    console.print(table)
    console.print(Panel(f"Overall: {report.overall_safety_score:.3f} | Pass: {report.passes_safety_gate}"))


@cli.command("train")
@click.option("--config", required=True, type=click.Path(exists=True))
@click.option("--batches", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--resume", type=click.Path(exists=True), default=None)
@click.option("--dry-run", is_flag=True)
def train_cmd(config: str, batches: str | None, resume: str | None, dry_run: bool) -> None:
    """Train from YAML; requires batches_path in config or --batches."""
    console.print(BANNER)
    import yaml

    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if batches:
        inner = cfg.setdefault("adversarial_training", {})
        inner["batches_path"] = str(batches)
    if dry_run:
        inner = cfg.setdefault("adversarial_training", {})
        inner["max_epochs"] = 1
        inner["warmup_steps"] = 1
    from scripts.train_celery import run_training

    run_training(cfg, resume_from=resume)


if __name__ == "__main__":
    cli()
