# Celery System Architecture

## Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CELERY SYSTEM                                │
│                                                                     │
│  ┌─────────────┐    ┌──────────────┐    ┌───────────────────────┐  │
│  │  DATA LAYER │───▶│ ENCODER BANK │───▶│  LATENT DESIGN SPACE  │  │
│  └─────────────┘    └──────────────┘    └───────────┬───────────┘  │
│                                                     │              │
│                                          ┌──────────▼──────────┐   │
│                                          │   cGAN GENERATOR    │   │
│                                          │  (Domain Weaver)    │   │
│                                          └──────────┬──────────┘   │
│                                                     │              │
│                              ┌──────────────────────▼────────────┐ │
│                              │      DISCRIMINATOR BANK           │ │
│                              │  ┌────────┐  ┌────────┐          │ │
│                              │  │Oncology│  │Struct. │  CA...   │ │
│                              │  └────────┘  └────────┘          │ │
│                              └──────────────┬────────────────────┘ │
│                                             │                      │
│                              ┌──────────────▼────────────────────┐ │
│                              │       SAFETY SCORING ENGINE       │ │
│                              └──────────────┬────────────────────┘ │
│                                             │                      │
│                              ┌──────────────▼────────────────────┐ │
│                              │     DESIGN PACKAGE ASSEMBLER      │ │
│                              └───────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

## Data Layer

Three input modalities condition the generator:

| Modality | Loader | Preprocessing |
|----------|--------|---------------|
| scRNA-seq | `ScRNALoader` (AnnData `.h5ad`) | QC filter → log-normalize → HVG → UMAP |
| Proteomics | `ProteomicsLoader` (TSV/CSV/Parquet) | log2 + z-score per run |
| Oncogenomics | `OncogenomicsLoader` (JSON) | marker-to-score, tumor-suppressor inversion |

## Encoder Bank

- **ScRNAEncoder**: Transformer encoder with Mixture-of-Experts FFN on gene expression tokens.
  Produces `cell_context_embedding` (256-d) and auxiliary `oncogenic_logit`, `healthy_logit`.
- **ProteomicsEncoder**: Mirrors ScRNAEncoder architecture applied to protein intensities.
- **CellStateFusionEncoder**: Fuses scRNA + proteomics + telomere features + cell-type embedding
  via cross-modal attention. Applies an **oncogenic gate** that suppresses the conditioning vector
  when oncogenic features are detected.

## Generator (DomainWeaver)

Conditional Transformer Decoder with RoPE, cross-attention to the cell conditioning vector at
every layer, SwiGLU feed-forward, and per-residue output heads: token logits, pLDDT scores,
instability scores, domain assignments.

Training: teacher-forced; inference: autoregressive nucleus sampling (top-p = 0.9).

## Discriminator Bank (AND-gated safety)

| Discriminator | Weight | What it detects |
|---------------|--------|-----------------|
| OncologyDiscriminator | 2.0 | Oncogenic probability, constitutive activity, hijack risk |
| StructuralDiscriminator | 1.5 | Aggregation propensity, domain pLDDT plausibility |
| ConstitutiveActivityDiscriminator | 2.0 | Always-on activity signatures |

Safety gate: `passes = (P_oncogenic < 0.15) AND (structural_valid) AND (NOT constitutive_active)`.

## Safety Scorer (Rule-Based Post-Filter)

Six deterministic axes (degron validity, ribozyme integrity, BH3 mimic quality, co-factor
specificity, processivity cap, cross-reactivity screen). Failing any critical axis rejects the
design unconditionally.

## Delivery Package

Every approved design includes a `DeliverySpecification` with three concentric rings of
specificity: delivery route → surface active targeting ligand → Domain A co-factor.

See `celery/delivery/delivery_spec.py` and `celery/delivery/lnp_designer.py` for cell-type
formulation tables. See `docs/xenotelomerase_spec.md` for domain-level design rules.
