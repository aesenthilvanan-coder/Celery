# Inference Guide

## Quick Start

### CLI

```bash
celery design \
  --cell-type keratinocyte \
  --scrna-data data/keratinocyte_atlas.h5ad \
  --checkpoint checkpoints/best_model.pt \
  --n-candidates 64 \
  --output results/
```

### Python API

```python
from celery.models.xeno_architect import XenoArchitect
from celery.inference.design_engine import DesignEngine

model = XenoArchitect()
engine = DesignEngine(model, checkpoint_path="checkpoints/best_model.pt")

packages = engine.design(
    cell_type="keratinocyte",
    conditioning_data={"oncogenic_score": torch.tensor([0.05])},
    n_candidates=32,
    temperature=0.8,
    top_p=0.9,
    min_safety_score=0.70,
    max_oncogenic_probability=0.15,
)
```

### HTTP API

```bash
uvicorn api.app:app --reload
curl -X POST http://localhost:8000/design \
  -H "Content-Type: application/json" \
  -d '{"cell_type": "keratinocyte", "n_candidates": 32}'
```

## Design Pipeline

1. **Build conditioning vector** from scRNA/proteomics data or defaults
2. **Batch-generate** `n_candidates` sequences with nucleus sampling
3. **Discriminator bank screen** — reject sequences failing any gate
4. **Safety scorer** — apply six deterministic axes to passing sequences
5. **Rank and return** packages sorted by safety score

If no candidates pass: increase `n_candidates`, verify scRNA data quality, or check cell-type
conditioning.

## Output: XenotelomeraseDesignPackage

Each approved design package contains:
- `full_protein_sequence` — complete amino acid sequence (Domains A+B+C+D)
- `domain_a/b/c/d_sequence` — individual domain sequences
- `domain_boundaries` — `{'A': (0, 300), 'B': (300, 450), ...}`
- `xtr_sequence` — full xTR RNA with modification annotations
- `plddt_scores` — per-residue structural confidence predictions
- `safety_report` — `SafetyReport` dataclass with all axis scores
- `oncogenic_probability` — from discriminator bank
- `oncogenic_risk_tier` — `"LOW"` | `"MEDIUM"` | `"HIGH"`
- `predicted_telomere_extension_bp` — functional prediction
- `predicted_activity_window_hours` — ribozyme cleavage window estimate
- `recommended_delivery_vehicle` — `"LNP"` | `"AAV9_saRNA"` | etc.
- `lnp_formulation` — complete lipid composition dict

## Sampling Parameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `temperature` | 0.8 | Lower = more conservative, less diverse |
| `top_p` | 0.9 | Nucleus sampling threshold |
| `n_candidates` | 32 | More = better chance of passing all gates |
| `min_safety_score` | 0.70 | Minimum composite safety gate |
| `max_oncogenic_probability` | 0.15 | Maximum allowed oncogenic probability |

## Evaluate an Existing Sequence

```bash
celery evaluate \
  --sequence MKVLSGGPGGP... \
  --cell-type keratinocyte
```

Prints a safety report with per-axis scores and verdict (PASS/FAIL/REVIEW).

## Supported Cell Types

`keratinocyte`, `lung_epithelial`, `fibroblast`, `hepatocyte`, `cardiomyocyte`,
`neuron`, `astrocyte`, `endothelial`, `smooth_muscle`, `intestinal_epithelial`,
`pancreatic_beta`, `renal_tubular`, `hematopoietic_stem_cell`, `generic`
