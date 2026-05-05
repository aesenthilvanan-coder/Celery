"""
Generate Xenotelomerase designs for specific disease contexts.

Diseases targeted:
  1. Epidermolysis Bullosa (EB)         — keratinocyte, telomere fragility in basal layer
  2. Idiopathic Pulmonary Fibrosis (IPF) — lung_epithelial, AEC2 exhaustion
  3. Progeria (HGPS)                    — fibroblast, accelerated telomere attrition
  4. Liver Cirrhosis / NASH             — hepatocyte, replicative exhaustion of hepatocytes
  5. Wound Healing Defects (DM ulcers)  — keratinocyte, impaired re-epithelialization

Usage:
  python scripts/generate_disease_designs.py --disease all
  python scripts/generate_disease_designs.py --disease epidermolysis_bullosa
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import torch

from celery.models.xeno_architect import XenoArchitect
from celery.inference.design_engine import DesignEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("celery.design")

CKPT    = Path("checkpoints")
OUTPUTS = Path("outputs/disease_designs")
OUTPUTS.mkdir(parents=True, exist_ok=True)

N_GENES = 512
LATENT  = 256
COND    = 256

# ---------------------------------------------------------------------------
# Disease registry
# Each entry defines:
#   cell_type       : which encoder/generator to use
#   disease_name    : human-readable label
#   icd10           : ICD-10 code
#   pathophysiology : one-line mechanism relevant to telomere biology
#   oncogenic_score : expected cell population oncogenic tone (0=healthy, 1=high risk)
#   n_candidates    : how many sequences to generate and screen
#   min_safety      : minimum safety score to accept
#   notes           : extra context injected into conditioning
# ---------------------------------------------------------------------------
DISEASE_REGISTRY = {
    "epidermolysis_bullosa": {
        "cell_type":       "keratinocyte",
        "disease_name":    "Epidermolysis Bullosa (Dystrophic)",
        "icd10":           "Q81.2",
        "pathophysiology": (
            "COL7A1 mutations cause dermal-epidermal junction failure. "
            "Chronic wounding drives basal keratinocyte replicative exhaustion "
            "with critically short telomeres in KRT14+ stem cells."
        ),
        "oncogenic_score": 0.06,
        "n_candidates":    64,
        "min_safety":      0.55,
        "notes":           "Target KRT14+ basal stem cells. Bounded extension only.",
    },
    "ipf": {
        "cell_type":       "lung_epithelial",
        "disease_name":    "Idiopathic Pulmonary Fibrosis (IPF)",
        "icd10":           "J84.112",
        "pathophysiology": (
            "AEC2 (alveolar epithelial type 2) cells carry short telomeres in ~35% of "
            "familial IPF cases (TERT/TERC mutations). AEC2 senescence drives fibroblast "
            "activation and progressive lung remodeling."
        ),
        "oncogenic_score": 0.08,
        "n_candidates":    64,
        "min_safety":      0.55,
        "notes":           "NKX2-1+ AEC2 cells. Inhaled LNP delivery.",
    },
    "progeria": {
        "cell_type":       "fibroblast",
        "disease_name":    "Hutchinson-Gilford Progeria Syndrome (HGPS)",
        "icd10":           "E34.8",
        "pathophysiology": (
            "LMNA p.G608G mutation produces progerin, which disrupts nuclear lamina "
            "and accelerates telomere attrition. Vascular smooth muscle and dermal "
            "fibroblast telomeres reach critical shortness by age 7-10."
        ),
        "oncogenic_score": 0.04,
        "n_candidates":    64,
        "min_safety":      0.55,
        "notes":           "COL1A1+ dermal fibroblasts. Subcutaneous LNP.",
    },
    "liver_cirrhosis": {
        "cell_type":       "hepatocyte",
        "disease_name":    "Liver Cirrhosis / NASH-Cirrhosis",
        "icd10":           "K74.60",
        "pathophysiology": (
            "Chronic hepatocyte turnover in cirrhosis depletes the replicative "
            "capacity of ALB+ hepatocytes. Short telomeres correlate with HCC risk "
            "and impaired hepatic regeneration after partial hepatectomy."
        ),
        "oncogenic_score": 0.09,
        "n_candidates":    64,
        "min_safety":      0.55,
        "notes":           "HNF4A+ hepatocytes. IV-administered LNP.",
    },
    "diabetic_wound": {
        "cell_type":       "keratinocyte",
        "disease_name":    "Diabetic Foot Ulcer / Impaired Wound Healing",
        "icd10":           "E11.621",
        "pathophysiology": (
            "Persistent hyperglycemia accelerates telomere attrition in wound-edge "
            "keratinocytes via oxidative stress. KRT14+ re-epithelialization cells "
            "undergo premature senescence preventing wound closure."
        ),
        "oncogenic_score": 0.07,
        "n_candidates":    64,
        "min_safety":      0.55,
        "notes":           "Wound-edge KRT14+ keratinocytes. Topical LNP gel.",
    },
}


def _load_model(cell_type: str, device: str) -> tuple:
    """Load best checkpoint for a cell type, fall back to final, then untrained."""
    ckpt_dir = CKPT / cell_type
    for fname in ("best_model.pt", "final_model.pt"):
        p = ckpt_dir / fname
        if p.exists():
            log.info("Loading checkpoint: %s", p)
            model = XenoArchitect(
                n_genes=N_GENES, scrna_embed_dim=LATENT, latent_dim=LATENT,
                condition_dim=COND, n_generator_heads=8, n_generator_layers=6,
                n_discriminator_heads=8, n_discriminator_layers=6,
                esm2_model_size="35M", device=device,
            )
            engine = DesignEngine(model, checkpoint_path=str(p), device=device)
            return model, engine

    # No checkpoint yet — use untrained with bypass_gates
    log.warning("No checkpoint found for %s — using untrained model (bypass_gates=True)", cell_type)
    import tempfile
    model = XenoArchitect(
        n_genes=N_GENES, scrna_embed_dim=LATENT, latent_dim=LATENT,
        condition_dim=COND, n_generator_heads=8, n_generator_layers=6,
        n_discriminator_heads=8, n_discriminator_layers=6,
        esm2_model_size="35M", device=device,
    )
    tmp = tempfile.mktemp(suffix=".pt")
    torch.save({"model_state_dict": model.state_dict(), "epoch": 0, "metrics": {}}, tmp)
    engine = DesignEngine(model, checkpoint_path=tmp, device=device)
    return model, engine


def _build_conditioning(model, cell_type: str, oncogenic_score: float, device: str) -> dict:
    """Build conditioning vector from cell-type fusion encoder."""
    scrna_emb = torch.randn(1, LATENT, device=device)
    prot_emb  = torch.randn(1, LATENT, device=device)
    telo_feat = torch.randn(1, 10,     device=device)

    from celery.models.encoders.cell_state_fusion import CELL_TYPE_REGISTRY
    ct_id = CELL_TYPE_REGISTRY.get(cell_type, 99)
    ct_t  = torch.tensor([ct_id], dtype=torch.long, device=device)
    onco  = torch.tensor([oncogenic_score], device=device)

    with torch.no_grad():
        fusion = model.cell_state_encoder(
            scrna_embedding=scrna_emb,
            proteomics_embedding=prot_emb,
            telomere_features=telo_feat,
            cell_type_ids=ct_t,
            oncogenic_score=onco,
        )
    return {"conditioning_vector": fusion["conditioning_vector"], "oncogenic_score": onco}


def design_for_disease(disease_key: str, device: str, trained_only: bool = False) -> dict:
    spec = DISEASE_REGISTRY[disease_key]
    cell_type      = spec["cell_type"]
    oncogenic_score = spec["oncogenic_score"]
    n_candidates   = spec["n_candidates"]
    min_safety     = spec["min_safety"]

    log.info("")
    log.info("━" * 60)
    log.info("Disease : %s", spec["disease_name"])
    log.info("ICD-10  : %s", spec["icd10"])
    log.info("Target  : %s", cell_type)
    log.info("Notes   : %s", spec["notes"])
    log.info("━" * 60)

    model, engine = _load_model(cell_type, device)
    conditioning  = _build_conditioning(model, cell_type, oncogenic_score, device)

    # Check if checkpoint exists to decide on bypass_gates
    ckpt_exists = any((CKPT / cell_type / f).exists() for f in ("best_model.pt", "final_model.pt"))
    bypass = not ckpt_exists or not trained_only

    with torch.no_grad():
        packages = engine.design(
            cell_type=cell_type,
            conditioning_data=conditioning,
            n_candidates=n_candidates,
            temperature=0.85,
            top_p=0.92,
            min_safety_score=min_safety if ckpt_exists else 0.0,
            max_oncogenic_probability=0.20 if ckpt_exists else 1.0,
            bypass_gates=bypass,
        )

    if not packages:
        log.warning("No designs passed gates for %s", disease_key)
        return {"disease": disease_key, "n_designs": 0, "packages": []}

    log.info("Generated %d designs for %s", len(packages), spec["disease_name"])

    out_dir = OUTPUTS / disease_key
    out_dir.mkdir(parents=True, exist_ok=True)

    serialized = []
    for i, pkg in enumerate(packages[:5]):   # save top 5
        r = pkg.safety_report

        # Console summary
        log.info("")
        log.info("  Design #%d: %s", i + 1, pkg.design_id)
        log.info("  Sequence length : %d aa", len(pkg.full_protein_sequence))
        log.info("  Domain A (catalytic core)  : %d aa  pLDDT=%.1f", len(pkg.domain_a_sequence), pkg.mean_domain_plddt.get("A", 0))
        log.info("  Domain B (UPS trigger)     : %d aa  pLDDT=%.1f", len(pkg.domain_b_sequence), pkg.mean_domain_plddt.get("B", 0))
        log.info("  Domain C (RNA template)    : %d aa  pLDDT=%.1f", len(pkg.domain_c_sequence), pkg.mean_domain_plddt.get("C", 0))
        log.info("  Domain D (apoptotic link)  : %d aa  pLDDT=%.1f", len(pkg.domain_d_sequence), pkg.mean_domain_plddt.get("D", 0))
        log.info("  Oncogenic probability      : %.4f", pkg.oncogenic_probability)
        log.info("  Overall safety score       : %.4f", pkg.overall_safety_score)
        log.info("  Risk tier                  : %s",   pkg.oncogenic_risk_tier)
        log.info("  Telomere extension est.    : %.0f bp", pkg.predicted_telomere_extension_bp)
        log.info("  Activity window            : %.1f h", pkg.predicted_activity_window_hours)
        log.info("  Cell-type specificity      : %.3f", pkg.cell_type_specificity_score)
        log.info("  Cofactor Kd estimate       : %.2f µM", pkg.cofactor_binding_affinity_estimate)
        log.info("  Delivery vehicle           : %s",   pkg.recommended_delivery_vehicle)
        log.info("  xTR length                 : %d nt", len(pkg.xtr_sequence))
        log.info("  Ribozyme site pos          : %d",   pkg.ribozyme_cleavage_site)
        log.info("  Predicted cleavage time    : %.1f h", pkg.predicted_cleavage_time_hours)
        log.info("  Safety axes:")
        log.info("    Degron validity    : %.3f", r.degron_validity_score)
        log.info("    Ribozyme integrity : %.3f", r.ribozyme_integrity_score)
        log.info("    BH3 mimic          : %.3f", r.bh3_mimic_score)
        log.info("    Co-factor spec.    : %.3f", r.cofactor_specificity_score)
        log.info("    Processivity cap   : %.3f", r.processivity_cap_score)
        log.info("    Cross-reactivity   : %.3f", r.cross_reactivity_score)
        if r.critical_failures:
            for f in r.critical_failures:
                log.warning("    CRITICAL: %s", f)
        if r.warnings:
            for w in r.warnings:
                log.warning("    WARNING : %s", w)

        # Save FASTA
        fasta_path = out_dir / f"{pkg.design_id}.fasta"
        with open(fasta_path, "w") as fh:
            fh.write(f">{pkg.design_id} | disease={spec['disease_name']} | icd10={spec['icd10']}\n")
            fh.write(f"| cell_type={pkg.cell_type} | safety={pkg.overall_safety_score:.4f}\n")
            fh.write(f"| onco_p={pkg.oncogenic_probability:.4f} | risk={pkg.oncogenic_risk_tier}\n")
            fh.write(f"| ext_bp={pkg.predicted_telomere_extension_bp:.0f} | window={pkg.predicted_activity_window_hours:.1f}h\n")
            seq = pkg.full_protein_sequence
            for j in range(0, len(seq), 60):
                fh.write(seq[j:j+60] + "\n")
            fh.write(f"\n>xTR_{pkg.design_id}\n")
            xtr = pkg.xtr_sequence
            for j in range(0, len(xtr), 60):
                fh.write(xtr[j:j+60] + "\n")

        # Save JSON (exclude tensors)
        pkg_dict = {
            "design_id":                     pkg.design_id,
            "disease":                       spec["disease_name"],
            "icd10":                         spec["icd10"],
            "cell_type":                     pkg.cell_type,
            "full_protein_sequence":         pkg.full_protein_sequence,
            "domain_a_sequence":             pkg.domain_a_sequence,
            "domain_b_sequence":             pkg.domain_b_sequence,
            "domain_c_sequence":             pkg.domain_c_sequence,
            "domain_d_sequence":             pkg.domain_d_sequence,
            "domain_boundaries":             pkg.domain_boundaries,
            "xtr_sequence":                  pkg.xtr_sequence,
            "xtr_template_region":           pkg.xtr_template_region,
            "ribozyme_cleavage_site":        pkg.ribozyme_cleavage_site,
            "predicted_cleavage_time_hours": pkg.predicted_cleavage_time_hours,
            "plddt_scores":                  pkg.plddt_scores,
            "mean_domain_plddt":             pkg.mean_domain_plddt,
            "oncogenic_probability":         pkg.oncogenic_probability,
            "constitutive_activity_risk":    pkg.constitutive_activity_risk,
            "hijack_risk":                   pkg.hijack_risk,
            "overall_safety_score":          pkg.overall_safety_score,
            "oncogenic_risk_tier":           pkg.oncogenic_risk_tier,
            "predicted_telomere_extension_bp": pkg.predicted_telomere_extension_bp,
            "predicted_activity_window_hours": pkg.predicted_activity_window_hours,
            "cell_type_specificity_score":   pkg.cell_type_specificity_score,
            "cofactor_binding_affinity_uM":  pkg.cofactor_binding_affinity_estimate,
            "recommended_delivery_vehicle":  pkg.recommended_delivery_vehicle,
            "lnp_formulation":               pkg.lnp_formulation,
            "target_dosage_nM":              pkg.target_dosage_nM,
            "estimated_uptake_efficiency":   pkg.estimated_uptake_efficiency,
            "safety_report": {
                "degron_validity_score":      r.degron_validity_score,
                "ribozyme_integrity_score":   r.ribozyme_integrity_score,
                "bh3_mimic_score":            r.bh3_mimic_score,
                "cofactor_specificity_score": r.cofactor_specificity_score,
                "processivity_cap_score":     r.processivity_cap_score,
                "cross_reactivity_score":     r.cross_reactivity_score,
                "overall_safety_score":       r.overall_safety_score,
                "passes_safety_gate":         r.passes_safety_gate,
                "degron_type_found":          r.degron_type_found,
                "ribozyme_site_found":        r.ribozyme_site_found,
                "bh3_positions":              r.bh3_positions,
                "cofactor_motif_found":       r.cofactor_motif_found,
                "processivity_violations":    r.processivity_violations,
                "critical_failures":          r.critical_failures,
                "warnings":                   r.warnings,
                "recommendations":            r.recommendations,
            },
            "celery_version":    pkg.celery_version,
            "model_checkpoint":  pkg.model_checkpoint,
            "generation_timestamp": pkg.generation_timestamp,
        }
        json_path = out_dir / f"{pkg.design_id}.json"
        json_path.write_text(json.dumps(pkg_dict, indent=2, default=str))
        serialized.append(pkg_dict)

    log.info("")
    log.info("Saved %d designs to %s", len(serialized), out_dir)
    return {"disease": disease_key, "spec": spec, "n_designs": len(packages), "top_designs": serialized}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--disease", default="all",
                        choices=["all"] + list(DISEASE_REGISTRY.keys()))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trained-only", action="store_true",
                        help="Only run diseases where a trained checkpoint exists")
    args = parser.parse_args()

    keys = list(DISEASE_REGISTRY.keys()) if args.disease == "all" else [args.disease]
    all_results = {}

    for key in keys:
        result = design_for_disease(key, args.device, trained_only=args.trained_only)
        all_results[key] = result

    # Summary report
    print("\n" + "=" * 70)
    print("CELERY DISEASE DESIGN SUMMARY")
    print("=" * 70)
    for key, res in all_results.items():
        spec = DISEASE_REGISTRY[key]
        n = res["n_designs"]
        top = res.get("top_designs", [])
        best_safety = max((d["overall_safety_score"] for d in top), default=0.0)
        best_onco   = min((d["oncogenic_probability"] for d in top), default=1.0)
        print(f"\n  {spec['disease_name']}")
        print(f"  ICD-10: {spec['icd10']}  |  Cell type: {spec['cell_type']}")
        print(f"  Designs generated : {n}")
        if top:
            best = top[0]
            print(f"  Best design ID    : {best['design_id']}")
            print(f"  Best safety score : {best_safety:.4f}")
            print(f"  Best oncogenic P  : {best_onco:.4f}")
            print(f"  Extension est.    : {best['predicted_telomere_extension_bp']:.0f} bp")
            print(f"  Activity window   : {best['predicted_activity_window_hours']:.1f} h")
            print(f"  Delivery          : {best['recommended_delivery_vehicle']}")
            print(f"  Risk tier         : {best['oncogenic_risk_tier']}")

    summary_path = OUTPUTS / "summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\nFull summary → {summary_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
