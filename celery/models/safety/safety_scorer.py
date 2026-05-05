"""
Rule-based safety scoring for Xenotelomerase designs.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import torch

from celery.data.preprocessing.sequence_tokenizer import KNOWN_DEGRON_PATTERNS

logger = logging.getLogger(__name__)

BH3_HYDROPHOBIC = set("ILVMFW")

PROCESSIVITY_LIMITING_FEATURES = {
    "thumb_loop_disruption": r"[GGP]{3}",
    "weak_RNA_grip": r"[AG]{4}",
}

CELL_SPECIFIC_COFACTOR_MOTIFS = {
    "keratinocyte": {
        "cofactor_gene": "KRT14",
        "binding_motif": "EVVQLE",
        "structural_requirement": "alpha_helix",
    },
    "lung_epithelial": {
        "cofactor_gene": "NKX2-1",
        "binding_motif": "WFQNRR",
        "structural_requirement": "helix_turn_helix",
    },
    "fibroblast": {
        "cofactor_gene": "COL1A1",
        "binding_motif": "GPRGPQ",
        "structural_requirement": "triple_helix",
    },
    "hepatocyte": {
        "cofactor_gene": "HNF4A",
        "binding_motif": "PNRYL",
        "structural_requirement": "lxxll_motif",
    },
    "intestinal_epithelial": {
        "cofactor_gene": "EPCAM",
        "binding_motif": "GASDAS",
        "structural_requirement": "basolateral_adhesion_interface",
    },
    "hematopoietic_stem_cell": {
        "cofactor_gene": "CD34",
        "binding_motif": "EWQKLS",
        "structural_requirement": "membrane_proximal_loop",
    },
    "cardiomyocyte": {
        "cofactor_gene": "NKX2-5",
        "binding_motif": "RYRMFQ",
        "structural_requirement": "homeodomain_helix",
    },
    "neuron": {
        "cofactor_gene": "MAP2",
        "binding_motif": "KVQIIN",
        "structural_requirement": "microtubule_binding_repeat",
    },
    "astrocyte": {
        "cofactor_gene": "GFAP",
        "binding_motif": "LQNLTS",
        "structural_requirement": "coiled_coil_rod",
    },
    "endothelial": {
        "cofactor_gene": "PECAM1",
        "binding_motif": "WKATPS",
        "structural_requirement": "ig_like_domain",
    },
    "smooth_muscle": {
        "cofactor_gene": "ACTA2",
        "binding_motif": "RVAPEE",
        "structural_requirement": "actin_subdomain2",
    },
    "pancreatic_beta": {
        "cofactor_gene": "PDX1",
        "binding_motif": "RIRQME",
        "structural_requirement": "homeodomain_recognition_helix",
    },
    "renal_tubular": {
        "cofactor_gene": "AQP1",
        "binding_motif": "NPARSS",
        "structural_requirement": "extracellular_loop_c",
    },
}


@dataclass
class SafetyReport:
    degron_validity_score: float
    ribozyme_integrity_score: float
    bh3_mimic_score: float
    cofactor_specificity_score: float
    processivity_cap_score: float
    cross_reactivity_score: float
    degron_type_found: Optional[str]
    ribozyme_site_found: bool
    bh3_positions: list[int]
    cofactor_motif_found: bool
    processivity_violations: list[str]
    cross_reactive_partners: list[str]
    overall_safety_score: float
    passes_safety_gate: bool
    warnings: list[str] = field(default_factory=list)
    critical_failures: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


class DegronValidator:
    def validate(
        self,
        sequence: str,
        domain_b_start: int,
        domain_b_end: int,
        instability_scores: Optional[torch.Tensor] = None,
    ) -> tuple[float, Optional[str]]:
        domain_b_seq = sequence[domain_b_start:domain_b_end]
        found_degrons: list[tuple[str, int]] = []
        for degron_name, pattern in KNOWN_DEGRON_PATTERNS.items():
            matches = list(re.finditer(pattern, domain_b_seq))
            if matches:
                found_degrons.append((degron_name, matches[0].start() + domain_b_start))

        # Fallback: IDP-like E/S/K/G/D/P/Q enrichment can represent an emergent
        # degradation signal even before the generator learns canonical motifs.
        if not found_degrons and instability_scores is not None:
            idp_aa = set("ESKGDPQ")
            idp_support_aa = idp_aa | set("ARTN")
            idp_fraction = sum(1 for aa in domain_b_seq if aa in idp_aa) / max(
                len(domain_b_seq), 1
            )
            idp_support_fraction = sum(
                1 for aa in domain_b_seq if aa in idp_support_aa
            ) / max(len(domain_b_seq), 1)
            instability_window = instability_scores[domain_b_start:domain_b_end]
            model_instability = (
                instability_window.mean().item() if instability_window.numel() else 0.0
            )
            composition_instability = min(
                1.0,
                (0.50 * idp_fraction) + (0.50 * idp_support_fraction) + 0.20,
            )
            avg_instability = max(model_instability, composition_instability)
            compositionally_disordered = idp_fraction > 0.50 or (
                idp_fraction > 0.25 and idp_support_fraction > 0.55
            )
            if compositionally_disordered and avg_instability > 0.60:
                return 0.35, "IDP_COMPOSITIONAL"

        if not found_degrons:
            logger.warning("No known degron pattern found in Domain B sequence.")
            return 0.0, None
        best_degron, best_pos = found_degrons[0]
        score = 0.6
        if instability_scores is not None and best_pos + 8 <= len(instability_scores):
            degron_instability = instability_scores[best_pos : best_pos + 8].mean().item()
            if degron_instability > 0.7:
                score += 0.2
            elif degron_instability < 0.3:
                score -= 0.2
        if best_degron == "PEST":
            score += 0.2
        return min(1.0, max(0.0, score)), best_degron


class RibozymeIntegrityChecker:
    HDV_CORE = "GGCCGGCATGGTCCCAGCCT"
    HDV_VARIANT_CORES = (
        "GGCCGGCATGGTCCCAGCCT",
        "GGCCAGCATGGTCCCAGCCT",
        "GGCCGGCATAGTCCCAGCCT",
    )
    HH_CORE = "CUGAUGAG"

    def check(self, rna_sequence: str) -> tuple[float, bool]:
        raw_upper = rna_sequence.upper()
        # DNA-style HDV cores must be matched before T to U substitution.
        if any(core in raw_upper for core in self.HDV_VARIANT_CORES):
            return 0.9, True
        rna_upper = raw_upper.replace("T", "U")
        if any(core.replace("T", "U") in rna_upper for core in self.HDV_VARIANT_CORES):
            return 0.9, True
        if self.HH_CORE in rna_upper:
            return 0.8, True
        for hdv_dna in self.HDV_VARIANT_CORES:
            for i in range(len(hdv_dna) - 8):
                kmer = hdv_dna[i : i + 8]
                if kmer in rna_upper or kmer in raw_upper:
                    return 0.4, False
        return 0.0, False


class BH3MimicValidator:
    MIN_BH3_LENGTH = 8
    MAX_BH3_LENGTH = 15

    def validate(
        self,
        sequence: str,
        domain_d_start: int,
        domain_d_end: int,
        plddt_scores: Optional[torch.Tensor] = None,
    ) -> tuple[float, list[int]]:
        domain_d_seq = sequence[domain_d_start:domain_d_end]
        bh3_positions: list[int] = []
        best_score = 0.0
        for start in range(len(domain_d_seq) - self.MIN_BH3_LENGTH + 1):
            for length in range(self.MIN_BH3_LENGTH, self.MAX_BH3_LENGTH + 1):
                end = start + length
                if end > len(domain_d_seq):
                    break
                window = domain_d_seq[start:end]
                score = self._score_bh3_window(window)
                if score > best_score:
                    best_score = score
                    bh3_positions = [domain_d_start + start + i for i in range(length)]
        if plddt_scores is not None and bh3_positions:
            lo, hi = bh3_positions[0], bh3_positions[-1]
            if hi < len(plddt_scores):
                bh3_plddt = plddt_scores[lo : hi + 1].mean().item()
                if 40 < bh3_plddt < 75:
                    best_score = min(1.0, best_score + 0.15)
        return best_score, bh3_positions

    def _score_bh3_window(self, window: str) -> float:
        if len(window) < self.MIN_BH3_LENGTH:
            return 0.0
        score = 0.0
        if window[0] in BH3_HYDROPHOBIC:
            score += 0.25
        if len(window) > 4 and window[4] == "D":
            score += 0.25
        if len(window) > 7 and window[7] in BH3_HYDROPHOBIC:
            score += 0.25
        hydrophobic_count = sum(1 for aa in window if aa in BH3_HYDROPHOBIC)
        if 0.3 < hydrophobic_count / len(window) < 0.6:
            score += 0.25
        return score


class SafetyScorer:
    MIN_SCORES = {
        "degron_validity": 0.5,
        "ribozyme_integrity": 0.7,
        "bh3_mimic": 0.5,
        "cofactor_specificity": 0.6,
        "processivity_cap": 0.5,
    }

    def __init__(self, cell_type: str = "generic") -> None:
        self.cell_type = cell_type
        self.degron_validator = DegronValidator()
        self.ribozyme_checker = RibozymeIntegrityChecker()
        self.bh3_validator = BH3MimicValidator()

    def evaluate(
        self,
        protein_sequence: str,
        rna_sequence: str,
        domain_boundaries: dict[str, tuple[int, int]],
        plddt_scores: Optional[torch.Tensor] = None,
        instability_scores: Optional[torch.Tensor] = None,
    ) -> SafetyReport:
        warnings: list[str] = []
        critical_failures: list[str] = []
        recommendations: list[str] = []

        domain_b = domain_boundaries.get("B", (100, 250))
        degron_score, degron_type = self.degron_validator.validate(
            protein_sequence, domain_b[0], domain_b[1], instability_scores
        )
        if degron_score < self.MIN_SCORES["degron_validity"]:
            critical_failures.append(
                f"Degron validity FAILED (score={degron_score:.2f}). "
                "Domain B may not trigger proteasomal degradation under oncogenic conditions."
            )

        ribozyme_score, ribozyme_found = self.ribozyme_checker.check(rna_sequence)
        if ribozyme_score < self.MIN_SCORES["ribozyme_integrity"]:
            critical_failures.append(
                "Ribozyme self-cleavage site NOT FOUND in xTR sequence. "
                "The RNA template will not self-inactivate."
            )

        domain_d = domain_boundaries.get("D", (550, 630))
        bh3_score, bh3_positions = self.bh3_validator.validate(
            protein_sequence, domain_d[0], domain_d[1], plddt_scores
        )
        if bh3_score < self.MIN_SCORES["bh3_mimic"]:
            warnings.append(
                f"BH3 mimic may be weak (score={bh3_score:.2f}). "
                "Apoptotic fail-safe may not trigger reliably."
            )

        cofactor_info = CELL_SPECIFIC_COFACTOR_MOTIFS.get(self.cell_type, {})
        cofactor_motif = cofactor_info.get("binding_motif", "")
        cofactor_found = bool(cofactor_motif) and cofactor_motif in protein_sequence
        cofactor_score = 1.0 if cofactor_found else 0.0
        if not cofactor_found and self.cell_type != "generic":
            critical_failures.append(
                f"Cell-specific co-factor binding motif for {self.cell_type} NOT FOUND. "
                f"Expected motif: {cofactor_motif}. Design will not be cell-type restricted."
            )

        domain_a = domain_boundaries.get("A", (0, 300))
        domain_a_seq = protein_sequence[domain_a[0] : domain_a[1]]
        processivity_violations: list[str] = []
        has_thumb_disruption = bool(
            re.search(PROCESSIVITY_LIMITING_FEATURES["thumb_loop_disruption"], domain_a_seq)
        )
        if not has_thumb_disruption:
            processivity_violations.append("No thumb-loop disruption found in Domain A")
        if "GTSGKR" in domain_a_seq:
            processivity_violations.append("GTSGKR motif found — native processivity element present.")
            critical_failures.append("Domain A processivity cap may be insufficient.")
        processivity_score = max(0.0, 1.0 - (len(processivity_violations) * 0.3))

        cross_reactive_partners: list[str] = []
        if re.search(r"L[A-Z]{2}LL", protein_sequence.upper()):
            cross_reactive_partners.append("LxxLL nuclear receptor interaction motif")
        cross_reactivity_score = 1.0 - min(1.0, len(cross_reactive_partners) * 0.3)

        # Hard-gate axes remain strict pass/fail, but they no longer zero out
        # the ranking score when a single hard axis fails.
        soft_scores = {
            "bh3": (bh3_score, 0.25),
            "processivity": (processivity_score, 0.20),
            "cross_reactivity": (cross_reactivity_score, 0.10),
        }
        hard_scores = {
            "degron": degron_score,
            "ribozyme": ribozyme_score,
            "cofactor": cofactor_score,
        }

        soft_product = 1.0
        soft_weight_sum = sum(weight for _, weight in soft_scores.values())
        for score, weight in soft_scores.values():
            soft_product *= float(score) ** (weight / soft_weight_sum)
        hard_avg = sum(float(score) for score in hard_scores.values()) / len(hard_scores)
        overall_score = float(0.60 * hard_avg + 0.40 * soft_product)

        passes_gate = (
            len(critical_failures) == 0
            and degron_score >= self.MIN_SCORES["degron_validity"]
            and ribozyme_score >= self.MIN_SCORES["ribozyme_integrity"]
            and cofactor_score >= self.MIN_SCORES["cofactor_specificity"]
            and bh3_score >= self.MIN_SCORES["bh3_mimic"]
            and processivity_score >= self.MIN_SCORES["processivity_cap"]
        )
        if not passes_gate:
            recommendations.append("Regenerate this design — critical safety failures detected.")
        elif overall_score < 0.75:
            recommendations.append("Design passes minimum safety threshold but has room for improvement.")
        else:
            recommendations.append("Design passes all safety checks. Proceed to structural validation.")

        return SafetyReport(
            degron_validity_score=degron_score,
            ribozyme_integrity_score=ribozyme_score,
            bh3_mimic_score=bh3_score,
            cofactor_specificity_score=cofactor_score,
            processivity_cap_score=processivity_score,
            cross_reactivity_score=cross_reactivity_score,
            degron_type_found=degron_type,
            ribozyme_site_found=ribozyme_found,
            bh3_positions=bh3_positions,
            cofactor_motif_found=cofactor_found,
            processivity_violations=processivity_violations,
            cross_reactive_partners=cross_reactive_partners,
            overall_safety_score=overall_score,
            passes_safety_gate=passes_gate,
            warnings=warnings,
            critical_failures=critical_failures,
            recommendations=recommendations,
        )
