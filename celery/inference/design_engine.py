"""
Design Engine — inference orchestrator for Celery.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn.functional as F

from celery.delivery.delivery_spec import delivery_spec_for_cell_type
from celery.evaluation.inline_reporter import print_candidate_report
from celery.data.loaders.scrna_loader import ScRNALoader
from celery.data.preprocessing.sequence_tokenizer import ProteinTokenizer, RNATokenizer
from celery.models.encoders.cell_state_fusion import CELL_TYPE_REGISTRY
from celery.models.generator.domain_weaver import build_oncogenic_sensor_conditioning
from celery.models.safety.safety_scorer import CELL_SPECIFIC_COFACTOR_MOTIFS, SafetyReport, SafetyScorer
from celery.utils.config_utils import load_yaml

if TYPE_CHECKING:
    from celery.models.xeno_architect import XenoArchitect

logger = logging.getLogger(__name__)

XTR_CLEAVAGE_WINDOWS = {
    # (min_hours, max_hours, ribozyme_variant)
    "keratinocyte": (4, 8, "HDV_standard"),
    "lung_epithelial": (4, 8, "HDV_standard"),
    "hepatocyte": (6, 12, "HDV_standard"),
    "fibroblast": (6, 12, "HDV_standard"),
    "hematopoietic_stem_cell": (12, 24, "HDV_slow"),
    "intestinal_epithelial": (2, 4, "HDV_fast"),
    "cardiomyocyte": (8, 16, "HDV_slow"),
    "neuron": (12, 24, "HDV_slow"),
    "astrocyte": (12, 24, "HDV_slow"),
    "pancreatic_beta": (6, 12, "HDV_standard"),
    "renal_tubular": (6, 12, "HDV_standard"),
    "generic": (6, 12, "HDV_standard"),
}

# Ribozyme variant sequences.
# HDV_slow: Mg2+-chelating stem mutations slow kcat.
# HDV_fast: G8A active-site mutation accelerates cleavage.
RIBOZYME_VARIANTS = {
    "HDV_standard": "GGCCGGCATGGTCCCAGCCTCCTCGCTGGCGCCGGCTGGGCAACATGC",
    "HDV_slow": "GGCCAGCATGGTCCCAGCCTCCTCGCTGGCGCCAGCTGGGCAACATGC",
    "HDV_fast": "GGCCGGCATAGTCCCAGCCTCCTCGCTGGCGCCGGCTGGGCAACATAC",
}


def _align_1d(values: torch.Tensor, length: int) -> torch.Tensor:
    """Resize a 1D tensor to `length` (linear interpolation)."""
    if values.numel() == length:
        return values
    if length <= 0:
        return values
    v = values.flatten().float()
    if v.numel() == 0:
        return torch.zeros(length, device=values.device, dtype=values.dtype)
    if v.numel() == 1:
        return v.expand(length).to(values.dtype)
    x = F.interpolate(v.view(1, 1, -1), size=length, mode="linear", align_corners=False).view(-1)
    return x.to(values.dtype)


def _mean_interval(values: torch.Tensor, bounds: tuple[int, int]) -> float:
    window = values[bounds[0] : bounds[1]]
    if window.numel() == 0:
        return 0.0
    return float(window.mean().item())


def _slice_disc_output(value: Any, batch_idx: int) -> Any:
    if torch.is_tensor(value):
        if value.dim() > 0 and value.shape[0] > batch_idx:
            return value[batch_idx]
        return value
    if isinstance(value, dict):
        return {key: _slice_disc_output(item, batch_idx) for key, item in value.items()}
    return value


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass
class XenotelomeraseDesignPackage:
    design_id: str
    cell_type: str
    generation_timestamp: str
    full_protein_sequence: str
    domain_a_sequence: str
    domain_b_sequence: str
    domain_c_sequence: str
    domain_d_sequence: str
    domain_boundaries: dict[str, tuple[int, int]]
    xtr_sequence: str
    xtr_template_region: str
    ribozyme_cleavage_site: int
    predicted_cleavage_time_hours: float
    xtr_ribozyme_variant: str
    plddt_scores: list[float]
    mean_domain_plddt: dict[str, float]
    predicted_secondary_structure: str
    safety_report: SafetyReport
    oncogenic_probability: float
    constitutive_activity_risk: float
    hijack_risk: float
    overall_safety_score: float
    oncogenic_risk_tier: str
    predicted_telomere_extension_bp: float
    predicted_activity_window_hours: float
    cell_type_specificity_score: float
    cofactor_binding_affinity_estimate: float
    recommended_delivery_vehicle: str
    lnp_formulation: Optional[dict]
    target_dosage_nM: float
    estimated_uptake_efficiency: float
    celery_version: str
    model_checkpoint: str
    n_candidates_evaluated: int
    n_candidates_passed: int
    warnings: list[str] = field(default_factory=list)
    delivery_context: dict[str, object] = field(default_factory=dict)


class DesignEngine:
    def __init__(
        self,
        model: XenoArchitect,
        checkpoint_path: str,
        device: Optional[str] = None,
    ) -> None:
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.protein_tokenizer = ProteinTokenizer()
        self.rna_tokenizer = RNATokenizer()
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint is required for inference but was not found: {ckpt_path}"
            )
        try:
            checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(ckpt_path, map_location=self.device)
        missing, unexpected = self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=False,
        )
        if missing:
            logger.warning("Checkpoint missing %s newly initialized parameter(s): %s", len(missing), missing)
        if unexpected:
            logger.warning("Checkpoint contained %s unused parameter(s): %s", len(unexpected), unexpected)
        self.model_checkpoint = str(ckpt_path)
        logger.info("Loaded model checkpoint: %s", ckpt_path)
        self.model.eval()

    @torch.no_grad()
    def design(
        self,
        cell_type: str,
        conditioning_data: dict,
        n_candidates: int = 32,
        temperature: float = 0.8,
        top_p: float = 0.9,
        min_safety_score: float = 0.7,
        max_oncogenic_probability: float = 0.15,
        verbose: bool = False,
        bypass_gates: bool = False,
    ) -> list[XenotelomeraseDesignPackage]:
        """Design Xenotelomerase candidates for a given cell type.

        Parameters
        ----------
        bypass_gates:
            If True, skip discriminator + rule-based safety gating and return
            ALL generated candidates ranked by composite score.  Intended for
            development / pre-training inspection only.  Should NEVER be set
            True in a production or research-release context.
        """
        logger.info("Designing for %s with %s candidates", cell_type, n_candidates)
        conditioning_vector = self._build_conditioning_vector(cell_type, conditioning_data)
        cond_batch = conditioning_vector.expand(n_candidates, -1)
        gen_output = self.model.generator.generate(
            conditioning_vector=cond_batch,
            max_new_tokens=256,
            temperature=temperature,
            top_p=top_p,
        )
        generated_token_ids = gen_output["generated_tokens"]
        plddt_scores = gen_output["plddt_scores"]
        instability_scores = gen_output["instability_scores"]
        sequences = [self.protein_tokenizer.decode(generated_token_ids[i]) for i in range(n_candidates)]
        attn_masks = generated_token_ids != 0
        disc_output = self.model.discriminator_bank(
            generated_token_ids,
            attn_masks,
            plddt_scores=plddt_scores,
            return_reports=False,
        )
        disc_safety_scores = disc_output["safety_score"].detach().cpu()
        onco_probs = disc_output["oncology"]["oncogenic_probability"].detach().cpu()
        passes_disc_gate = disc_output["passes_safety_gate"].detach().cpu()

        evaluated: list[dict[str, object]] = []
        scorer = SafetyScorer(cell_type=cell_type)
        for idx in range(n_candidates):
            seq = sequences[idx]
            boundaries = self._estimate_domain_boundaries(seq)
            xtr, predicted_cleavage_mid_hours = self._generate_xtr(cell_type, seq, boundaries)
            L = len(seq)
            plddt_tensor = _align_1d(plddt_scores[idx], L)
            inst_tensor = _align_1d(instability_scores[idx], L)
            report = scorer.evaluate(
                protein_sequence=seq,
                rna_sequence=xtr,
                domain_boundaries=boundaries,
                plddt_scores=plddt_tensor,
                instability_scores=inst_tensor,
            )
            func = self._estimate_functional_properties(seq, boundaries, plddt_tensor, cell_type)
            delivery = self._recommend_delivery(cell_type, seq)
            onco_p = float(onco_probs[idx].item())
            if onco_p < 0.05:
                tier = "LOW"
            elif onco_p < 0.10:
                tier = "MEDIUM"
            else:
                tier = "HIGH"
            xtr_window = XTR_CLEAVAGE_WINDOWS.get(cell_type, XTR_CLEAVAGE_WINDOWS["generic"])
            ribozyme_variant = RIBOZYME_VARIANTS[xtr_window[2]]
            ribozyme_site = xtr.find(ribozyme_variant[:12])
            pkg = XenotelomeraseDesignPackage(
                design_id=f"XENO-{cell_type.upper()}-{uuid.uuid4().hex[:8]}",
                cell_type=cell_type,
                generation_timestamp=datetime.now().isoformat(),
                full_protein_sequence=seq,
                domain_a_sequence=seq[boundaries["A"][0] : boundaries["A"][1]],
                domain_b_sequence=seq[boundaries["B"][0] : boundaries["B"][1]],
                domain_c_sequence=seq[boundaries["C"][0] : boundaries["C"][1]],
                domain_d_sequence=seq[boundaries["D"][0] : boundaries["D"][1]],
                domain_boundaries=boundaries,
                xtr_sequence=xtr,
                xtr_template_region=xtr[20:40] if len(xtr) > 40 else xtr,
                ribozyme_cleavage_site=ribozyme_site if report.ribozyme_site_found else -1,
                predicted_cleavage_time_hours=predicted_cleavage_mid_hours,
                xtr_ribozyme_variant=xtr_window[2],
                plddt_scores=plddt_tensor.cpu().tolist(),
                mean_domain_plddt={
                    "A": _mean_interval(plddt_tensor, boundaries["A"]),
                    "B": _mean_interval(plddt_tensor, boundaries["B"]),
                    "C": _mean_interval(plddt_tensor, boundaries["C"]),
                    "D": _mean_interval(plddt_tensor, boundaries["D"]),
                },
                predicted_secondary_structure="",
                safety_report=report,
                oncogenic_probability=onco_p,
                constitutive_activity_risk=float(
                    disc_output["constitutive_activity"]["ca_probability"][idx].item()
                ),
                hijack_risk=float(disc_output["oncology"]["hijack_risk_probability"][idx].item()),
                overall_safety_score=report.overall_safety_score,
                oncogenic_risk_tier=tier,
                predicted_telomere_extension_bp=func["telomere_extension_bp"],
                predicted_activity_window_hours=func["activity_window_hours"],
                cell_type_specificity_score=func["specificity_score"],
                cofactor_binding_affinity_estimate=func["kd_estimate_uM"],
                recommended_delivery_vehicle=delivery["vehicle"],
                lnp_formulation=delivery.get("lnp_formulation"),
                target_dosage_nM=delivery["dosage_nM"],
                estimated_uptake_efficiency=delivery["uptake_efficiency"],
                celery_version="0.1.0",
                model_checkpoint=self.model_checkpoint,
                n_candidates_evaluated=n_candidates,
                n_candidates_passed=0,
                warnings=list(report.warnings),
                delivery_context=delivery.get("delivery_context", {}),
            )

            disc_score = float(disc_safety_scores[idx].item())
            if bypass_gates:
                candidate_passes = True
            else:
                candidate_passes = (
                    bool(passes_disc_gate[idx].item())
                    and disc_score >= min_safety_score
                    and onco_p <= max_oncogenic_probability
                    and report.passes_safety_gate
                )
            ranking_score = 0.50 * report.overall_safety_score + 0.50 * disc_score
            evaluated.append(
                {
                    "pkg": pkg,
                    "disc": _slice_disc_output(disc_output, idx),
                    "report": report,
                    "passes": candidate_passes,
                    "ranking_score": ranking_score,
                }
            )

        passed_records = [record for record in evaluated if bool(record["passes"])]
        passed_records.sort(key=lambda record: float(record["ranking_score"]), reverse=True)
        n_passed = len(passed_records)
        for record in evaluated:
            pkg = record["pkg"]
            if isinstance(pkg, XenotelomeraseDesignPackage):
                pkg.n_candidates_passed = n_passed

        if verbose:
            ranked_records = sorted(evaluated, key=lambda record: float(record["ranking_score"]), reverse=True)
            for rank, record in enumerate(ranked_records, start=1):
                print_candidate_report(
                    pkg=record["pkg"],
                    disc_output=record["disc"],
                    safety_report=record["report"],
                    rank=rank,
                    cell_type=cell_type,
                )

        if n_passed == 0:
            if bypass_gates:
                # bypass_gates=True but no candidates were produced at all
                logger.warning("No candidates generated (all sequences were empty/too short).")
                # Return everything we evaluated, sorted by ranking score
                all_sorted = sorted(evaluated, key=lambda r: float(r["ranking_score"]), reverse=True)
                return [r["pkg"] for r in all_sorted if isinstance(r["pkg"], XenotelomeraseDesignPackage)]
            logger.warning("No candidates passed discriminator and rule-based safety gates.")
            return []
        return [record["pkg"] for record in passed_records if isinstance(record["pkg"], XenotelomeraseDesignPackage)]

    def _load_inference_context(self, cell_type: str, conditioning_data: dict) -> dict[str, object]:
        ct = cell_type.lower()
        roots = [
            _repo_root() / "celery" / "configs" / "inference",
            _repo_root() / "configs" / "inference",
        ]
        loaded: dict[str, object] = {}
        for filename in (f"{ct}.yaml", "default_context.yaml"):
            for root in roots:
                path = root / filename
                if path.is_file():
                    try:
                        loaded = load_yaml(path) or {}
                        break
                    except OSError as exc:
                        logger.warning("Could not load inference context %s: %s", path, exc)
            if loaded:
                break
        override = conditioning_data.get("inference_context")
        if isinstance(override, dict):
            if isinstance(loaded.get("inference"), dict):
                merged = dict(loaded["inference"])
                merged.update(override)
                loaded = {"inference": merged}
            else:
                loaded = {**loaded, **override}
        return loaded

    def _apply_inference_context_bias(
        self,
        cell_type: str,
        conditioning_vector: torch.Tensor,
        conditioning_data: dict,
    ) -> torch.Tensor:
        context = self._load_inference_context(cell_type, conditioning_data)
        bias = build_oncogenic_sensor_conditioning(
            cell_type=cell_type,
            condition_dim=conditioning_vector.shape[-1],
            device=conditioning_vector.device,
            dtype=conditioning_vector.dtype,
            context=context,
        )
        return conditioning_vector + bias.unsqueeze(0).expand_as(conditioning_vector)

    def _build_conditioning_vector(self, cell_type: str, conditioning_data: dict) -> torch.Tensor:
        if "conditioning_vector" in conditioning_data:
            v = conditioning_data["conditioning_vector"]
            if not isinstance(v, torch.Tensor):
                v = torch.tensor(v, dtype=torch.float32, device=self.device)
            else:
                v = v.to(self.device)
            if v.dim() == 1:
                v = v.unsqueeze(0)
            return self._apply_inference_context_bias(cell_type, v, conditioning_data)

        h5ad = conditioning_data.get("scrna_h5ad")
        if h5ad is None:
            raise ValueError(
                "conditioning_data must include `conditioning_vector` (tensor) or "
                "`scrna_h5ad` (path to .h5ad/.loom) built from real expression data."
            )

        path = Path(str(h5ad))
        loader = ScRNALoader(
            path,
            cell_type=cell_type.lower(),
            min_cells=int(conditioning_data.get("scrna_min_cells", 200)),
            min_genes=int(conditioning_data.get("scrna_min_genes", 500)),
            n_highly_variable_genes=int(conditioning_data.get("scrna_n_hvg", 3000)),
            target_n_cells=int(conditioning_data.get("scrna_target_n_cells", 5000)),
            hvg_flavor=str(conditioning_data.get("scrna_hvg_flavor", "seurat")),
        )
        loader.load().preprocess()
        if loader.adata is None or loader.adata.n_obs < 1:
            raise ValueError(
                "No cells remained after scRNA QC. Loosen scrna_min_cells / scrna_min_genes in "
                "conditioning_data so preprocessing matches the matrix used for training, or use "
                "a full-dimension dataset."
            )
        vecs = loader.extract_cell_context_vectors()
        mean_expr = vecs["global_expression"].mean(dim=0, keepdim=True).to(self.device)
        g_h5ad = mean_expr.shape[1]
        n_model = int(self.model.scrna_encoder.n_genes)
        if g_h5ad != n_model:
            raise ValueError(
                f"HVG count from scRNA ({g_h5ad}) must match model n_genes ({n_model}). "
                "Use the same preprocessing / n_hvg as training, or a checkpoint trained on this matrix width."
            )
        gene_ids = torch.arange(1, n_model + 1, dtype=torch.long, device=self.device).unsqueeze(0)
        mask = torch.ones(1, n_model, dtype=torch.bool, device=self.device)
        scrna_out = self.model.scrna_encoder(gene_ids, mean_expr, mask)
        scrna_emb = scrna_out["cell_context_embedding"]

        prot = conditioning_data.get("proteomics_embedding")
        if prot is not None:
            if not isinstance(prot, torch.Tensor):
                prot_emb = torch.tensor(prot, dtype=torch.float32, device=self.device)
            else:
                prot_emb = prot.to(self.device)
            if prot_emb.dim() == 1:
                prot_emb = prot_emb.unsqueeze(0)
        else:
            prot_emb = scrna_emb

        telo = conditioning_data.get("telomere_features")
        if telo is not None:
            if not isinstance(telo, torch.Tensor):
                telo_t = torch.tensor(telo, dtype=torch.float32, device=self.device)
            else:
                telo_t = telo.to(self.device)
            if telo_t.dim() == 1:
                telo_t = telo_t.unsqueeze(0)
        else:
            telo_t = vecs["telomere_biology"].mean(dim=0, keepdim=True).to(self.device)
            if telo_t.shape[1] < 10:
                telo_t = torch.cat(
                    [telo_t, torch.zeros(1, 10 - telo_t.shape[1], device=self.device)], dim=1
                )
            elif telo_t.shape[1] > 10:
                telo_t = telo_t[:, :10]

        onco = conditioning_data.get("oncogenic_score")
        if onco is None:
            onco_t = vecs["oncogenic_score"].mean().view(1).to(self.device)
        else:
            if not isinstance(onco, torch.Tensor):
                onco_t = torch.tensor(onco, dtype=torch.float32, device=self.device)
            else:
                onco_t = onco.to(self.device)
            if onco_t.dim() == 0:
                onco_t = onco_t.view(1)

        cell_type_id = CELL_TYPE_REGISTRY.get(cell_type.lower(), CELL_TYPE_REGISTRY["generic"])
        cell_type_tensor = torch.tensor([cell_type_id], dtype=torch.long, device=self.device)
        fusion = self.model.cell_state_encoder(
            scrna_embedding=scrna_emb,
            proteomics_embedding=prot_emb,
            telomere_features=telo_t,
            cell_type_ids=cell_type_tensor,
            oncogenic_score=onco_t,
        )
        return self._apply_inference_context_bias(
            cell_type,
            fusion["conditioning_vector"],
            conditioning_data,
        )

    def _estimate_domain_boundaries(self, sequence: str) -> dict[str, tuple[int, int]]:
        L = len(sequence)
        a_end = min(int(L * 0.47), L)
        b_end = min(int(L * 0.70), L)
        c_end = min(int(L * 0.83), L)
        return {"A": (0, a_end), "B": (a_end, b_end), "C": (b_end, c_end), "D": (c_end, L)}

    def _generate_xtr(
        self,
        cell_type: str,
        protein_seq: str,
        domain_boundaries: dict,
    ) -> tuple[str, float]:
        _ = (protein_seq, domain_boundaries)
        window = XTR_CLEAVAGE_WINDOWS.get(cell_type, XTR_CLEAVAGE_WINDOWS["generic"])
        ribozyme_key = window[2]
        ribozyme = RIBOZYME_VARIANTS[ribozyme_key]
        predicted_cleavage_mid_hours = (window[0] + window[1]) / 2.0
        template_region = "[m1psi]AGGGCUAGGGCUAGGGCU"
        pseudoknot = "CGGG[5mC]GCAAACCCGUGCCCGACCGGGG"
        leader = "A[m1psi]GA[m1psi]GCAGCAG[m1psi]G[m1psi]CGA[m1psi]G"
        tail = "AAAAAAAAAA"
        return leader + template_region + pseudoknot + ribozyme + tail, predicted_cleavage_mid_hours

    def _estimate_functional_properties(
        self,
        sequence: str,
        domain_boundaries: dict,
        plddt_scores: torch.Tensor,
        cell_type: str,
    ) -> dict[str, float]:
        _ = plddt_scores
        domain_a_seq = sequence[domain_boundaries["A"][0] : domain_boundaries["A"][1]]
        n_gp = len(re.findall(r"GGG|PPP|GGP", domain_a_seq))
        extension_bp = max(30.0, 120.0 - n_gp * 15.0)
        cofactor_info = CELL_SPECIFIC_COFACTOR_MOTIFS.get(cell_type, {})
        motif = cofactor_info.get("binding_motif", "")
        specificity = 0.9 if (motif and motif in sequence) else 0.3
        kd = 0.5 if specificity > 0.5 else 10.0
        window = XTR_CLEAVAGE_WINDOWS.get(cell_type, XTR_CLEAVAGE_WINDOWS["generic"])
        activity_window_hours = (window[0] + window[1]) / 2.0
        return {
            "telomere_extension_bp": extension_bp,
            "activity_window_hours": activity_window_hours,
            "specificity_score": specificity,
            "kd_estimate_uM": kd,
        }

    def _recommend_delivery(self, cell_type: str, sequence: str) -> dict:
        _ = sequence
        spec = delivery_spec_for_cell_type(cell_type)
        custom_delivery = {
            "hematopoietic_stem_cell": {
                "vehicle": "LNP_bone_marrow_targeted",
                "ionizable_lipid": "cKK-E12",
                "helper_lipid": "DSPC",
                "cholesterol_mol_pct": 40.0,
                "peg_lipid": "PEG2000-DMG",
                "peg_mol_pct": 1.5,
                "ionizable_mol_pct": 50.0,
                "helper_mol_pct": 8.5,
                "np_ratio": 5.0,
                "particle_size_nm": 90.0,
                "pdi": 0.14,
                "surface_targeting": [
                    "anti_CD117_cKIT_nanobody",
                    "SDF1_CXCL12_mimetic_peptide",
                ],
                "route": "IV_with_bone_marrow_homing",
                "buffer": "PBS pH 7.4",
                "encap_efficiency": 0.82,
                "lipid_conc_mg_mL": 10.0,
                "dosage_nM": 75.0,
                "uptake_efficiency": 0.55,
                "notes": (
                    "Anti-CD117 nanobody drives uptake into c-Kit+ HSCs. "
                    "SDF-1 mimetic peptide exploits CXCR4-mediated bone "
                    "marrow homing. IV administration followed by G-CSF "
                    "mobilization pre-treatment improves HSC accessibility."
                ),
            },
            "intestinal_epithelial": {
                "vehicle": "acid_resistant_PLGA_nanocapsule",
                "polymer_core": "PLGA_75_25",
                "enteric_coating": "Eudragit_S100",
                "pH_release_threshold": 7.0,
                "lipid_shell": "DPPC_cholesterol_PEG",
                "particle_size_nm": 200.0,
                "pdi": 0.20,
                "surface_targeting": [
                    "anti_EPCAM_scFv",
                    "RGD_integrin_peptide",
                ],
                "route": "oral_enteric_capsule",
                "release_site": "ileum_colon_junction",
                "buffer": "PBS pH 7.4 internal core",
                "encap_efficiency": 0.78,
                "lipid_conc_mg_mL": 5.0,
                "dosage_nM": 100.0,
                "uptake_efficiency": 0.45,
                "notes": (
                    "Eudragit S100 coating resists gastric acid (pH < 5) "
                    "and dissolves at ileal/colonic pH >= 7.0. Anti-EpCAM "
                    "scFv on lipid shell drives uptake into LGR5+ crypt "
                    "stem cells. 2-4h xTR window matches crypt cell cycle. "
                    "RGD integrin peptide exploits alpha-v-beta-6 integrin "
                    "expressed on intestinal epithelium specifically."
                ),
            },
        }
        if cell_type in custom_delivery:
            delivery = dict(custom_delivery[cell_type])
            delivery["delivery_context"] = asdict(spec)
            return delivery
        lnp_formulations = {
            "keratinocyte": {
                "ionizable_lipid": "FTT5",
                "helper_lipid": "DSPC",
                "cholesterol": True,
                "peg_lipid": "PEG2000-DMG",
                "molar_ratio": "50:10:38.5:1.5",
                "route": "intradermal_microneedle",
                "particle_size_nm": 90,
                "pka": 5.8,
                "active_targeting": "KRT14_binding_peptide_EVVQLEKILTQLE_on_PEG_lipid",
            },
            "lung_epithelial": {
                "ionizable_lipid": "C12-200",
                "helper_lipid": "DOPE",
                "cholesterol": True,
                "peg_lipid": "PEG2000-DSPE",
                "molar_ratio": "40:15:40:5",
                "route": "inhaled_nebulized",
                "particle_size_nm": 100,
                "pka": 6.7,
            },
            "hepatocyte": {
                "ionizable_lipid": "DLin-MC3-DMA",
                "helper_lipid": "DSPC",
                "cholesterol": True,
                "peg_lipid": "PEG2000-DMG",
                "molar_ratio": "50:10:38.5:1.5",
                "route": "IV",
                "particle_size_nm": 70,
                "pka": 6.4,
            },
        }
        lnp = lnp_formulations.get(cell_type, lnp_formulations["hepatocyte"])
        return {
            "vehicle": "LNP",
            "lnp_formulation": lnp,
            "dosage_nM": 50.0,
            "uptake_efficiency": 0.65,
            "delivery_context": asdict(spec),
        }
