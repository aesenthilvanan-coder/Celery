"""
Context-resolved delivery specifications.

Organ-level route + vehicle + active targeting reinforce Domain A
co-factor gating; see docs/architecture.md.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeliverySpecification:
    cell_type: str
    primary_vehicle: str
    route: str
    active_targeting: str
    notes: str
    rnp_preferred_research: bool
    hybrid_clinical_strategy: str


def delivery_spec_for_cell_type(cell_type: str) -> DeliverySpecification:
    ct = cell_type.lower()
    if ct == "keratinocyte":
        return DeliverySpecification(
            cell_type=ct,
            primary_vehicle="dissolvable_microneedle_LNP",
            route="transdermal_viable_epidermis",
            active_targeting="KRT14_binding_peptide_on_PEG_lipid",
            notes="FTT5-class ionizable lipid; reinforce basal tropism with surface KRT14 binder.",
            rnp_preferred_research=True,
            hybrid_clinical_strategy="dual_mRNA_LNP_plus_modified_xTR_same_particle",
        )
    if ct == "lung_epithelial":
        return DeliverySpecification(
            cell_type=ct,
            primary_vehicle="lipid_polymer_hybrid_nanoparticle",
            route="inhaled_nebulized_or_IT_instillation_IPF",
            active_targeting="surfactant_mimetic_shell_DPPC_ABCA3_or_RAGE_scFv",
            notes="Spray-dried carrier for alveolar deposition; PLGA core shields xTR from BAL RNases.",
            rnp_preferred_research=True,
            hybrid_clinical_strategy="mRNA_xTR_coencapsulated_LPHN",
        )
    if ct == "hepatocyte":
        return DeliverySpecification(
            cell_type=ct,
            primary_vehicle="GalNAc_conjugate_plus_ionizable_LNP",
            route="subcutaneous_or_IV_passive_sinuses",
            active_targeting="triantennary_GalNAc_ASGR1",
            notes="DLin-MC3-DMA baseline; GalNAc on xTR 3' or PEG terminus for hepatocyte selectivity.",
            rnp_preferred_research=False,
            hybrid_clinical_strategy="GalNAc_xTR_plus_hepatic_LNP_mRNA",
        )
    if ct == "cardiomyocyte":
        return DeliverySpecification(
            cell_type=ct,
            primary_vehicle="intramyocardial_AAV9_saRNA_plus_local_LNP_xTR",
            route="intramyocardial_catheter",
            active_targeting="AAV9_tropism_TfR1_supplement_optional",
            notes="Transient saRNA burst + ribozyme-limited xTR; invasive route matches risk profile.",
            rnp_preferred_research=True,
            hybrid_clinical_strategy="local_RNP_for_exvivo_grafts",
        )
    if ct == "neuron":
        return DeliverySpecification(
            cell_type=ct,
            primary_vehicle="TfR1_targeted_LNP",
            route="intrathecal_or_intranasal_olfactory",
            active_targeting="anti_TfR1_nanobody_surface_MAP2_peptide_optional",
            notes="BBB remains limiting; prefer CSF routes over systemic for first-in-class.",
            rnp_preferred_research=True,
            hybrid_clinical_strategy="IT_LNP_mRNA_plus_xTR",
        )
    if ct == "hematopoietic_stem_cell":
        return DeliverySpecification(
            cell_type=ct,
            primary_vehicle="CD117_scFv_ionizable_LNP",
            route="IV_with_bone_marrow_homing",
            active_targeting="anti_CD117_cKIT_surface_lipid_plus_SDF1_mimetic_peptide",
            notes="CXCR4 axis bias; limit splenic payload via particle size 60–80 nm; pair with mRNA in same LNP for transient factory.",
            rnp_preferred_research=True,
            hybrid_clinical_strategy="BM_homing_LNP_mRNA_xTR_coencapsulated",
        )
    if ct == "intestinal_epithelial":
        return DeliverySpecification(
            cell_type=ct,
            primary_vehicle="Eudragit_L100_55_enteric_nanocapsule",
            route="oral_duodenal_release",
            active_targeting="integrin_alphavbeta6_optional_ileal_patch",
            notes="Acid-stable shell; pH-triggered release at duodenal–jejunal pH; pair with ribozyme-limited xTR for 2–4 h persistence.",
            rnp_preferred_research=True,
            hybrid_clinical_strategy="enteric_capsule_plus_ribozyme_xTR",
        )
    return DeliverySpecification(
        cell_type=ct,
        primary_vehicle="ionizable_LNP",
        route="IV_default",
        active_targeting="PEG_stealth_only",
        notes="Generic formulation; expect liver-first biodistribution.",
        rnp_preferred_research=True,
        hybrid_clinical_strategy="dual_payload_LNP",
    )
