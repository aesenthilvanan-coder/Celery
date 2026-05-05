"""LNP formulation designer (cell-context aware)."""

from __future__ import annotations

from dataclasses import dataclass


IONIZABLE_LIPIDS = {
    "DLin-MC3-DMA": {"pKa": 6.44, "cell_specificity": "liver"},
    "C12-200": {"pKa": 6.7, "cell_specificity": "lung"},
    "cKK-E12": {"pKa": 6.5, "cell_specificity": "broad"},
    "FTT5": {"pKa": 5.8, "cell_specificity": "skin"},
}


@dataclass
class LNPFormulation:
    ionizable_lipid: str
    ionizable_lipid_mol_pct: float
    helper_lipid: str
    helper_lipid_mol_pct: float
    cholesterol_mol_pct: float
    peg_lipid: str
    peg_mol_pct: float
    np_ratio: float
    target_particle_size_nm: float
    target_pdi: float
    ionizable_lipid_pka: float
    encapsulation_efficiency_estimate: float
    route_of_administration: str
    formulation_buffer: str
    total_lipid_concentration_mg_mL: float


class LNPDesigner:
    CELL_TYPE_FORMULATIONS = {
        "keratinocyte": {
            "ionizable_lipid": "FTT5",
            "helper_lipid": "DSPC",
            "cholesterol": 38.5,
            "peg_lipid": "PEG2000-DMG",
            "peg_mol_pct": 1.5,
            "ionizable_mol_pct": 50.0,
            "helper_mol_pct": 10.0,
            "np_ratio": 4.0,
            "particle_size_nm": 80.0,
            "pdi": 0.15,
            "route": "intradermal",
            "buffer": "PBS pH 7.4",
            "encap_efficiency": 0.85,
            "lipid_conc_mg_mL": 20.0,
        },
        "lung_epithelial": {
            "ionizable_lipid": "C12-200",
            "helper_lipid": "DOPE",
            "cholesterol": 39.0,
            "peg_lipid": "PEG2000-DSPE",
            "peg_mol_pct": 2.0,
            "ionizable_mol_pct": 40.0,
            "helper_mol_pct": 19.0,
            "np_ratio": 5.0,
            "particle_size_nm": 100.0,
            "pdi": 0.18,
            "route": "inhaled_nebulized",
            "buffer": "sodium citrate pH 4.5 (for nebulization)",
            "encap_efficiency": 0.80,
            "lipid_conc_mg_mL": 2.0,
        },
        "hepatocyte": {
            "ionizable_lipid": "DLin-MC3-DMA",
            "helper_lipid": "DSPC",
            "cholesterol": 38.5,
            "peg_lipid": "PEG2000-DMG",
            "peg_mol_pct": 1.5,
            "ionizable_mol_pct": 50.0,
            "helper_mol_pct": 10.0,
            "np_ratio": 3.0,
            "particle_size_nm": 70.0,
            "pdi": 0.12,
            "route": "IV",
            "buffer": "PBS pH 7.4",
            "encap_efficiency": 0.90,
            "lipid_conc_mg_mL": 10.0,
        },
    }

    def design(self, cell_type: str) -> LNPFormulation:
        spec = self.CELL_TYPE_FORMULATIONS.get(cell_type, self.CELL_TYPE_FORMULATIONS["hepatocyte"])
        lipid_info = IONIZABLE_LIPIDS.get(spec["ionizable_lipid"], {})
        return LNPFormulation(
            ionizable_lipid=spec["ionizable_lipid"],
            ionizable_lipid_mol_pct=spec["ionizable_mol_pct"],
            helper_lipid=spec["helper_lipid"],
            helper_lipid_mol_pct=spec["helper_mol_pct"],
            cholesterol_mol_pct=spec["cholesterol"],
            peg_lipid=spec["peg_lipid"],
            peg_mol_pct=spec["peg_mol_pct"],
            np_ratio=spec["np_ratio"],
            target_particle_size_nm=spec["particle_size_nm"],
            target_pdi=spec["pdi"],
            ionizable_lipid_pka=float(lipid_info.get("pKa", 6.5)),
            encapsulation_efficiency_estimate=spec["encap_efficiency"],
            route_of_administration=spec["route"],
            formulation_buffer=spec["buffer"],
            total_lipid_concentration_mg_mL=spec["lipid_conc_mg_mL"],
        )
