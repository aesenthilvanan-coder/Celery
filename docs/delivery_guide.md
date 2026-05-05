# Delivery Guide

## The Co-Delivery Problem

A Xenotelomerase requires co-delivery of two separate molecular species to the same cell:

- **Cargo 1 — Xenotelomerase protein** (~72 kDa, ~650 aa): multi-domain protein that must reach
  the nucleus. Requires a Nuclear Localization Signal (NLS, e.g. PKKKRKV) at the N-terminus.
- **Cargo 2 — xTR RNA** (~140 nt, modified): must arrive in the same cell as the protein and
  survive until ribozyme cleavage (T=4–6 h).

### Two Delivery Strategies

**Strategy 1 — Pre-formed RNP** (preferred for research): Complex the protein with xTR RNA ex
vivo, then encapsulate in a vehicle. Ensures 1:1 stoichiometry. Used in ex vivo contexts (e.g.
autologous keratinocyte grafts).

**Strategy 2 — Dual-payload LNP** (preferred for clinical): Encapsulate mRNA encoding the
Xenotelomerase protein alongside the modified xTR RNA in the same LNP. The mRNA is translated
inside the cell; the protein assembles with xTR in the cytoplasm before nuclear import.

## Cell-Type Delivery Specifications

### Keratinocyte

**Route**: Intradermal (dissolvable microneedle array)

Dissolvable microneedles (150–300 µm, polyvinylpyrrolidone or hyaluronic acid matrix) physically
penetrate the stratum corneum and deliver LNPs directly into the viable epidermis. The stratum
corneum is a 10–20 µm lipid-protein barrier; microneedles bypass it entirely.

**LNP formulation**:
- Ionizable lipid: FTT5 (pKa ~5.8, excellent skin uptake via clathrin/caveolae pathways)
- Helper lipid: DSPC (10 mol%)
- Cholesterol: 38.5 mol%
- PEG-lipid: PEG2000-DMG (1.5 mol%)
- Particle size: 80–100 nm, PDI < 0.15, N/P ratio 4:1

**Active targeting**: KRT14-binding peptide (e.g. EVVQLEKILTQLE) conjugated to PEG-lipid
termini via maleimide-thiol chemistry. KRT14 is expressed specifically on basal keratinocytes —
the stem-cell-containing compartment where telomere maintenance matters most.

**Ex vivo option (burns/grafting)**: Harvest keratinocytes, transfect ex vivo with RNP by
electroporation, confirm xTR clearance by qPCR at T=24 h, then graft.

### Lung Epithelial (Type II Pneumocytes)

**Route**: Inhaled (nebulized) or intratracheal instillation (IPF context)

Target: NKX2-1-expressing type II alveolar pneumocytes (self-renewing progenitor population).
Particle aerodynamic diameter must be 1–5 µm for alveolar deposition.

**Vehicle**: Lipid-polymer hybrid nanoparticle (LPHN) with PLGA polymeric core + lipid shell.
The PLGA core shields xTR from RNases in bronchoalveolar lavage fluid.

**LNP shell formulation**:
- Ionizable lipid: C12-200 (pKa 6.7)
- Helper lipid: DPPC (mimics lung surfactant → evades SP-A/SP-D collectin clearance)
- Cholesterol: 30–35 mol%
- PEG-lipid: PEG2000-DSPE (3–5 mol%, evades alveolar macrophage opsonization)

**Active targeting**: Anti-ABCA3 or anti-RAGE scFv on lipid shell surface for type II pneumocyte
selectivity. RAGE is expressed on injured alveolar epithelium, the key clinical context.

**Spray-drying**: Formulate as spray-dried powder with mannitol carrier (aerodynamic diameter
~3 µm). Mannitol dissolves in alveolar surfactant fluid, releasing LPHN cores (100–200 nm).

### Hepatocyte

**Route**: Subcutaneous (GalNAc conjugate) or IV (passive sinusoidal accumulation)

The liver's fenestrated sinusoidal endothelium (100–200 nm gaps) allows passive hepatocyte
accumulation. DLin-MC3-DMA (Onpattro/Patisiran) is the clinically validated baseline.

**GalNAc active targeting**: Triantennary N-acetylgalactosamine conjugated to the 3' terminus
of xTR RNA (GalNAc-phosphoramidite chemistry). ASGR1 (asialoglycoprotein receptor) on
hepatocytes binds trivalent GalNAc with Kd ~1 nM. Enables subcutaneous administration
(same approach as Alnylam inclisiran, givosiran).

**LNP formulation**:
- Ionizable lipid: DLin-MC3-DMA (pKa 6.44)
- Helper lipid: DSPC (10 mol%)
- Cholesterol: 38.5 mol%
- PEG-lipid: PEG2000-DMG (1.5 mol%)
- Particle size: 70 nm, PDI < 0.12

### Cardiomyocyte

**Route**: Intramyocardial injection (catheter-based or surgical)

IV-administered nanoparticles do not reach cardiomyocytes in therapeutically relevant amounts.
Intramyocardial delivery is the only proven route.

**Vehicle**: AAV9 encoding self-amplifying mRNA (saRNA) + local LNP delivering xTR RNA.
- AAV9 provides strong cardiomyocyte tropism (same serotype as Zolgensma)
- saRNA produces a transient protein burst (2–7 days) without chromosomal integration
- The ribozyme in xTR shuts the system down after 6 h of xTR function

**Active targeting supplement**: TfR1-binding peptide on LNP surface (transferrin receptor is
highly expressed in cardiomyocytes for iron uptake).

### Neuron (CNS)

**Route**: Intrathecal (lumbar puncture into CSF) or intranasal (olfactory pathway)

The blood-brain barrier (BBB) prevents systemic nanoparticle CNS delivery. Practical approaches:

- **Intranasal**: Nanoparticles on olfactory mucosa travel along trigeminal/olfactory nerve
  sheaths into the CNS. Non-invasive but limited to frontal/olfactory distribution.
- **Intrathecal/ICV**: Distributes throughout subarachnoid space and brain parenchyma.
  Clinical precedent: Spinraza (nusinersen) intrathecal injection.

**BBB-crossing LNP** (systemic route, experimental): Anti-TfR1 nanobody (8D3 variant) conjugated
to LNP surface. After BBB transcytosis, MAP2-binding peptide provides neuron-specific tropism
(MAP2 co-factor matches Domain A targeting for neuron cell type).

## The Three-Ring Specificity Model

```
Ring 1: Delivery route (intradermal, inhaled, IV, intrathecal)
  → Organ-level: routes payload to the right tissue

Ring 2: Active targeting ligand on vehicle surface (KRT14 peptide, GalNAc, TfR1 nanobody)
  → Cell-type-level: selects the right cell within the tissue

Ring 3: Domain A co-factor requirement (KRT14, NKX2-1, COL1A1, HNF4A)
  → Molecular-level: protein only activates in cells with the correct co-factor
```

Even if a particle ends up in the wrong tissue (which will happen to a fraction of every dose),
Rings 2 and 3 prevent off-target activation. Even if a Xenotelomerase enters a cell beginning
oncogenesis, Domain B senses the oncogenic state and triggers degradation.

Delivery is not a substitute for molecular safety — it is the first of many layers.

## Programmatic Access

```python
from celery.delivery.delivery_spec import delivery_spec_for_cell_type
from celery.delivery.lnp_designer import LNPDesigner

# Get the full delivery specification for a cell type
spec = delivery_spec_for_cell_type("keratinocyte")
print(spec.primary_vehicle)       # dissolvable_microneedle_LNP
print(spec.active_targeting)      # KRT14_binding_peptide_on_PEG_lipid
print(spec.rnp_preferred_research) # True

# Get detailed LNP formulation parameters
lnp = LNPDesigner().design("keratinocyte")
print(lnp.ionizable_lipid)             # FTT5
print(lnp.target_particle_size_nm)     # 80.0
print(lnp.encapsulation_efficiency_estimate)  # 0.85

# Codon-optimize the protein for mRNA delivery
from celery.delivery.mrna_optimizer import codon_optimize_cdna
cdna = codon_optimize_cdna(protein_sequence)

# Package protein + xTR for dual-payload LNP
from celery.delivery.payload_packager import package_dual_payload
bundle = package_dual_payload(protein_sequence, xtr_sequence)
```
