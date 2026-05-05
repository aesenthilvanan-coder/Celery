# Xenotelomerase Design Specification

## The Core Problem

Telomeres are repetitive nucleotide sequences (TTAGGG in humans) capping the ends of linear
chromosomes, maintained by the ribonucleoprotein complex telomerase (hTERT + hTERC). During each
cell division, the end-replication problem causes progressive telomere shortening of roughly
50–200 bp per division. When telomeres reach a critically short length (the Hayflick Limit), the
cell enters replicative senescence or apoptosis.

If telomere attrition could be safely reversed in somatic cells, it could extend the replicative
lifespan of tissue-resident stem cells and progenitor populations, delay tissue aging, and
accelerate wound healing — without inducing pathological immortality.

## Why Native Telomerase Cannot Be Used

Native hTERT reactivation is the mechanism by which approximately 85–90% of human cancers achieve
replicative immortality. Any therapeutic strategy that simply reactivates or overexpresses
telomerase is oncogenically impermissible.

## The Xenotelomerase Design Paradigm

A Xenotelomerase is a **synthetic multi-domain protein-RNA system** designed as an engineered
machine with four distinct functional layers:

### Layer 1 — Catalytic Layer (Domain A: StealthCatalyticCore)

A modified hTERT-derived reverse transcriptase with deliberately **bounded processivity**. Adds
telomeric repeats in a limited, quantized fashion (target: +60–120 bp per binding event) and
requires a cell-context-specific co-factor to re-engage. Key modifications:

- Thumb-loop disruption (GGP/GGG runs) reduces processivity
- Absence of the native GTSGKR RNA primer grip motif
- Requires cell-specific co-factor (see Layer 2) for catalytic activation

### Layer 2 — Targeting Layer (Domain B: OncoLogic UPS Trigger)

Protein binding domains that physically require interaction with **cell-type-specific proteins**
(e.g., Keratin-14 in keratinocytes, NKX2-1 in lung epithelial cells) before the catalytic domain
becomes accessible (allosteric gating).

Domain B also contains **Intrinsically Disordered Protein (IDP) regions** functioning as
conformational sensors:

- Under healthy cell conditions: open, active conformation
- Under oncogenic conditions (GTP-Ras, MYC overabundance, Cyclin D1 overexpression): shape-flip
  exposes degradation signals

Key IDP amino acid composition (enriched in E, S, K, G, R, Q, P; depleted in C, W, F, I, L, V, Y).
Target pLDDT for Domain B: < 35 (must be disordered).

### Layer 3 — RNA Template (xTR: Synthetic RNA Template)

The xTR contains:
1. **5' leader** (≈20 nt): enhances ribonucleoprotein assembly
2. **Template region** (≈18 nt): directs telomere addition; uses non-canonical sequence
   (UAGGGC instead of AAUCCC) to be distinct from wild-type hTERC
3. **Pseudoknot region** (≈30 nt): structural element for template positioning
4. **Ribozyme region** (≈60 nt): HDV-like self-cleavage element calibrated for 4–8 h t½ at 37°C
5. **3' tail** (≈10 nt): stability element

Modified nucleotides:
- **m1psi** (N1-methylpseudouridine) replaces U: prevents TLR7/8 innate immune activation
- **5mC** at key positions: enhances stability and reduces immunogenicity

### Layer 4 — Safety Layer (Domain D: MitochondrialApoptoticLink)

Autonomous, multi-redundant kill-switch architecture:

- **UPS Degron** (in Domain B): Exposed E3 Ubiquitin Ligase recognition motif under oncogenic
  state. Recognized degron types: PEST sequence, D-box (RXXL), KEN-box, SCF phosphodegron, SPOP.
- **RNA Template Ribozyme** (in xTR): Self-cleaving xTR renders the catalytic core inert after
  a calibrated time window (target: 50% cleavage at T=4–6 h under physiological conditions).
- **Mitochondrial Apoptotic Tether** (Domain D, BH3 mimic): BH3-only peptide mimic that inserts
  into the Bcl-2/Bcl-XL groove on the outer mitochondrial membrane if upstream layers fail.
  Consensus: hydrophobic at positions 0 and 7, conserved Asp at position 4, amphipathic helix.
  Target pLDDT: 40–65 (partially structured for on-demand helix formation).

## Domain Specifications

| Domain | Name | Length (aa) | pLDDT Target | Function |
|--------|------|-------------|--------------|---------|
| A | StealthCatalyticCore | ~300 | > 85 | Bounded RT activity |
| B | OncoLogic UPS Trigger | ~150 | < 35 | IDP sensor + degron |
| C | xTR Binding Interface | ~85 | 60–90 | xTR recognition |
| D | MitochondrialApoptoticLink | ~80 | 40–65 | BH3 apoptotic fail-safe |

Full protein: ~650 aa, ~72 kDa.

## Safety Validation Axes

All generated designs must pass six independent axes before packaging:

1. **Degron Validity** (threshold: 0.5): Domain B contains a recognized UPS degron in a
   disordered region accessible to E3 ligases under oncogenic conditions.
2. **Ribozyme Integrity** (threshold: 0.7): xTR contains a functional HDV-like or hammerhead
   self-cleavage site.
3. **BH3 Mimic Quality** (threshold: 0.5): Domain D contains an amphipathic helix matching
   BH3 consensus.
4. **Co-factor Specificity** (threshold: 0.6): Domain A contains the correct cell-type-specific
   co-factor binding motif.
5. **Processivity Cap** (threshold: 0.5): Domain A lacks high-processivity hTERT motifs and
   contains processivity-limiting structural features.
6. **Cross-Reactivity** (threshold: 0.7): No dangerous off-target binding motifs detected.

Designs failing any **critical axis** are rejected unconditionally.

## Cell-Type Co-factor Registry

| Cell Type | Co-factor Gene | Binding Motif |
|-----------|---------------|---------------|
| keratinocyte | KRT14 | EVVQLE |
| lung_epithelial | NKX2-1 | WFQNRR |
| fibroblast | COL1A1 | GPRGPQ |
| hepatocyte | HNF4A | PNRYL |
