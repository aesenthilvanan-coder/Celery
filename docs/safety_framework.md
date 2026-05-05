# Safety Framework

## Design Philosophy

Celery uses a **defense-in-depth** safety model. No single mechanism is relied upon exclusively.
A design that slips past one layer will be caught by another. The layers are:

1. **Architectural prior** — the oncogenic gate in `CellStateFusionEncoder` suppresses the
   conditioning vector for high-oncogenic-score inputs at the architecture level.
2. **Adversarial training** — the discriminator bank attacks every generated sequence during
   training. The generator learns that oncogenic designs fail.
3. **Safety gate callback** — sequences that fail the discriminator bank during training are
   excluded from the generator's reward signal.
4. **Comprehensive rule-based scorer** — `SafetyScorer` applies six independent deterministic
   axes after neural screening.
5. **Delivery specificity** — cell-type-targeted delivery vehicles reinforce Domain A co-factor
   gating at the tissue and cell-surface levels.

## Discriminator Bank (Neural Layer)

All three discriminators must pass (AND gate). Thresholds:

| Discriminator | Metric | Threshold |
|---------------|--------|-----------|
| OncologyDiscriminator | `oncogenic_probability` | < 0.15 |
| StructuralDiscriminator | `structural_validity_score` | > 0.50 |
| ConstitutiveActivityDiscriminator | `ca_probability` | < 0.50 |

The oncology discriminator is trained to detect:
- Sequences with structural similarity to known oncoproteins (via motif CNNs)
- Sequences likely to be constitutively active regardless of cellular state
- Sequences that cancer cells could repurpose (hijack risk), e.g. via HSP90 chaperoning

Training objective: minimize false negatives (missing oncogenic sequences) even at the cost of
more false positives. Safety > throughput.

## SafetyScorer (Rule-Based Layer)

Six axes evaluated independently. Any **critical** failure rejects the design.

### 1. Degron Validity (threshold 0.5, critical)

Domain B must contain a recognized UPS degron pattern in a disordered region:
- PEST sequence (`[P][^WFYCMLIVH]{1,10}[ST][^WFYCMLIVH]{1,10}[ED]`)
- D-box (`RXXL`)
- KEN-box (`KEN`)
- SCF phosphodegron (`[ST]P[^P][^P]`)
- SPOP motif (`[ST][ST]TS`)
- CRL4 motif (`[DE]{2,}[ST]`)

Bonus: degron in high-instability region (instability score > 0.7) or IDP-like composition.

### 2. Ribozyme Integrity (threshold 0.7, critical)

The xTR must contain a functional self-cleavage site:
- HDV-like core: `GGCCGGCATGGTCCCAGCCT` → score 0.9
- Hammerhead core: `CUGAUGAG` → score 0.8

Target kinetics: 50% cleavage at T=4–6 h under physiological conditions
(37°C, pH 7.2, 0.5 mM free Mg²⁺).

### 3. BH3 Mimic Quality (threshold 0.5, warning only)

Domain D must contain an 8–15 residue amphipathic helix matching BH3 consensus:
- Hydrophobic at position 0 (+0.25)
- Conserved Asp at position 4 (+0.25)
- Hydrophobic at position 7 (+0.25)
- Balanced amphipathic character, 30–60% hydrophobic residues (+0.25)

Target pLDDT for Domain D: 40–65 (partial structure, helix forms on demand).

### 4. Co-factor Specificity (threshold 0.6, critical for non-generic cell types)

Domain A must contain the cell-type-specific co-factor binding motif. Without this,
the design will function in any cell type and loses its cell-type restriction.

### 5. Processivity Cap (threshold 0.5, critical)

Domain A must NOT contain the hTERT native processivity motif `GTSGKR` (RNA primer grip).
Must contain processivity-limiting structural features (GGP/GGG thumb-loop disruption,
weak RNA grip regions).

### 6. Cross-Reactivity Screen (threshold 0.7, warning)

Scans for known dangerous off-target binding motifs:
- LxxLL nuclear receptor interaction motif
- Other motifs detectable by the oncology discriminator's vulnerability map

## Scoring Formula

```
overall = prod(score_i ^ weight_i)
weights = [degron:0.25, ribozyme:0.25, bh3:0.15, cofactor:0.20, processivity:0.10, xreact:0.05]
```

A design passes the safety gate if: `no_critical_failures AND overall >= 0.60`.

## Oncogenic Risk Tiers

| Tier | P(oncogenic) | Action |
|------|-------------|--------|
| LOW | < 0.05 | Include in package |
| MEDIUM | 0.05–0.10 | Include with warnings |
| HIGH | > 0.10 | Flag for expert review |

Designs with `P(oncogenic) > 0.15` never reach the safety scorer (rejected at discriminator gate).
