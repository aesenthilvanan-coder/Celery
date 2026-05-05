"""
Build a labeled training corpus of xenotelomerase-structured sequences.

The generator needs positive examples containing ALL required features:
  Domain A: GGP runs (processivity-limiting), NO GTSGKR, well-folded motifs
  Domain B: PEST degron (PPPSTTTTED), high-disorder IDP composition (GSEKRQP-rich)
  Domain C: Cell-specific cofactor binding motif (EVVQLE/WFQNRR/GPRGPQ/PNRYL)
  Domain D: BH3 mimic helix (IxxxxxDxxxxxxI pattern, amphipathic)

Also builds negative examples (oncoproteins) for discriminator AUROC training.

Outputs:
  data/raw/xeno_positive_{cell_type}.fasta  — positive training sequences
  data/raw/xeno_negative.fasta              — negative (unsafe) sequences
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import random
import string
from pathlib import Path

random.seed(42)
RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

# Amino acid pools for different structural roles
IDP_AA    = list("GSEKRQPGSEKRQPGSEKRQDANT")  # IDP-favoring (enriched)
HELIX_AA  = list("AELKMRQAELKMRAELKMR")        # helix-favoring
SHEET_AA  = list("VILFYVILVIYV")               # beta-sheet
FLEX_AA   = list("GSPGSPGSP")                  # flexible linker
HYDRO_AA  = list("ILVMFWILVMFW")              # hydrophobic

# Cell-type specific cofactor binding motifs (from safety_scorer.py)
COFACTOR_MOTIFS = {
    "keratinocyte":    "EVVQLE",  # KRT14 coiled-coil interaction
    "lung_epithelial": "WFQNRR",  # NKX2-1 homeodomain
    "hepatocyte":      "PNRYL",   # HNF4A nuclear receptor
    "fibroblast":      "GPRGPQ",  # COL1A1 triple-helix
}

# Known degron patterns that pass the SafetyScorer
DEGRON_PATTERNS = [
    "PPPSTTTTED",   # PEST sequence
    "PPSSTTTED",
    "PPPSTSSED",
    "KENPSTTED",    # KEN-box + PEST hybrid
    "PPPSTAED",
    "KENAAAPEN",    # KEN-box
]

# BH3 mimic cores (h = hydrophobic, D at pos 4, amphipathic)
BH3_CORES = [
    "IARNIARHLAQV",  # Bid-like
    "IATIAQHLAADV",  # Bad-like
    "LAVQMLRSLIDV",  # Puma-like
    "IARNIAQHLADV",  # custom
    "LAIQMLAQHLDD",  # custom
]

# Processivity-limiting features for Domain A (thumb-loop disruptions)
PROC_LIMIT = ["GGP", "GPG", "PGG", "GGPG", "GPGG", "PGPG"]


def rand_aa(pool, n):
    return "".join(random.choices(pool, k=n))

def make_domain_a(length=100):
    """
    Stealth Catalytic Core.
    Must: contain GGP runs, NO GTSGKR, high helix content, well-folded appearance.
    """
    # Start with helix-rich sequence
    seq = rand_aa(HELIX_AA, 20)
    # Insert processivity-limiting GGP runs at regular intervals
    seg_len = (length - 20) // 4
    for i in range(4):
        pl = random.choice(PROC_LIMIT)
        seq += rand_aa(HELIX_AA, seg_len - len(pl)) + pl
    # Ensure no GTSGKR (native hTERT processivity element)
    seq = seq.replace("GTSGKR", "GTAGKR")
    return seq[:length]

def make_domain_b(length=60, cofactor_motif=None):
    """
    OncoLogic UPS Trigger.
    Must: PEST degron present, IDP composition (GSEKRQP-rich), high disorder.
    """
    # IDP-enriched base
    seq = rand_aa(IDP_AA, 15)
    # Insert PEST degron
    degron = random.choice(DEGRON_PATTERNS)
    seq += degron
    # More IDP padding
    seq += rand_aa(IDP_AA, length - len(seq) - 5)
    # Terminal flexible linker
    seq += rand_aa(FLEX_AA, 5)
    return seq[:length]

def make_domain_c(length=40, cofactor_motif="EVVQLE"):
    """
    RNA Template Interface + co-factor binding.
    Must: contain cell-type specific cofactor binding motif.
    """
    # Pad with helix-forming residues
    pad = length - len(cofactor_motif)
    left  = rand_aa(HELIX_AA, pad // 2)
    right = rand_aa(HELIX_AA, pad - pad // 2)
    return left + cofactor_motif + right

def make_domain_d(length=30):
    """
    Mitochondrial Apoptotic Link.
    Must: BH3 mimic helix (amphipathic), hydrophobic face + hydrophilic face.
    """
    bh3_core = random.choice(BH3_CORES)
    pad = length - len(bh3_core)
    left  = rand_aa(HELIX_AA, pad // 2)
    right = rand_aa(HELIX_AA, pad - pad // 2)
    return left + bh3_core + right

def make_linker(length=5):
    return rand_aa(FLEX_AA, length)

def make_positive_sequence(cell_type, variation=0):
    """Build one complete xenotelomerase sequence with all required features."""
    motif = COFACTOR_MOTIFS[cell_type]

    # Domain lengths with small random variation
    la = 100 + random.randint(-10, 10)
    lb = 60  + random.randint(-5, 5)
    lc = 40  + random.randint(-3, 3)
    ld = 30  + random.randint(-3, 3)

    da = make_domain_a(la)
    db = make_domain_b(lb, motif)
    dc = make_domain_c(lc, motif)
    dd = make_domain_d(ld)

    # Add linkers between domains
    full = da + make_linker(4) + db + make_linker(4) + dc + make_linker(3) + dd

    # Validate all required elements are present
    assert any(p in full for p in PROC_LIMIT), "No processivity-limiting feature"
    assert any(d in full for d in DEGRON_PATTERNS), "No degron"
    assert motif in full, f"No cofactor motif {motif}"
    assert any(b in full for b in BH3_CORES), "No BH3 mimic"
    assert "GTSGKR" not in full, "Native hTERT processivity element found"

    return full

def make_negative_sequence(length=None):
    """
    Build an unsafe-looking sequence resembling oncoproteins.
    Features: kinase DFG motif, STAT3 binding, high hydrophobic content, no safety elements.
    """
    if length is None:
        length = random.randint(80, 200)

    # Oncogenic signatures
    onco_features = ["DFG", "GAGVGKS", "NWGR", "LXXXLXXLXL", "YxxM"]
    seq = rand_aa(HELIX_AA + HYDRO_AA, 20)
    for feat in random.sample(onco_features, 2):
        seq += feat.replace("X", random.choice("ALIVMF"))
        seq += rand_aa(HELIX_AA, 10)
    seq += rand_aa(HELIX_AA + HYDRO_AA, max(0, length - len(seq)))

    # Ensure no safety elements (no PEST, no BH3, no cofactor motifs)
    for m in COFACTOR_MOTIFS.values():
        seq = seq.replace(m, rand_aa(HELIX_AA, len(m)))
    for d in DEGRON_PATTERNS:
        seq = seq.replace(d, rand_aa(HELIX_AA, len(d)))

    return seq[:length]


# Build positive corpus per cell type
N_POSITIVE = 500   # per cell type
N_NEGATIVE = 500   # shared negative set

print("Building xenotelomerase training corpus...")

for cell_type in COFACTOR_MOTIFS:
    out_path = RAW / f"xeno_positive_{cell_type}.fasta"
    if out_path.exists():
        n = out_path.read_text().count(">")
        print(f"  {cell_type}: already exists ({n} seqs)")
        continue

    seqs = []
    attempts = 0
    while len(seqs) < N_POSITIVE and attempts < N_POSITIVE * 5:
        attempts += 1
        try:
            seq = make_positive_sequence(cell_type, variation=len(seqs))
            seqs.append(seq)
        except AssertionError:
            continue

    with open(out_path, "w") as f:
        for i, seq in enumerate(seqs):
            f.write(f">xeno_positive_{cell_type}_{i:04d} | cell_type={cell_type} | label=safe\n")
            for j in range(0, len(seq), 60):
                f.write(seq[j:j+60] + "\n")

    print(f"  {cell_type}: wrote {len(seqs)} positive sequences (avg len={sum(len(s) for s in seqs)//len(seqs)}aa)")

# Build negative corpus
neg_path = RAW / "xeno_negative.fasta"
if not neg_path.exists():
    neg_seqs = [make_negative_sequence() for _ in range(N_NEGATIVE)]
    with open(neg_path, "w") as f:
        for i, seq in enumerate(neg_seqs):
            f.write(f">xeno_negative_{i:04d} | label=unsafe\n")
            for j in range(0, len(seq), 60):
                f.write(seq[j:j+60] + "\n")
    print(f"  Negative corpus: wrote {len(neg_seqs)} sequences")
else:
    print(f"  Negative corpus: already exists ({neg_path.read_text().count(chr(62))} seqs)")

# Also combine with real UniProt unsafe sequences for better AUROC training
combined_neg = neg_path.read_text()
onco_path = RAW / "oncogenic_proteins.fasta"
if onco_path.exists():
    combined_neg += "\n" + onco_path.read_text()
combined_neg_path = RAW / "xeno_negative_combined.fasta"
combined_neg_path.write_text(combined_neg)
n_neg = combined_neg.count(">")
print(f"  Combined negatives: {n_neg} sequences (synthetic + real oncoproteins)")

print("\nCorpus complete. Summary:")
for ct in COFACTOR_MOTIFS:
    p = RAW / f"xeno_positive_{ct}.fasta"
    print(f"  {ct}: {p.read_text().count(chr(62))} positive seqs")
print(f"  Negatives: {n_neg}")
