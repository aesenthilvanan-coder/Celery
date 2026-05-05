"""
Rigorous Celery training — TINY config, xeno-structured corpus.
Trains to AUROC > 0.85 with early stopping.

Usage:
  python scripts/train_rigorous.py --cell-type keratinocyte
  python scripts/train_rigorous.py --cell-type all
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from celery.data.pipelines.build_training_batches import load_batches
from celery.data.preprocessing.sequence_tokenizer import ProteinTokenizer
from celery.models.xeno_architect import XenoArchitect
from celery.training.adversarial_trainer import AdversarialTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("celery.train")

PROC  = Path("data/processed")
CKPT  = Path("checkpoints")
CKPT.mkdir(parents=True, exist_ok=True)

# TINY config — 26h total for 4 cell types on CPU
N_GENES = 64
LATENT  = 64
COND    = 64
N_HEADS_G = 2
N_LAYERS_G = 2
N_HEADS_D = 2
N_LAYERS_D = 2

CELL_TYPES = ["keratinocyte", "lung_epithelial", "hepatocyte", "fibroblast"]


class _LD(Dataset):
    def __init__(self, b): self._b = b
    def __len__(self): return len(self._b)
    def __getitem__(self, i): return self._b[i]

def _collate(x): return x[0]


def _compute_auroc(model, safe_batches, unsafe_batches, device):
    model.eval()
    y_true, y_score = [], []
    with torch.no_grad():
        for b in safe_batches[:40]:
            tids = b["real_token_ids"].to(device)
            mask = (tids != 0)
            out  = model.discriminator_bank(tids, mask)
            y_score.extend(out["oncology"]["oncogenic_probability"].cpu().tolist())
            y_true.extend([0] * tids.shape[0])
        for b in unsafe_batches[:40]:
            tids = b["real_token_ids"].to(device)
            mask = (tids != 0)
            out  = model.discriminator_bank(tids, mask)
            y_score.extend(out["oncology"]["oncogenic_probability"].cpu().tolist())
            y_true.extend([1] * tids.shape[0])
    if len(set(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def train_cell_type(cell_type: str, max_epochs: int, device: str) -> dict:
    log.info("=" * 60)
    log.info("Training: %s  |  max_epochs=%d  |  device=%s", cell_type, max_epochs, device)
    log.info("=" * 60)

    pos_path = PROC / f"{cell_type}_xeno_pos.pt"
    neg_path = PROC / f"{cell_type}_xeno_neg.pt"

    if not pos_path.exists():
        raise FileNotFoundError(f"Run build_all_batches.py first: {pos_path}")

    pos_train, pos_val, n_genes = load_batches(pos_path)
    neg_train, neg_val, _       = load_batches(neg_path)

    all_train = pos_train + neg_train
    all_val   = pos_val   + neg_val
    random.shuffle(all_train)

    log.info("Data: %d train (%d pos + %d neg)  %d val  n_genes=%d",
             len(all_train), len(pos_train), len(neg_train), len(all_val), n_genes)

    tl = DataLoader(_LD(all_train), batch_size=1, shuffle=True,  collate_fn=_collate)
    vl = DataLoader(_LD(all_val),   batch_size=1, shuffle=False, collate_fn=_collate)

    model = XenoArchitect(
        n_genes=n_genes,
        scrna_embed_dim=LATENT,
        latent_dim=LATENT,
        condition_dim=COND,
        n_generator_heads=N_HEADS_G,
        n_generator_layers=N_LAYERS_G,
        n_discriminator_heads=N_HEADS_D,
        n_discriminator_layers=N_LAYERS_D,
        esm2_model_size="35M",
        freeze_esm2=True,
        safety_threshold=0.30,
        device=device,
    )

    cfg = {
        "generator_lr":           5e-4,
        "discriminator_lr":       2e-3,
        "beta1":                  0.0,
        "beta2":                  0.99,
        "lr_ratio":               3,
        "gradient_penalty_weight": 0.0,
        "max_epochs":             max_epochs,
        "warmup_steps":           50,
        "safety_gate":            {"min_safety_score": 0.0},
        "wandb_project":          "celery-xeno",
    }

    ckpt_dir = CKPT / cell_type
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trainer = AdversarialTrainer(
        model=model, train_loader=tl, val_loader=vl,
        config=cfg, device=device,
        output_dir=str(ckpt_dir), use_wandb=False,
    )

    history = []
    best_auroc = 0.0
    target = 0.85
    patience = 15
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        phase = trainer._get_training_phase(epoch)
        m = trainer._train_epoch(epoch, phase)
        v = trainer._validate_epoch(epoch)

        auroc = _compute_auroc(model, pos_val, neg_val, device) if epoch % 3 == 0 else best_auroc

        rec = {
            "epoch": epoch, "phase": phase,
            "gen_loss":  round(m["gen_loss"], 4),
            "disc_loss": round(m["disc_loss"], 4),
            "val_safety": round(v["val_safety_score"], 4),
            "auroc":     round(auroc, 4),
        }
        history.append(rec)

        log.info("Ep %3d/%d [%-17s] gen=%.4f disc=%.4f safety=%.3f auroc=%.4f",
                 epoch, max_epochs, phase,
                 rec["gen_loss"], rec["disc_loss"], rec["val_safety"], auroc)

        if auroc > best_auroc:
            best_auroc = auroc
            no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch, "auroc": auroc, "cell_type": cell_type,
                "n_genes": n_genes,
            }, ckpt_dir / "best_model.pt")
            if auroc >= target:
                log.info("  *** AUROC target %.2f reached at epoch %d ***", target, epoch)
        else:
            no_improve += 1

        if epoch % 10 == 0:
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch, "auroc": auroc, "cell_type": cell_type,
                "n_genes": n_genes,
            }, ckpt_dir / f"checkpoint_epoch_{epoch:04d}.pt")

        # Early stop if AUROC target met with enough epochs done
        if best_auroc >= target and epoch >= 30:
            log.info("Early stopping: AUROC=%.4f >= %.2f after %d epochs", best_auroc, target, epoch)
            break

        # Early stop on patience
        if no_improve >= patience and epoch > 20:
            log.info("Early stopping: no AUROC improvement for %d epochs", patience)
            break

    torch.save({
        "model_state_dict": model.state_dict(),
        "epoch": epoch, "auroc": best_auroc, "cell_type": cell_type, "n_genes": n_genes,
    }, ckpt_dir / "final_model.pt")

    (ckpt_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    status = "PASS" if best_auroc >= target else "FAIL"
    log.info("Final AUROC for %s: %.4f [%s]", cell_type, best_auroc, status)

    return {"cell_type": cell_type, "best_auroc": best_auroc, "epochs": epoch,
            "checkpoint": str(ckpt_dir / "best_model.pt"), "status": status}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell-type", default="keratinocyte",
                        choices=CELL_TYPES + ["all"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    targets = CELL_TYPES if args.cell_type == "all" else [args.cell_type]
    results = []

    for ct in targets:
        r = train_cell_type(ct, args.epochs, args.device)
        results.append(r)

    print("\n" + "=" * 55)
    print("TRAINING SUMMARY")
    print("=" * 55)
    for r in results:
        print(f"  {r['cell_type']:<22}  AUROC={r['best_auroc']:.4f}  [{r['status']}]  ep={r['epochs']}")

    (CKPT / "training_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nResults → {CKPT}/training_results.json")


if __name__ == "__main__":
    main()
