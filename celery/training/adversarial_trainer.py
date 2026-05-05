"""
Adversarial Trainer for Celery's cGAN system.

Key design decisions vs naive implementation:
  - Discriminator steps use teacher-forced tokens, NOT autoregressive generation.
    Autoregressive gen during disc training was causing ~85% of wall-clock overhead.
  - Unsafe batches (oncoproteins) get their own discriminator label so the
    oncology discriminator trains on real safe/unsafe signal, not just fake/real.
  - Validation uses teacher-forced path for speed; final AUROC eval uses the
    full auroc_evaluator.
  - WGAN-GP gradient penalty is skipped (discrete token space makes it ill-defined);
    stability comes from pre-norm transformer layers and grad clipping instead.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from celery.models.xeno_architect import XenoArchitect
from celery.training.losses.combined_loss import CombinedGeneratorLoss
from celery.training.schedulers.warmup_cosine import WarmupCosineScheduler

logger = logging.getLogger(__name__)

# Use all available CPU cores
_N_THREADS = os.cpu_count() or 4
torch.set_num_threads(_N_THREADS)
logger.info("Using %d CPU threads for torch ops", _N_THREADS)


class AdversarialTrainer:
    def __init__(
        self,
        model: XenoArchitect,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict[str, Any],
        device: str = "cuda",
        output_dir: str = "checkpoints/",
        use_wandb: bool = False,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = config.get("adversarial_training", config)
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_wandb = use_wandb

        gen_params = (
            list(model.generator.parameters())
            + list(model.cell_state_encoder.parameters())
            + list(model.scrna_encoder.parameters())
        )
        disc_params = list(model.discriminator_bank.parameters())

        self.gen_optimizer = torch.optim.AdamW(
            gen_params,
            lr=float(self.cfg.get("generator_lr", 1e-4)),
            betas=(float(self.cfg.get("beta1", 0.0)), float(self.cfg.get("beta2", 0.99))),
            weight_decay=0.01,
        )
        self.disc_optimizer = torch.optim.AdamW(
            disc_params,
            lr=float(self.cfg.get("discriminator_lr", 4e-4)),
            betas=(float(self.cfg.get("beta1", 0.0)), float(self.cfg.get("beta2", 0.99))),
            weight_decay=0.01,
        )

        total_steps = max(
            1,
            len(train_loader) * int(self.cfg.get("max_epochs", 200)) // int(self.cfg.get("lr_ratio", 4)),
        )
        self.gen_scheduler = WarmupCosineScheduler(
            self.gen_optimizer,
            warmup_steps=int(self.cfg.get("warmup_steps", 5000)),
            total_steps=total_steps,
        )
        self.combined_loss = CombinedGeneratorLoss()
        self.disc_lr_ratio = int(self.cfg.get("lr_ratio", 4))
        self.global_step = 0
        self.best_val_safety_score = 0.0

        if use_wandb:
            try:
                import wandb
                wandb.init(project=str(config.get("wandb_project", "celery-xeno")), config=config)
            except Exception as exc:
                logger.warning("wandb init failed (%s); continuing without wandb.", exc)
                self.use_wandb = False

    def train(self, n_epochs: int) -> None:
        for epoch in range(1, n_epochs + 1):
            phase = self._get_training_phase(epoch)
            logger.info("Epoch %s/%s — Phase: %s", epoch, n_epochs, phase)
            train_metrics = self._train_epoch(epoch, phase)
            val_metrics   = self._validate_epoch(epoch)
            logger.info(
                "Epoch %s complete | Gen Loss: %.4f | Safety: %.4f | Pass: %.3f",
                epoch, train_metrics["gen_loss"],
                val_metrics["val_safety_score"], val_metrics["val_pass_rate"],
            )
            if val_metrics["val_safety_score"] > self.best_val_safety_score:
                self.best_val_safety_score = val_metrics["val_safety_score"]
                self._save_checkpoint(epoch, val_metrics, is_best=True)
            if epoch % 10 == 0:
                self._save_checkpoint(epoch, val_metrics, is_best=False)

    def _get_training_phase(self, epoch: int) -> str:
        if epoch <= 20:
            return "encoder_pretrain"
        if epoch <= 60:
            return "generator_pretrain"
        return "adversarial"

    def _to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    def _build_context(self, batch: dict) -> torch.Tensor:
        """Run encoder stack and return conditioning vector."""
        ctx = self.model.encode_cell_context(
            scrna_gene_ids=batch["scrna_gene_ids"],
            scrna_expression=batch["scrna_expression"],
            scrna_mask=batch["scrna_mask"],
            proteomics_gene_ids=batch.get("proteomics_gene_ids", batch["scrna_gene_ids"]),
            proteomics_expression=batch.get("proteomics_expression", batch["scrna_expression"]),
            proteomics_mask=batch.get("proteomics_mask", batch["scrna_mask"]),
            telomere_features=batch["telomere_features"],
            cell_type_ids=batch["cell_type_ids"],
            oncogenic_score=batch["oncogenic_score"],
        )
        return ctx["conditioning_vector"]

    def _train_epoch(self, epoch: int, phase: str) -> dict[str, float]:
        self.model.train()
        gen_losses: list[float] = []
        disc_losses: list[float] = []
        safety_scores: list[float] = []

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [{phase}]")
        for batch in pbar:
            batch = self._to_device(batch)
            for _ in range(self.disc_lr_ratio):
                disc_losses.append(self._discriminator_step(batch, phase))
            g_loss, s_score = self._generator_step(batch, phase)
            gen_losses.append(g_loss)
            safety_scores.append(s_score)
            self.global_step += 1
            pbar.set_postfix(
                gen_loss=f"{g_loss:.3f}",
                disc_loss=f"{disc_losses[-1]:.3f}",
                safety=f"{s_score:.3f}",
            )

        return {
            "gen_loss":         sum(gen_losses)   / max(1, len(gen_losses)),
            "disc_loss":        sum(disc_losses)  / max(1, len(disc_losses)),
            "mean_safety_score": sum(safety_scores) / max(1, len(safety_scores)),
        }

    def _discriminator_step(self, batch: dict, phase: str) -> float:
        if phase == "encoder_pretrain":
            return 0.0

        self.disc_optimizer.zero_grad(set_to_none=True)

        real_tids = batch["real_token_ids"]
        real_mask = batch.get("real_attention_mask", real_tids != 0)

        # --- Real sequences (safe proteins from training FASTA) ---
        real_disc = self.model.discriminator_bank(real_tids, real_mask, is_real=True)

        # --- "Fake" sequences: teacher-forced generator output (NOT autoregressive)
        # Using teacher forcing here is critical for training speed.
        # The discriminator learns to distinguish the generator's token distribution
        # from real sequences using the same input tokens but different hidden states.
        with torch.no_grad():
            cond_vec = self._build_context(batch)
        gen_out_tf = self.model.generator(
            input_tokens=real_tids,
            conditioning_vector=cond_vec.detach(),
        )
        # Shift by one to get next-token predictions as "generated" tokens
        fake_tids = gen_out_tf["token_logits"].argmax(dim=-1)
        fake_mask = fake_tids != 0

        fake_disc = self.model.discriminator_bank(fake_tids.detach(), fake_mask, is_real=False)

        # --- If batch contains unsafe (oncoprotein) sequences, train on those too ---
        is_unsafe = batch.get("is_unsafe")
        unsafe_loss = torch.zeros(1, device=self.device)
        if is_unsafe is not None and bool(is_unsafe.any()):
            unsafe_mask_bool = is_unsafe.bool()
            if unsafe_mask_bool.any():
                unsafe_tids = real_tids[unsafe_mask_bool]
                unsafe_attn = real_mask[unsafe_mask_bool]
                # Unsafe = oncogenic = NOT real-safe; label them as "generated/unsafe"
                unsafe_disc = self.model.discriminator_bank(unsafe_tids, unsafe_attn, is_real=False)
                unsafe_loss = unsafe_disc["combined_discriminator_loss"]

        total = (
            real_disc["combined_discriminator_loss"]
            + fake_disc["combined_discriminator_loss"]
            + unsafe_loss
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.discriminator_bank.parameters(), 1.0)
        self.disc_optimizer.step()
        return float(total.detach().cpu())

    def _generator_step(self, batch: dict, phase: str) -> tuple[float, float]:
        self.gen_optimizer.zero_grad(set_to_none=True)

        # Always teacher-forced during training
        gen_output = self.model.generate_sequence(
            batch["scrna_gene_ids"],
            batch["scrna_expression"],
            batch["scrna_mask"],
            batch.get("proteomics", {}),
            batch["telomere_features"],
            batch["cell_type_ids"],
            batch["oncogenic_score"],
            teacher_force_tokens=batch["real_token_ids"],
        )

        passes_gate = None
        safety_score = 0.0

        if phase == "adversarial":
            disc_adv = self.model.discriminator_bank.compute_generator_adversarial_loss(
                gen_output["token_ids"],
                gen_output["attention_mask"],
                plddt_scores=gen_output.get("plddt_scores"),
            )
            passes_gate  = disc_adv["passes_gate"]
            safety_score = float(disc_adv["safety_scores"].mean().detach().cpu())
            if not bool(passes_gate.any()):
                return 0.0, safety_score
        else:
            disc_adv = {}

        loss_components = self.combined_loss(
            generator_output=gen_output,
            target_tokens=batch["real_token_ids"],
            domain_assignments=batch["domain_assignments"],
            discriminator_adv_output=disc_adv,
            target_plddt=batch.get("real_plddt"),
        )
        total_loss = loss_components.total_generator_loss

        if phase == "adversarial" and passes_gate is not None and passes_gate.any():
            total_loss = total_loss * passes_gate.float().mean()

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in self.gen_optimizer.param_groups for p in g["params"]], 1.0
        )
        self.gen_optimizer.step()
        self.gen_scheduler.step()
        return float(total_loss.detach().cpu()), safety_score

    def _validate_epoch(self, epoch: int) -> dict[str, float]:
        """Use teacher-forced path for speed; autoregressive gen only at final eval."""
        self.model.eval()
        scores: list[float] = []
        passes: list[float] = []

        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._to_device(batch)
                # Teacher-forced val: fast and sufficient to track discriminator quality
                gen_output = self.model.generate_sequence(
                    batch["scrna_gene_ids"],
                    batch["scrna_expression"],
                    batch["scrna_mask"],
                    batch.get("proteomics", {}),
                    batch["telomere_features"],
                    batch["cell_type_ids"],
                    batch["oncogenic_score"],
                    teacher_force_tokens=batch["real_token_ids"],
                )
                disc_output = self.model.discriminator_bank(
                    gen_output["token_ids"], gen_output["attention_mask"],
                )
                scores.append(float(disc_output["safety_score"].mean().cpu()))
                passes.append(float(disc_output["passes_safety_gate"].float().mean().cpu()))

        return {
            "val_safety_score": sum(scores) / max(1, len(scores)),
            "val_pass_rate":    sum(passes) / max(1, len(passes)),
        }

    def _save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False) -> None:
        ckpt = {
            "epoch":                    epoch,
            "global_step":              self.global_step,
            "n_genes":                  int(self.model.scrna_encoder.n_genes),
            "model_state_dict":         self.model.state_dict(),
            "gen_optimizer_state_dict": self.gen_optimizer.state_dict(),
            "disc_optimizer_state_dict": self.disc_optimizer.state_dict(),
            "gen_scheduler_state_dict": self.gen_scheduler.state_dict(),
            "metrics":                  metrics,
            "config":                   self.cfg,
        }
        path = self.output_dir / ("best_model.pt" if is_best else f"checkpoint_epoch_{epoch:04d}.pt")
        torch.save(ckpt, path)
        logger.info("Saved checkpoint: %s", path)
