"""
XenoArchitect — Top-level model class for Celery.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from celery.models.discriminators.discriminator_bank import DiscriminatorBank
from celery.models.encoders.cell_state_fusion import CellStateFusionEncoder
from celery.models.encoders.scrna_encoder import ScRNAEncoder
from celery.models.esm2_adapter.esm2_wrapper import ESM2Wrapper, _default_device
from celery.models.generator.domain_weaver import DomainWeaver


class XenoArchitect(nn.Module):
    def __init__(
        self,
        n_genes: int = 3000,
        scrna_embed_dim: int = 256,
        latent_dim: int = 512,
        condition_dim: int = 512,
        n_generator_heads: int = 16,
        n_generator_layers: int = 12,
        n_discriminator_heads: int = 8,
        n_discriminator_layers: int = 6,
        esm2_model_size: str = "35M",
        freeze_esm2: bool = True,
        safety_threshold: float = 0.15,
        device: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._device_s = _default_device(device)
        self.scrna_encoder = ScRNAEncoder(
            n_genes=n_genes,
            embed_dim=scrna_embed_dim,
            context_dim=scrna_embed_dim,
        )
        self.proteomics_encoder = ScRNAEncoder(
            n_genes=n_genes,
            embed_dim=scrna_embed_dim,
            context_dim=scrna_embed_dim,
        )
        self.cell_state_encoder = CellStateFusionEncoder(
            scrna_dim=scrna_embed_dim,
            proteomics_dim=scrna_embed_dim,
            fusion_dim=condition_dim,
        )
        self.esm2 = ESM2Wrapper(
            model_size=esm2_model_size,
            freeze_backbone=freeze_esm2,
            device=self._device_s,
        )
        self.generator = DomainWeaver(
            latent_dim=latent_dim,
            condition_dim=condition_dim,
            n_heads=n_generator_heads,
            n_layers=n_generator_layers,
        )
        self.discriminator_bank = DiscriminatorBank(safety_threshold=safety_threshold)
        self._discriminator_layout = (n_discriminator_heads, n_discriminator_layers)

    def encode_cell_context(
        self,
        scrna_gene_ids: torch.Tensor,
        scrna_expression: torch.Tensor,
        scrna_mask: torch.Tensor,
        proteomics_gene_ids: torch.Tensor,
        proteomics_expression: torch.Tensor,
        proteomics_mask: torch.Tensor,
        telomere_features: torch.Tensor,
        cell_type_ids: torch.Tensor,
        oncogenic_score: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        scrna_out = self.scrna_encoder(scrna_gene_ids, scrna_expression, scrna_mask)
        prot_out = self.proteomics_encoder(
            proteomics_gene_ids, proteomics_expression, proteomics_mask
        )
        fusion_out = self.cell_state_encoder(
            scrna_embedding=scrna_out["cell_context_embedding"],
            proteomics_embedding=prot_out["cell_context_embedding"],
            telomere_features=telomere_features,
            cell_type_ids=cell_type_ids,
            oncogenic_score=oncogenic_score,
        )
        return {
            "conditioning_vector": fusion_out["conditioning_vector"],
            "scrna_oncogenic_logit": scrna_out["oncogenic_logit"],
            "scrna_healthy_logit": scrna_out["healthy_logit"],
        }

    def generate_sequence(
        self,
        scrna_gene_ids: torch.Tensor,
        scrna_expression: torch.Tensor,
        scrna_mask: torch.Tensor,
        proteomics: dict,
        telomere_features: torch.Tensor,
        cell_type_ids: torch.Tensor,
        oncogenic_score: torch.Tensor,
        teacher_force_tokens: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        context = self.encode_cell_context(
            scrna_gene_ids=scrna_gene_ids,
            scrna_expression=scrna_expression,
            scrna_mask=scrna_mask,
            proteomics_gene_ids=proteomics.get("gene_ids", scrna_gene_ids),
            proteomics_expression=proteomics.get("expression", scrna_expression),
            proteomics_mask=proteomics.get("mask", scrna_mask),
            telomere_features=telomere_features,
            cell_type_ids=cell_type_ids,
            oncogenic_score=oncogenic_score,
        )
        cond_vec = context["conditioning_vector"]
        if teacher_force_tokens is not None:
            gen_output = self.generator(
                input_tokens=teacher_force_tokens,
                conditioning_vector=cond_vec,
            )
            gen_output["token_ids"] = teacher_force_tokens
            gen_output["attention_mask"] = teacher_force_tokens != 0
            return gen_output
        gen_output = self.generator.generate(conditioning_vector=cond_vec, max_new_tokens=700)
        gen_output["token_ids"] = gen_output["generated_tokens"]
        gen_output["attention_mask"] = gen_output["generated_tokens"] != 0
        return gen_output

    def forward(self, batch: dict, mode: str = "train_generator") -> dict:
        if mode == "encode_only":
            return self.encode_cell_context(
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
        return self.generate_sequence(
            scrna_gene_ids=batch["scrna_gene_ids"],
            scrna_expression=batch["scrna_expression"],
            scrna_mask=batch["scrna_mask"],
            proteomics=batch.get("proteomics", {}),
            telomere_features=batch["telomere_features"],
            cell_type_ids=batch["cell_type_ids"],
            oncogenic_score=batch["oncogenic_score"],
            teacher_force_tokens=batch.get("real_token_ids"),
        )
