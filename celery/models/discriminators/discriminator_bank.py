"""
Discriminator Bank — coordinates all discriminators.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from celery.models.discriminators.constitutive_activity_discriminator import (
    ConstitutiveActivityDiscriminator,
)
from celery.models.discriminators.oncology_discriminator import OncologyDiscriminator
from celery.models.discriminators.structural_discriminator import StructuralDiscriminator


class DiscriminatorBank(nn.Module):
    def __init__(
        self,
        safety_threshold: float = 0.15,
        structural_min_plddt: float = 60.0,
    ) -> None:
        super().__init__()
        self.safety_threshold = safety_threshold
        self.structural_min_plddt = structural_min_plddt
        self.oncology_disc = OncologyDiscriminator()
        self.structural_disc = StructuralDiscriminator()
        self.ca_disc = ConstitutiveActivityDiscriminator()
        self.register_buffer("disc_weights", torch.tensor([2.0, 1.5, 2.0]))

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        plddt_scores: torch.Tensor | None = None,
        domain_assignments: torch.Tensor | None = None,
        is_real: bool = False,
        return_reports: bool = False,
    ) -> dict[str, torch.Tensor]:
        oncology_out = self.oncology_disc(
            token_ids,
            attention_mask,
            return_report=return_reports,
        )
        structural_out = self.structural_disc(
            token_ids,
            attention_mask,
            plddt_scores,
            domain_assignments,
        )
        ca_out = self.ca_disc(token_ids, attention_mask)

        real_labels = torch.ones_like(oncology_out["oncogenic_logit"])
        generated_labels = torch.zeros_like(oncology_out["oncogenic_logit"])
        target_labels = real_labels if is_real else generated_labels

        disc_losses = {
            "oncology_disc_loss": F.binary_cross_entropy_with_logits(
                oncology_out["oncogenic_logit"],
                1.0 - target_labels,
            ),
            "structural_disc_loss": structural_out["discriminator_loss"],
            "ca_disc_loss": F.binary_cross_entropy_with_logits(
                ca_out["ca_logit"],
                1.0 - target_labels,
            ),
        }
        combined_disc_loss = (
            self.disc_weights[0] * disc_losses["oncology_disc_loss"]
            + self.disc_weights[1] * disc_losses["structural_disc_loss"]
            + self.disc_weights[2] * disc_losses["ca_disc_loss"]
        )

        oncology_safety = 1.0 - oncology_out["oncogenic_probability"]
        structural_safety = structural_out["structural_validity_score"]
        ca_safety = 1.0 - torch.sigmoid(ca_out["ca_logit"])
        safety_score = (oncology_safety * structural_safety * ca_safety).pow(1.0 / 3.0)

        passes_gate = (
            (oncology_out["oncogenic_probability"] < self.safety_threshold)
            & (structural_safety > 0.5)
            & (ca_safety > 0.5)
        )

        output = {
            "oncology": oncology_out,
            "structural": structural_out,
            "constitutive_activity": ca_out,
            "safety_score": safety_score,
            "passes_safety_gate": passes_gate,
            "combined_discriminator_loss": combined_disc_loss,
            **disc_losses,
        }
        output["aggregation_risk"] = structural_out.get("aggregation_risk")
        output["domain_interference_risk"] = structural_out.get("domain_interference_risk")
        return output

    def compute_generator_adversarial_loss(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        plddt_scores: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        disc_output = self.forward(token_ids, attention_mask, plddt_scores, is_real=False)
        gen_onco_loss = -disc_output["oncology"]["oncogenic_probability"].mean()
        gen_struct_loss = -disc_output["structural"]["structural_validity_score"].mean()
        gen_ca_loss = -torch.sigmoid(disc_output["constitutive_activity"]["ca_logit"]).mean()
        gen_adv_loss = (
            self.disc_weights[0] * gen_onco_loss
            + self.disc_weights[1] * gen_struct_loss
            + self.disc_weights[2] * gen_ca_loss
        )
        return {
            "generator_adversarial_loss": gen_adv_loss,
            "generator_oncology_component": gen_onco_loss,
            "generator_structural_component": gen_struct_loss,
            "generator_ca_component": gen_ca_loss,
            "oncology": disc_output["oncology"],
            "oncology_disc_loss": disc_output["oncology_disc_loss"],
            "structural_disc_loss": disc_output["structural_disc_loss"],
            "ca_disc_loss": disc_output["ca_disc_loss"],
            "combined_discriminator_loss": disc_output["combined_discriminator_loss"],
            "safety_scores": disc_output["safety_score"],
            "passes_gate": disc_output["passes_safety_gate"],
        }
