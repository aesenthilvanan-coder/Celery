"""
Combined training loss for the Celery cGAN system.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossComponents:
    reconstruction_loss: torch.Tensor
    plddt_loss: torch.Tensor
    domain_assignment_loss: torch.Tensor
    idp_profile_loss: torch.Tensor
    generator_adversarial_loss: torch.Tensor
    safety_regularization_loss: torch.Tensor
    total_generator_loss: torch.Tensor
    oncology_disc_loss: torch.Tensor
    structural_disc_loss: torch.Tensor
    ca_disc_loss: torch.Tensor
    total_discriminator_loss: torch.Tensor


class pLDDTLoss(nn.Module):
    DOMAIN_TARGETS = {
        0: {"min": 80.0, "max": 100.0, "weight": 1.5},
        1: {"min": 0.0, "max": 35.0, "weight": 2.0},
        2: {"min": 60.0, "max": 90.0, "weight": 1.2},
        3: {"min": 40.0, "max": 65.0, "weight": 1.0},
    }

    def forward(
        self,
        predicted_plddt: torch.Tensor,
        domain_assignments: torch.Tensor,
        target_plddt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if target_plddt is not None:
            return F.mse_loss(predicted_plddt / 100.0, target_plddt / 100.0)

        total_loss = torch.zeros((), device=predicted_plddt.device, dtype=predicted_plddt.dtype)
        for domain_id, targets in self.DOMAIN_TARGETS.items():
            domain_mask = domain_assignments == domain_id
            if not domain_mask.any():
                continue
            domain_plddt = predicted_plddt[domain_mask]
            below_min = F.relu(targets["min"] - domain_plddt)
            above_max = F.relu(domain_plddt - targets["max"])
            domain_loss = (below_min + above_max).mean() * targets["weight"]
            total_loss = total_loss + domain_loss
        return total_loss


class IDPProfileLoss(nn.Module):
    IDP_TARGET_COMPOSITION = {
        "E": 0.12,
        "S": 0.10,
        "K": 0.09,
        "G": 0.08,
        "R": 0.08,
        "Q": 0.07,
        "D": 0.06,
        "A": 0.06,
        "T": 0.05,
        "P": 0.05,
        "N": 0.04,
        "M": 0.03,
        "H": 0.03,
        "V": 0.03,
        "L": 0.03,
        "I": 0.02,
        "F": 0.02,
        "Y": 0.02,
        "W": 0.01,
        "C": 0.005,
    }

    def __init__(self) -> None:
        super().__init__()
        aa_order = "ARNDCQEGHILKMFPSTWYV"
        target_list = [self.IDP_TARGET_COMPOSITION.get(aa, 0.02) for aa in aa_order]
        self.register_buffer("idp_composition_target", torch.tensor(target_list, dtype=torch.float32))

    def forward(
        self,
        token_logits: torch.Tensor,
        instability_scores: torch.Tensor,
        domain_assignments: torch.Tensor,
    ) -> torch.Tensor:
        domain_b_mask = domain_assignments == 1
        if not domain_b_mask.any():
            return torch.zeros((), device=token_logits.device, dtype=token_logits.dtype)

        domain_b_instability = instability_scores[domain_b_mask]
        instability_loss = F.relu(0.7 - domain_b_instability).mean()

        domain_b_logits = token_logits[domain_b_mask]
        domain_b_probs = F.softmax(domain_b_logits, dim=-1)
        canonical_probs = domain_b_probs[:, 5:25].mean(dim=0)
        canonical_probs = canonical_probs / (canonical_probs.sum() + 1e-8)
        composition_loss = F.kl_div(
            torch.log(canonical_probs + 1e-8),
            self.idp_composition_target,
            reduction="sum",
        )
        return instability_loss + 0.1 * composition_loss


class SafetyRegularizationLoss(nn.Module):
    def forward(
        self,
        token_logits: torch.Tensor,
        domain_assignments: torch.Tensor,
        oncology_disc_output: dict,
        plddt_scores: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        vuln_map = oncology_disc_output.get("vulnerability_map")
        if vuln_map is not None:
            domain_ac_mask = (domain_assignments == 0) | (domain_assignments == 2)
            if domain_ac_mask.any():
                oncogenic_motif_loss = vuln_map[domain_ac_mask].mean()
            else:
                oncogenic_motif_loss = torch.zeros((), device=token_logits.device)
        else:
            oncogenic_motif_loss = torch.zeros((), device=token_logits.device)

        domain_a_mask = domain_assignments == 0
        if domain_a_mask.any():
            domain_a_plddt = plddt_scores[domain_a_mask]
            structure_loss = F.relu(80.0 - domain_a_plddt).mean() / 100.0
        else:
            structure_loss = torch.zeros((), device=token_logits.device)

        total_safety_loss = 2.0 * oncogenic_motif_loss + 1.0 * structure_loss
        return {
            "safety_regularization_loss": total_safety_loss,
            "oncogenic_motif_loss": oncogenic_motif_loss,
            "structure_consistency_loss": structure_loss,
        }


class CombinedGeneratorLoss(nn.Module):
    def __init__(
        self,
        reconstruction_weight: float = 1.0,
        plddt_weight: float = 0.5,
        domain_assignment_weight: float = 0.3,
        idp_weight: float = 0.8,
        adversarial_weight: float = 1.0,
        safety_weight: float = 2.0,
    ) -> None:
        super().__init__()
        self.reconstruction_weight = reconstruction_weight
        self.plddt_weight = plddt_weight
        self.domain_assignment_weight = domain_assignment_weight
        self.idp_weight = idp_weight
        self.adversarial_weight = adversarial_weight
        self.safety_weight = safety_weight
        self.plddt_loss_fn = pLDDTLoss()
        self.idp_loss_fn = IDPProfileLoss()
        self.safety_loss_fn = SafetyRegularizationLoss()

    def forward(
        self,
        generator_output: dict,
        target_tokens: torch.Tensor,
        domain_assignments: torch.Tensor,
        discriminator_adv_output: dict,
        target_plddt: Optional[torch.Tensor] = None,
    ) -> LossComponents:
        token_logits = generator_output["token_logits"]
        plddt_scores = generator_output["plddt_scores"]
        domain_logits = generator_output["domain_assignment_logits"]
        instability_scores = generator_output["instability_scores"]
        B, L, V = token_logits.shape
        device = token_logits.device

        recon_loss = F.cross_entropy(
            token_logits.reshape(B * L, V),
            target_tokens.reshape(B * L),
            ignore_index=0,
        )
        plddt_loss = self.plddt_loss_fn(plddt_scores, domain_assignments, target_plddt)
        domain_loss = F.cross_entropy(
            domain_logits.reshape(B * L, 4),
            domain_assignments.reshape(B * L),
            ignore_index=-1,
        )
        idp_loss = self.idp_loss_fn(token_logits, instability_scores, domain_assignments)
        adv_loss = discriminator_adv_output.get(
            "generator_adversarial_loss",
            torch.zeros((), device=device),
        )
        safety_terms = self.safety_loss_fn(
            token_logits,
            domain_assignments,
            discriminator_adv_output.get("oncology", {}),
            plddt_scores,
        )
        safety_reg_loss = safety_terms["safety_regularization_loss"]
        total_loss = (
            self.reconstruction_weight * recon_loss
            + self.plddt_weight * plddt_loss
            + self.domain_assignment_weight * domain_loss
            + self.idp_weight * idp_loss
            + self.adversarial_weight * adv_loss
            + self.safety_weight * safety_reg_loss
        )
        z = torch.zeros((), device=device)
        return LossComponents(
            reconstruction_loss=recon_loss,
            plddt_loss=plddt_loss,
            domain_assignment_loss=domain_loss,
            idp_profile_loss=idp_loss,
            generator_adversarial_loss=adv_loss,
            safety_regularization_loss=safety_reg_loss,
            total_generator_loss=total_loss,
            oncology_disc_loss=discriminator_adv_output.get("oncology_disc_loss", z),
            structural_disc_loss=discriminator_adv_output.get("structural_disc_loss", z),
            ca_disc_loss=discriminator_adv_output.get("ca_disc_loss", z),
            total_discriminator_loss=discriminator_adv_output.get("combined_discriminator_loss", z),
        )
