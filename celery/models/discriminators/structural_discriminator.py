"""
Structural discriminator — sequence-level fold plausibility proxy.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from celery.data.preprocessing.sequence_tokenizer import AA_VOCAB_SIZE as VS


class StructuralDiscriminator(nn.Module):
    def __init__(self, embed_dim: int = 256, hidden_dim: int = 256) -> None:
        super().__init__()
        self.embed = nn.Embedding(VS, embed_dim, padding_idx=0)
        self.encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_dim, 1)
        self.aggregation_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        self.domain_interference_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        plddt_scores: Optional[torch.Tensor] = None,
        domain_assignments: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        x = self.embed(token_ids)
        mask = attention_mask.float().unsqueeze(-1)
        pooled = (x * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)
        if plddt_scores is not None:
            L = min(plddt_scores.shape[1], attention_mask.shape[1])
            p = plddt_scores[:, :L]
            am = attention_mask[:, :L].float()
            plddt_mean = (p * am).sum(dim=1) / (am.sum(dim=1) + 1e-6)
            pooled = pooled + torch.tanh(plddt_mean.unsqueeze(-1)) * 0.1
        h = self.encoder(pooled)
        cls_features = h
        logit = self.head(h).squeeze(-1)
        validity = torch.sigmoid(logit)
        aggregation_risk = self.aggregation_head(cls_features).squeeze(-1)
        domain_interference_risk = self.domain_interference_head(cls_features).squeeze(-1)
        target = torch.ones_like(logit)
        disc_loss = F.binary_cross_entropy_with_logits(logit, target)
        return {
            "structural_validity_score": validity,
            "aggregation_risk": aggregation_risk,
            "domain_interference_risk": domain_interference_risk,
            "discriminator_loss": disc_loss,
            "structural_logit": logit,
        }
