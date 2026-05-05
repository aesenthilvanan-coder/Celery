"""
Constitutive activity discriminator (standalone head for GAN losses).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from celery.data.preprocessing.sequence_tokenizer import AA_VOCAB_SIZE as VS


class ConstitutiveActivityDiscriminator(nn.Module):
    def __init__(self, embed_dim: int = 256, hidden_dim: int = 256) -> None:
        super().__init__()
        self.embed = nn.Embedding(VS, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, token_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.embed(token_ids)
        lengths = attention_mask.long().sum(dim=1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, h = self.gru(packed)
        h = torch.cat([h[0], h[1]], dim=-1)
        ca_logit = self.head(h).squeeze(-1)
        return {"ca_logit": ca_logit, "ca_probability": torch.sigmoid(ca_logit)}
