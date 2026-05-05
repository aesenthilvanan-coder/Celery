"""
ESM-2 Protein Language Model wrapper for Celery.

Requires the `fair-esm` package and a successful model weight download.
There is no random or surrogate embedding path: if ESM cannot load, construction fails.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

import esm

logger = logging.getLogger(__name__)

ESM2_MODELS = {
    "8M": ("esm2_t6_8M_UR50D", 320),
    "35M": ("esm2_t12_35M_UR50D", 480),
    "150M": ("esm2_t30_150M_UR50D", 640),
    "650M": ("esm2_t33_650M_UR50D", 1280),
    "3B": ("esm2_t36_3B_UR50D", 2560),
    "15B": ("esm2_t48_15B_UR50D", 5120),
}


def _default_device(device: Optional[str]) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class ESM2Wrapper(nn.Module):
    def __init__(
        self,
        model_size: str = "35M",
        freeze_backbone: bool = True,
        lora_rank: int = 16,
        device: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.model_size = model_size
        self.freeze_backbone = freeze_backbone
        self.lora_rank = lora_rank
        self._device = _default_device(device)

        self._load_esm2(model_size)

        if lora_rank > 0:
            self.lora_adapters = self._build_lora_adapters(lora_rank)
        else:
            self.lora_adapters = None

        self.projection = nn.Linear(self.embed_dim, 512)
        self.projection_norm = nn.LayerNorm(512)

    def _load_esm2(self, model_size: str) -> None:
        model_name, embed_dim = ESM2_MODELS[model_size]
        self.embed_dim = embed_dim
        logger.info("Loading ESM-2 model: %s", model_name)
        self._esm_model, self._alphabet = esm.pretrained.load_model_and_alphabet(model_name)
        self._batch_converter = self._alphabet.get_batch_converter()
        self._esm_model = self._esm_model.to(self._device)
        if self.freeze_backbone:
            for param in self._esm_model.parameters():
                param.requires_grad = False

    def _build_lora_adapters(self, rank: int) -> nn.ModuleDict:
        adapters: dict[str, nn.Module] = {}
        for layer_idx in range(len(self._esm_model.layers)):
            d = self.embed_dim
            adapters[f"layer_{layer_idx}_q_A"] = nn.Linear(d, rank, bias=False)
            adapters[f"layer_{layer_idx}_q_B"] = nn.Linear(rank, d, bias=False)
            adapters[f"layer_{layer_idx}_v_A"] = nn.Linear(d, rank, bias=False)
            adapters[f"layer_{layer_idx}_v_B"] = nn.Linear(rank, d, bias=False)
            nn.init.zeros_(adapters[f"layer_{layer_idx}_q_B"].weight)
            nn.init.zeros_(adapters[f"layer_{layer_idx}_v_B"].weight)
            nn.init.kaiming_uniform_(adapters[f"layer_{layer_idx}_q_A"].weight)
            nn.init.kaiming_uniform_(adapters[f"layer_{layer_idx}_v_A"].weight)
        return nn.ModuleDict(adapters)

    def encode_sequences(
        self,
        sequences: list[str],
        return_contacts: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_labels = [(str(i), seq) for i, seq in enumerate(sequences)]
        batch_tokens = self._batch_converter(batch_labels)[2].to(self._device)

        with torch.set_grad_enabled(not self.freeze_backbone):
            results = self._esm_model(
                batch_tokens,
                repr_layers=[self._esm_model.num_layers],
                return_contacts=return_contacts,
            )

        residue_embeddings = results["representations"][self._esm_model.num_layers]
        padding_mask = (batch_tokens != self._alphabet.padding_idx).float()
        seq_lens = padding_mask.sum(dim=1, keepdim=True)
        sequence_embeddings = (residue_embeddings * padding_mask.unsqueeze(-1)).sum(dim=1) / seq_lens
        out: dict[str, torch.Tensor] = {
            "residue_embeddings": residue_embeddings,
            "sequence_embeddings": sequence_embeddings,
            "logits": results["logits"],
        }
        if return_contacts and "contacts" in results:
            out["contacts"] = results["contacts"]
        return out

    def forward(self, sequences: list[str]) -> dict[str, torch.Tensor]:
        encoded = self.encode_sequences(sequences)
        residue_proj = self.projection_norm(self.projection(encoded["residue_embeddings"]))
        seq_proj = self.projection_norm(self.projection(encoded["sequence_embeddings"]))
        return {
            "residue_embeddings_projected": residue_proj,
            "sequence_embeddings_projected": seq_proj,
            "residue_embeddings_raw": encoded["residue_embeddings"],
            "sequence_embeddings_raw": encoded["sequence_embeddings"],
            "logits": encoded["logits"],
        }
