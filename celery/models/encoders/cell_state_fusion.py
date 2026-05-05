"""
Cell State Fusion Encoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CELL_TYPE_REGISTRY = {
    "keratinocyte": 0,
    "lung_epithelial": 1,
    "fibroblast": 2,
    "hepatocyte": 3,
    "cardiomyocyte": 4,
    "neuron": 5,
    "astrocyte": 6,
    "endothelial": 7,
    "smooth_muscle": 8,
    "intestinal_epithelial": 9,
    "hematopoietic_stem_cell": 12,
    "pancreatic_beta": 10,
    "renal_tubular": 11,
    "generic": 99,
}
N_CELL_TYPES = 100


class CrossModalAttention(nn.Module):
    def __init__(self, query_dim: int, key_dim: int, out_dim: int, n_heads: int = 8) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads
        if out_dim % n_heads != 0:
            raise ValueError("out_dim must be divisible by n_heads")
        self.q_proj = nn.Linear(query_dim, out_dim)
        self.k_proj = nn.Linear(key_dim, out_dim)
        self.v_proj = nn.Linear(key_dim, out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.scale = self.head_dim**-0.5

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        B, Lq, _ = query.shape
        _, Lkv, _ = key_value.shape
        Q = self.q_proj(query)
        K = self.k_proj(key_value)
        V = self.v_proj(key_value)

        def split_heads(x: torch.Tensor, L: int) -> torch.Tensor:
            return x.reshape(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        Qh = split_heads(Q, Lq)
        Kh = split_heads(K, Lkv)
        Vh = split_heads(V, Lkv)
        scores = torch.einsum("bhid,bhjd->bhij", Qh, Kh) * self.scale
        attn = F.softmax(scores, dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attn, Vh)
        out = out.transpose(1, 2).reshape(B, Lq, -1)
        out = self.out_proj(out)
        if query.shape[-1] == out.shape[-1]:
            return self.norm(out + query)
        return self.norm(out)


class TelomereFeatureEncoder(nn.Module):
    def __init__(self, input_dim: int = 10, output_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, telo_features: torch.Tensor) -> torch.Tensor:
        return self.net(telo_features)


class CellStateFusionEncoder(nn.Module):
    def __init__(
        self,
        scrna_dim: int = 256,
        proteomics_dim: int = 256,
        telo_input_dim: int = 10,
        telo_embed_dim: int = 64,
        cell_type_embed_dim: int = 64,
        fusion_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.fusion_dim = fusion_dim
        self.cell_type_embedding = nn.Embedding(N_CELL_TYPES, cell_type_embed_dim)
        self.telo_encoder = TelomereFeatureEncoder(telo_input_dim, telo_embed_dim)
        self.cross_modal_attn = CrossModalAttention(
            query_dim=proteomics_dim,
            key_dim=scrna_dim,
            out_dim=proteomics_dim,
        )
        total_input_dim = scrna_dim + proteomics_dim + telo_embed_dim + cell_type_embed_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(total_input_dim, fusion_dim * 2),
            nn.LayerNorm(fusion_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
        )
        self.oncogenic_gate = nn.Sequential(
            nn.Linear(fusion_dim + 1, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.Sigmoid(),
        )
        nn.init.trunc_normal_(self.cell_type_embedding.weight, std=0.02)

    def forward(
        self,
        scrna_embedding: torch.Tensor,
        proteomics_embedding: torch.Tensor,
        telomere_features: torch.Tensor,
        cell_type_ids: torch.Tensor,
        oncogenic_score: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cell_type_emb = self.cell_type_embedding(cell_type_ids)
        telo_emb = self.telo_encoder(telomere_features)
        prot_seq = proteomics_embedding.unsqueeze(1)
        scrna_seq = scrna_embedding.unsqueeze(1)
        cross_attended = self.cross_modal_attn(prot_seq, scrna_seq).squeeze(1)
        fused_input = torch.cat([scrna_embedding, cross_attended, telo_emb, cell_type_emb], dim=-1)
        fusion = self.fusion_mlp(fused_input)
        gate_input = torch.cat([fusion, oncogenic_score.unsqueeze(-1)], dim=-1)
        gate = self.oncogenic_gate(gate_input)
        gated_fusion = fusion * (1.0 - oncogenic_score.unsqueeze(-1) * gate)
        return {
            "conditioning_vector": gated_fusion,
            "raw_fusion": fusion,
            "oncogenic_gate_values": gate,
            "cell_type_embedding": cell_type_emb,
        }
