"""
scRNA-seq encoder for Celery.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeneEmbedding(nn.Module):
    def __init__(
        self,
        n_genes: int,
        embed_dim: int = 256,
        expression_bins: int = 64,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.embed_dim = embed_dim
        self.expression_bins = expression_bins
        self.gene_embedding = nn.Embedding(n_genes + 1, embed_dim, padding_idx=0)
        self.expression_embedding = nn.Embedding(expression_bins + 1, embed_dim)
        self.expression_proj = nn.Linear(1, embed_dim)
        nn.init.trunc_normal_(self.gene_embedding.weight, std=0.02)
        nn.init.trunc_normal_(self.expression_embedding.weight, std=0.02)

    def forward(
        self,
        gene_ids: torch.Tensor,
        expression_values: torch.Tensor,
        expression_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expr_bins = (
            (expression_values.clamp(0, 10) / 10 * self.expression_bins)
            .long()
            .clamp(0, self.expression_bins)
        )
        gene_emb = self.gene_embedding(gene_ids)
        expr_bin_emb = self.expression_embedding(expr_bins)
        expr_cont_emb = self.expression_proj(expression_values.unsqueeze(-1))
        tokens = gene_emb + expr_bin_emb + expr_cont_emb
        return tokens, expression_mask


class MoEFeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        n_experts: int = 8,
        top_k: int = 2,
        ff_mult: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(dim, n_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, dim * ff_mult),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(dim * ff_mult, dim),
                    nn.Dropout(dropout),
                )
                for _ in range(n_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        x_flat = x.reshape(B * L, D)
        router_logits = self.router(x_flat)
        router_probs = F.softmax(router_logits, dim=-1)
        top_k_probs, top_k_indices = router_probs.topk(self.top_k, dim=-1)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        output = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            for expert_idx in range(self.n_experts):
                mask = top_k_indices[:, k] == expert_idx
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_output = self.experts[expert_idx](expert_input)
                    output[mask] += top_k_probs[mask, k].unsqueeze(-1) * expert_output
        return output.reshape(B, L, D)


class ScRNAEncoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_experts: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.moe_ffn = MoEFeedForward(dim, n_experts=n_experts)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        x = residual + self.dropout(attn_out)
        residual = x
        x = self.norm2(x)
        x = residual + self.moe_ffn(x)
        return x


class ScRNAEncoder(nn.Module):
    def __init__(
        self,
        n_genes: int = 3000,
        embed_dim: int = 256,
        context_dim: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        n_experts: int = 8,
        dropout: float = 0.1,
        max_genes_per_cell: int = 2000,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.embed_dim = embed_dim
        self.context_dim = context_dim
        self.max_genes_per_cell = max_genes_per_cell
        self.gene_embedding = GeneEmbedding(n_genes, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.context_norm = nn.LayerNorm(embed_dim)
        self.encoder_blocks = nn.ModuleList(
            [ScRNAEncoderBlock(embed_dim, n_heads, n_experts, dropout) for _ in range(n_layers)]
        )
        self.context_proj = nn.Sequential(
            nn.Linear(embed_dim, context_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(context_dim * 2, context_dim),
        )
        self.oncogenic_head = nn.Sequential(
            nn.Linear(context_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.healthy_head = nn.Sequential(
            nn.Linear(context_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        gene_ids: torch.Tensor,
        expression_values: torch.Tensor,
        expression_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B = gene_ids.shape[0]
        if gene_ids.shape[1] > self.max_genes_per_cell:
            _, top_indices = expression_values.topk(self.max_genes_per_cell, dim=1)
            gene_ids = torch.gather(gene_ids, 1, top_indices)
            expression_values = torch.gather(expression_values, 1, top_indices)
            expression_mask = torch.gather(expression_mask.long(), 1, top_indices).bool()

        gene_tokens, attn_mask = self.gene_embedding(gene_ids, expression_values, expression_mask)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, gene_tokens], dim=1)
        cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=gene_ids.device)
        key_padding_mask = torch.cat([cls_mask, ~attn_mask], dim=1)

        for block in self.encoder_blocks:
            x = block(x, key_padding_mask=key_padding_mask)

        x = self.context_norm(x)
        cls_output = x[:, 0, :]
        context = self.context_proj(cls_output)
        oncogenic_logit = self.oncogenic_head(context).squeeze(-1)
        healthy_logit = self.healthy_head(context).squeeze(-1)
        return {
            "cell_context_embedding": context,
            "oncogenic_logit": oncogenic_logit,
            "healthy_logit": healthy_logit,
            "cls_features": cls_output,
        }
