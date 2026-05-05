"""
Domain Weaver — The core Xenotelomerase generator.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from celery.data.preprocessing.sequence_tokenizer import AA_VOCAB_SIZE
from celery.utils.amino_acid_utils import sample_from_logits

CELL_TYPE_INFERENCE_CONTEXTS: dict[str, dict[str, Any]] = {
    "generic": {
        "cell_type": "generic",
        "oncogenic_sensors": [],
        "healthy_state_markers": ["GAPDH"],
        "activity_window_hours": [6, 12],
        "cofactor": "generic",
        "delivery_route": "IV_default",
    },
    "hematopoietic_stem_cell": {
        "cell_type": "hematopoietic_stem_cell",
        "oncogenic_sensors": [
            "BCR_ABL",
            "FLT3_ITD",
            "MYC",
            "NPM1_mutant",
            "IDH1_R132H",
        ],
        "healthy_state_markers": [
            "CD34",
            "CD38_low",
            "MLLT3",
            "HLF",
        ],
        "activity_window_hours": [12, 24],
        "cofactor": "CD34",
        "delivery_route": "IV_bone_marrow_targeted",
    },
    "intestinal_epithelial": {
        "cell_type": "intestinal_epithelial",
        "oncogenic_sensors": [
            "APC_loss",
            "CTNNB1_active",
            "KRAS_G12D",
            "NFKB1_hyperactive",
            "SMAD4_loss",
        ],
        "healthy_state_markers": [
            "EPCAM",
            "LGR5",
            "OLFM4",
            "CDH1",
        ],
        "activity_window_hours": [2, 4],
        "cofactor": "EPCAM",
        "delivery_route": "oral_acid_resistant_nanocapsule",
    },
}


def _flatten_inference_context(context: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not context:
        return {}
    if isinstance(context.get("inference"), dict):
        return dict(context["inference"])
    return dict(context)


def inference_context_for_cell_type(
    cell_type: str,
    context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    base = dict(
        CELL_TYPE_INFERENCE_CONTEXTS.get(
            cell_type.lower(), CELL_TYPE_INFERENCE_CONTEXTS["generic"]
        )
    )
    override = _flatten_inference_context(context)
    base.update({k: v for k, v in override.items() if v is not None})
    base["cell_type"] = str(base.get("cell_type", cell_type)).lower()
    return base


def build_oncogenic_sensor_conditioning(
    cell_type: str,
    condition_dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    context: Optional[dict[str, Any]] = None,
) -> torch.Tensor:
    """Encode sensor names into a fixed conditioning bias without checkpoint changes."""
    resolved = inference_context_for_cell_type(cell_type, context=context)
    tokens: list[str] = []
    for sensor in resolved.get("oncogenic_sensors", []) or []:
        tokens.append(f"sensor:{sensor}")
    for marker in resolved.get("healthy_state_markers", []) or []:
        tokens.append(f"healthy:{marker}")
    if resolved.get("cofactor"):
        tokens.append(f"cofactor:{resolved['cofactor']}")
    if resolved.get("delivery_route"):
        tokens.append(f"route:{resolved['delivery_route']}")

    bias = torch.zeros(condition_dim, device=device, dtype=torch.float32)
    if not tokens:
        return bias.to(dtype)

    positions = torch.arange(condition_dim, device=device, dtype=torch.float32)
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        phase = (int.from_bytes(digest[:4], "big") / 2**32) * (2.0 * math.pi)
        freq = 1.0 + (int.from_bytes(digest[4:8], "big") % 997) / 997.0 * 7.0
        sign = 1.0 if digest[8] % 2 == 0 else -1.0
        bias = bias + sign * torch.sin((positions + 1.0) / freq + phase)

    bias = bias / max(len(tokens), 1)
    window = resolved.get("activity_window_hours", [6, 12])
    if isinstance(window, (list, tuple)) and len(window) >= 2:
        window_mid = (float(window[0]) + float(window[1])) / 2.0
    else:
        window_mid = 9.0
    scale = 0.05 + 0.10 * min(max(window_mid / 24.0, 0.0), 1.0)
    return (bias * scale).to(dtype)


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 2048, base: int = 10000) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        theta = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("theta", theta)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        positions = torch.arange(seq_len, device=self.theta.device).float()
        freqs = torch.outer(positions, self.theta)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])
        self.max_seq_len = seq_len

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[-2]
        if seq_len > self.cos_cached.shape[2]:
            self._build_cache(seq_len)
        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]
        return q * cos + self.rotate_half(q) * sin, k * cos + self.rotate_half(k) * sin


class ConditionalAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        cond_dim: int,
        n_heads: int = 16,
        ff_mult: int = 4,
        dropout: float = 0.1,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.self_attn_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.self_attn_dropout = nn.Dropout(dropout)
        self.cross_attn_norm = nn.LayerNorm(dim)
        self.cross_q_proj = nn.Linear(dim, dim, bias=False)
        self.cross_k_proj = nn.Linear(cond_dim, dim, bias=False)
        self.cross_v_proj = nn.Linear(cond_dim, dim, bias=False)
        self.cross_out_proj = nn.Linear(dim, dim, bias=False)
        self.cross_attn_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff_gate = nn.Linear(dim, dim * ff_mult * 2)
        self.ff_out = nn.Linear(dim * ff_mult, dim)
        self.ff_dropout = nn.Dropout(dropout)
        self.use_rope = use_rope
        self.rope = RotaryPositionalEmbedding(self.head_dim) if use_rope else None

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        return x.reshape(B, L, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, H, L, Dh = x.shape
        return x.transpose(1, 2).reshape(B, L, H * Dh)

    def masked_self_attention(
        self, x: torch.Tensor, causal_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        Q = self._split_heads(self.q_proj(x))
        K = self._split_heads(self.k_proj(x))
        V = self._split_heads(self.v_proj(x))
        if self.use_rope and self.rope is not None:
            Q, K = self.rope(Q, K)
        scale = self.head_dim**-0.5
        scores = torch.einsum("bhid,bhjd->bhij", Q, K) * scale
        if causal_mask is not None:
            scores = scores.masked_fill(~causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.self_attn_dropout(attn)
        out = torch.einsum("bhij,bhjd->bhid", attn, V)
        return self.out_proj(self._merge_heads(out))

    def cross_attention(self, x: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        if conditioning.dim() == 2:
            conditioning = conditioning.unsqueeze(1)
        Q = self._split_heads(self.cross_q_proj(x))
        K = self._split_heads(self.cross_k_proj(conditioning))
        V = self._split_heads(self.cross_v_proj(conditioning))
        scale = self.head_dim**-0.5
        scores = torch.einsum("bhid,bhjd->bhij", Q, K) * scale
        attn = F.softmax(scores, dim=-1)
        attn = self.cross_attn_dropout(attn)
        out = torch.einsum("bhij,bhjd->bhid", attn, V)
        return self.cross_out_proj(self._merge_heads(out))

    def glu_feedforward(self, x: torch.Tensor) -> torch.Tensor:
        gate_and_val = self.ff_gate(x)
        gate, val = gate_and_val.chunk(2, dim=-1)
        activated = F.silu(gate) * val
        return self.ff_out(self.ff_dropout(activated))

    def forward(
        self,
        x: torch.Tensor,
        conditioning: torch.Tensor,
        causal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.masked_self_attention(self.self_attn_norm(x), causal_mask)
        x = x + self.cross_attention(self.cross_attn_norm(x), conditioning)
        x = x + self.glu_feedforward(self.ff_norm(x))
        return x


class pLDDTHead(nn.Module):
    def __init__(self, dim: int, n_bins: int = 50) -> None:
        super().__init__()
        self.n_bins = n_bins
        self.head = nn.Sequential(
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Linear(128, n_bins),
        )
        self.register_buffer("bin_centers", torch.linspace(1, 99, n_bins))

    def forward(self, residue_features: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.head(residue_features)
        probs = F.softmax(logits, dim=-1)
        scores = (probs * self.bin_centers.unsqueeze(0).unsqueeze(0)).sum(dim=-1)
        return {"plddt_logits": logits, "plddt_scores": scores}


class DomainWeaver(nn.Module):
    def __init__(
        self,
        latent_dim: int = 512,
        condition_dim: int = 512,
        n_heads: int = 16,
        n_layers: int = 12,
        max_seq_len: int = 1200,
        dropout: float = 0.1,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.max_seq_len = max_seq_len
        self.n_heads = n_heads
        self.token_embedding = nn.Embedding(AA_VOCAB_SIZE, latent_dim)
        self.noise_proj = nn.Sequential(
            nn.Linear(latent_dim, condition_dim),
            nn.GELU(),
            nn.Linear(condition_dim, condition_dim),
        )
        self.domain_embedding = nn.Embedding(5, condition_dim)
        self.blocks = nn.ModuleList(
            [
                ConditionalAttentionBlock(
                    dim=latent_dim,
                    cond_dim=condition_dim,
                    n_heads=n_heads,
                    dropout=dropout,
                    use_rope=use_rope,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(latent_dim)
        self.token_head = nn.Linear(latent_dim, AA_VOCAB_SIZE, bias=False)
        self.token_head.weight = self.token_embedding.weight
        self.plddt_head = pLDDTHead(latent_dim)
        self.domain_assignment_head = nn.Linear(latent_dim, 4)
        self.instability_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        nn.init.trunc_normal_(self.token_embedding.weight, std=0.02)
        # token_head shares weights with token_embedding; do not zero both.
        nn.init.trunc_normal_(self.domain_embedding.weight, std=0.02)

    def _build_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
        return torch.tril(mask).unsqueeze(0).unsqueeze(0)

    def forward(
        self,
        input_tokens: torch.Tensor,
        conditioning_vector: torch.Tensor,
        noise_vector: Optional[torch.Tensor] = None,
        domain_id: Optional[int] = None,
        return_intermediates: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, L = input_tokens.shape
        device = input_tokens.device
        x = self.token_embedding(input_tokens)
        if noise_vector is None:
            noise_vector = torch.randn(B, self.latent_dim, device=device)
        noise_emb = self.noise_proj(noise_vector)
        if domain_id is not None:
            domain_ids_tensor = torch.full((B,), domain_id, dtype=torch.long, device=device)
            domain_emb = self.domain_embedding(domain_ids_tensor)
        else:
            domain_emb = torch.zeros(B, self.condition_dim, device=device)
        full_conditioning = conditioning_vector + noise_emb + domain_emb
        causal_mask = self._build_causal_mask(L, device)
        intermediates: list[torch.Tensor] = []
        for block in self.blocks:
            x = block(x, full_conditioning, causal_mask)
            if return_intermediates:
                intermediates.append(x.clone())
        x = self.final_norm(x)
        token_logits = self.token_head(x)
        plddt_output = self.plddt_head(x)
        domain_logits = self.domain_assignment_head(x)
        instability = self.instability_head(x).squeeze(-1)
        output: dict[str, torch.Tensor] = {
            "token_logits": token_logits,
            "plddt_scores": plddt_output["plddt_scores"],
            "plddt_logits": plddt_output["plddt_logits"],
            "domain_assignment_logits": domain_logits,
            "instability_scores": instability,
            "final_hidden_states": x,
        }
        if return_intermediates:
            output["intermediates"] = intermediates
        return output

    @torch.no_grad()
    def generate(
        self,
        conditioning_vector: torch.Tensor,
        noise_vector: Optional[torch.Tensor] = None,
        domain_id: Optional[int] = None,
        max_new_tokens: int = 400,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 0,
    ) -> dict[str, torch.Tensor]:
        from celery.data.preprocessing.sequence_tokenizer import AA_VOCAB

        B = conditioning_vector.shape[0]
        device = conditioning_vector.device
        cls_id = AA_VOCAB["<CLS>"]
        sep_id = AA_VOCAB["<SEP>"]
        generated = torch.full((B, 1), cls_id, dtype=torch.long, device=device)
        all_plddt: list[torch.Tensor] = []
        all_instability: list[torch.Tensor] = []
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            outputs = self.forward(
                input_tokens=generated,
                conditioning_vector=conditioning_vector,
                noise_vector=noise_vector,
                domain_id=domain_id,
            )
            next_token_logits = outputs["token_logits"][:, -1, :]
            next_plddt = outputs["plddt_scores"][:, -1]
            next_instability = outputs["instability_scores"][:, -1]
            next_tokens = sample_from_logits(
                next_token_logits,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            finished = finished | (next_tokens == sep_id)
            next_tokens = torch.where(
                finished,
                torch.full_like(next_tokens, AA_VOCAB["<PAD>"]),
                next_tokens,
            )
            generated = torch.cat([generated, next_tokens.unsqueeze(1)], dim=1)
            all_plddt.append(next_plddt)
            all_instability.append(next_instability)
            if finished.all():
                break

        return {
            "generated_tokens": generated,
            "plddt_scores": torch.stack(all_plddt, dim=1),
            "instability_scores": torch.stack(all_instability, dim=1),
        }
