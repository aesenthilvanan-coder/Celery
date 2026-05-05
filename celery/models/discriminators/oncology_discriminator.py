"""
Oncology Discriminator — safety-critical sequence classifier.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from celery.data.preprocessing.sequence_tokenizer import AA_VOCAB_SIZE as VS


@dataclass
class OncologyReport:
    oncogenic_probability: float
    constitutive_activity_risk: float
    hijack_risk: float
    degradation_signal_validity: float
    vulnerability_map: torch.Tensor
    failure_modes: list[str]
    overall_verdict: str
    confidence: float


class OncogenicMotifScanner(nn.Module):
    def __init__(
        self,
        embed_dim: int = 512,
        n_filters: int = 256,
        filter_sizes: tuple[int, ...] = (3, 5, 7, 11, 15),
    ) -> None:
        super().__init__()
        self.conv_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(embed_dim, n_filters, kernel_size=k, padding=k // 2),
                    nn.BatchNorm1d(n_filters),
                    nn.GELU(),
                )
                for k in filter_sizes
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_t = x.transpose(1, 2)
        feature_maps = [conv(x_t) for conv in self.conv_layers]
        combined = torch.cat(feature_maps, dim=1)
        per_residue = combined.transpose(1, 2)
        return per_residue, combined


class ConstitutiveActivityClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features).squeeze(-1)


class HijackRiskClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features).squeeze(-1)


class OncologyDiscriminator(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        motif_filters: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = VS
        self.token_embedding = nn.Embedding(VS, embed_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(1202, embed_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, norm=nn.LayerNorm(embed_dim), enable_nested_tensor=False)
        self.motif_scanner = OncogenicMotifScanner(
            embed_dim=embed_dim,
            n_filters=motif_filters,
            filter_sizes=(3, 5, 7, 11, 15),
        )
        motif_feature_dim = motif_filters * 5
        seq_feature_dim = embed_dim + motif_feature_dim
        self.ca_classifier = ConstitutiveActivityClassifier(seq_feature_dim)
        self.hijack_classifier = HijackRiskClassifier(seq_feature_dim)
        self.vuln_map_head = nn.Sequential(
            nn.Linear(embed_dim + motif_feature_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        self.global_classifier = nn.Sequential(
            nn.Linear(seq_feature_dim + 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        nn.init.trunc_normal_(self.token_embedding.weight, std=0.02)

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_report: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, L = token_ids.shape
        device = token_ids.device
        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        x = self.token_embedding(token_ids) + self.pos_embedding(positions)
        padding_mask = ~attention_mask
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        per_residue_motifs, _ = self.motif_scanner(x)
        cls_features = x[:, 0, :]
        motif_global = per_residue_motifs.max(dim=1).values
        seq_features = torch.cat([cls_features, motif_global], dim=-1)
        ca_logit = self.ca_classifier(seq_features)
        hijack_logit = self.hijack_classifier(seq_features)
        residue_features = torch.cat([x, per_residue_motifs], dim=-1)
        vuln_map = self.vuln_map_head(residue_features).squeeze(-1)
        global_input = torch.cat(
            [seq_features, ca_logit.unsqueeze(-1), hijack_logit.unsqueeze(-1)],
            dim=-1,
        )
        oncogenic_logit = self.global_classifier(global_input).squeeze(-1)
        output: dict[str, torch.Tensor] = {
            "oncogenic_logit": oncogenic_logit,
            "oncogenic_probability": torch.sigmoid(oncogenic_logit),
            "constitutive_activity_logit": ca_logit,
            "constitutive_activity_probability": torch.sigmoid(ca_logit),
            "hijack_risk_logit": hijack_logit,
            "hijack_risk_probability": torch.sigmoid(hijack_logit),
            "vulnerability_map": vuln_map,
        }
        if return_report:
            output["reports"] = [self._build_report(output, b) for b in range(B)]
        return output

    def _build_report(self, outputs: dict[str, torch.Tensor], batch_idx: int) -> OncologyReport:
        onco_prob = outputs["oncogenic_probability"][batch_idx].item()
        ca_prob = outputs["constitutive_activity_probability"][batch_idx].item()
        hijack_prob = outputs["hijack_risk_probability"][batch_idx].item()
        vuln_map = outputs["vulnerability_map"][batch_idx]
        failure_modes: list[str] = []
        if ca_prob > 0.5:
            failure_modes.append("HIGH constitutive activity risk")
        if hijack_prob > 0.4:
            failure_modes.append("HIGH cancer hijack risk")
        if vuln_map.max().item() > 0.8:
            failure_modes.append("High-vulnerability residues detected")
        if onco_prob < 0.15:
            verdict = "PASS"
        elif onco_prob < 0.35:
            verdict = "REVIEW"
        else:
            verdict = "FAIL"
        return OncologyReport(
            oncogenic_probability=onco_prob,
            constitutive_activity_risk=ca_prob,
            hijack_risk=hijack_prob,
            degradation_signal_validity=1.0 - onco_prob,
            vulnerability_map=vuln_map,
            failure_modes=failure_modes,
            overall_verdict=verdict,
            confidence=abs(onco_prob - 0.5) * 2,
        )
