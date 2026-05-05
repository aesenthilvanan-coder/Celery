"""Domain A (catalytic core) — thin wrapper over DomainWeaver with domain_id=0."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from celery.models.generator.domain_weaver import DomainWeaver


class DomainAGenerator(nn.Module):
    def __init__(self, weaver: DomainWeaver) -> None:
        super().__init__()
        self.weaver = weaver

    def forward(
        self,
        tokens: torch.Tensor,
        conditioning: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        return self.weaver(tokens, conditioning, noise_vector=noise, domain_id=0)
