"""GAN-style hinge losses (standard adversarial naming)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def hinge_discriminator_loss(real_logit: torch.Tensor, generated_logit: torch.Tensor) -> torch.Tensor:
    loss_real = F.relu(1.0 - real_logit).mean()
    loss_gen = F.relu(1.0 + generated_logit).mean()
    return loss_real + loss_gen


def hinge_generator_loss(generated_logit: torch.Tensor) -> torch.Tensor:
    return -generated_logit.mean()
