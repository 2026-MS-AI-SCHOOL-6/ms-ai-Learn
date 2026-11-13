"""Boundary-weighted CE + Dice for HairSeg (three classes, ignore=255).

CE is weighted per pixel: w = 1 + alpha inside a band of +-radius px (Chebyshev) around the
ground-truth hair boundary, normalised by the sum of weights, so alpha=0 reproduces the
project's CrossEntropyDiceLoss exactly. Dice is the project's multiclass_dice_loss, unchanged.
Band pixels near ignore regions are not up-weighted, matching how the official F score drops
boundaries within (tol + 1) px of ignore pixels.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# (copied verbatim from experiments/overnight_20261111/code/boundary_loss.py; only this import line changed)
from losses import IGNORE_INDEX, multiclass_dice_loss


def _dilate(x: torch.Tensor, r: int) -> torch.Tensor:
    # max_pool pads with -inf, so the image border behaves like BORDER_REPLICATE
    return F.max_pool2d(x, kernel_size=2 * r + 1, stride=1, padding=r)


def hair_boundary_band(targets: torch.Tensor, radius: int, ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    """Bool (N,H,W): pixels within `radius` px of the GT hair boundary, away from ignore pixels."""
    hair = targets.eq(2).float().unsqueeze(1)
    ignore = targets.eq(ignore_index).float().unsqueeze(1)
    dil = _dilate(hair, radius)
    ero = 1.0 - _dilate(1.0 - hair, radius)
    band = (dil - ero) > 0.5
    near_ignore = _dilate(ignore, radius + 1) > 0.5
    return (band & ~near_ignore).squeeze(1)


class BoundaryWeightedCEDiceLoss(nn.Module):
    def __init__(self, *, alpha: float, radius: int = 3, ce_weight: float = 1.0, dice_weight: float = 1.0,
                 ignore_index: int = IGNORE_INDEX) -> None:
        super().__init__()
        self.alpha, self.radius = float(alpha), int(radius)
        self.ce_weight, self.dice_weight, self.ignore_index = ce_weight, dice_weight, ignore_index

    def forward(self, logits, targets):
        return self.components(logits, targets)["loss"]

    def components(self, logits: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        valid = targets.ne(self.ignore_index)
        ce_pix = F.cross_entropy(logits, targets, ignore_index=self.ignore_index, reduction="none")
        weights = valid.float()
        if self.alpha:
            band = hair_boundary_band(targets, self.radius, self.ignore_index)
            weights = weights * (1.0 + self.alpha * band.float())
        ce = (ce_pix.float() * weights).sum() / weights.sum().clamp_min(1.0)
        dice = multiclass_dice_loss(logits, targets, ignore_index=self.ignore_index)
        return {"loss": self.ce_weight * ce + self.dice_weight * dice, "ce": ce, "dice": dice}
