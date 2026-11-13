"""Multiclass segmentation losses with exact ignore-label masking."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


IGNORE_INDEX = 255


def multiclass_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Soft multiclass Dice loss; ignored pixels enter neither side of Dice."""
    if logits.ndim != 4 or targets.ndim != 3:
        raise ValueError(f"Expected logits NCHW and targets NHW, got {logits.shape}, {targets.shape}")
    if logits.shape[0] != targets.shape[0] or logits.shape[2:] != targets.shape[1:]:
        raise ValueError(f"Logits/target shapes do not align: {logits.shape}, {targets.shape}")

    valid = targets.ne(ignore_index)
    safe_targets = targets.masked_fill(~valid, 0)

    valid_channels = valid.unsqueeze(1)
    probabilities = logits.float().softmax(dim=1) * valid_channels
    one_hot = F.one_hot(safe_targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2)
    one_hot = one_hot.to(dtype=probabilities.dtype) * valid_channels

    reduce_dims = (0, 2, 3)
    intersection = (probabilities * one_hot).sum(dim=reduce_dims)
    denominator = probabilities.sum(dim=reduce_dims) + one_hot.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


class CrossEntropyDiceLoss(nn.Module):
    """Weighted sum of cross entropy and soft Dice, both ignoring label 255."""

    def __init__(
        self,
        *,
        ignore_index: int = IGNORE_INDEX,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.components(logits, targets)["loss"]

    def components(self, logits: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        ce = F.cross_entropy(logits, targets, ignore_index=self.ignore_index)
        dice = multiclass_dice_loss(logits, targets, ignore_index=self.ignore_index)
        return {"loss": self.ce_weight * ce + self.dice_weight * dice, "ce": ce, "dice": dice}
