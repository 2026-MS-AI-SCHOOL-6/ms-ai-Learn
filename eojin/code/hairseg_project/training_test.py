#!/usr/bin/env python
"""CPU-only contracts for deterministic training data and BatchNorm policy."""

from __future__ import annotations

import torch

from augmentations import DeterministicHairAugmentation, epoch_order, sequence_hash
from train import freeze_batchnorm_running_stats


def main() -> int:
    ids = [f"image_{index:03d}" for index in range(32)]
    order_a = epoch_order(ids, seed=2026, epoch=1)
    order_b = epoch_order(list(reversed(ids)), seed=2026, epoch=1)
    assert order_a == order_b
    assert sequence_hash(order_a) == sequence_hash(order_b)
    assert order_a != epoch_order(ids, seed=2026, epoch=2)

    augmentation = DeterministicHairAugmentation(seed=2026, image_size=512)
    image = torch.linspace(0, 1, 3 * 512 * 512).reshape(3, 512, 512)
    mask = torch.ones((512, 512), dtype=torch.int64)
    image_a, mask_a = augmentation(image.clone(), mask.clone(), image_id="sample", epoch=1)
    image_b, mask_b = augmentation(image.clone(), mask.clone(), image_id="sample", epoch=1)
    assert torch.equal(image_a, image_b)
    assert torch.equal(mask_a, mask_b)
    assert set(mask_a.unique().tolist()) <= {0, 1, 2, 255}
    assert (mask_a == 255).any(), "Affine exterior must be ignore=255"
    assert augmentation.plan_json("sample", 1) == augmentation.plan_json("sample", 1)
    assert augmentation.plan_json("sample", 1) != augmentation.plan_json("sample", 2)

    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4))
    model.train()
    count = freeze_batchnorm_running_stats(model)
    batchnorm = model[1]
    assert count == 1 and not batchnorm.training
    assert batchnorm.weight.requires_grad and batchnorm.bias.requires_grad
    print("Training driver CPU contracts passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
