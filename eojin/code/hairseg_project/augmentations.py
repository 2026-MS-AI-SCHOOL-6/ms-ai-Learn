"""Stateless, reproducible HairSeg training augmentation."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


@dataclass(frozen=True)
class AugmentationPlan:
    horizontal_flip: bool
    angle: float
    translate_x: int
    translate_y: int
    scale: float
    brightness: float
    contrast: float
    saturation: float
    hue: float
    color_order: tuple[str, ...]
    blur: bool
    blur_sigma: float
    noise: bool
    noise_seed: int


def _seed(namespace: str, seed: int, epoch: int, image_id: str) -> int:
    token = f"{namespace}:{seed}:{epoch}:{image_id}".encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "big")


def epoch_order(image_ids: list[str], *, seed: int, epoch: int) -> list[str]:
    return sorted(
        image_ids,
        key=lambda image_id: hashlib.sha256(
            f"order:{seed}:{epoch}:{image_id}".encode()
        ).digest(),
    )


def sequence_hash(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode())
        digest.update(b"\0")
    return digest.hexdigest()


class DeterministicHairAugmentation:
    def __init__(self, seed: int = 2026, image_size: int = 512) -> None:
        self.seed = seed
        self.image_size = image_size

    def plan(self, image_id: str, epoch: int) -> AugmentationPlan:
        rng = random.Random(_seed("augmentation", self.seed, epoch, image_id))
        order = ["brightness", "contrast", "saturation", "hue"]
        rng.shuffle(order)
        return AugmentationPlan(
            horizontal_flip=rng.random() < 0.5,
            angle=rng.uniform(-10.0, 10.0),
            translate_x=round(rng.uniform(-0.05, 0.05) * self.image_size),
            translate_y=round(rng.uniform(-0.05, 0.05) * self.image_size),
            scale=rng.uniform(0.90, 1.10),
            brightness=rng.uniform(0.85, 1.15),
            contrast=rng.uniform(0.85, 1.15),
            saturation=rng.uniform(0.85, 1.15),
            hue=rng.uniform(-0.03, 0.03),
            color_order=tuple(order),
            blur=rng.random() < 0.1,
            blur_sigma=rng.uniform(0.1, 1.0),
            noise=rng.random() < 0.1,
            noise_seed=_seed("noise", self.seed, epoch, image_id),
        )

    def plan_json(self, image_id: str, epoch: int) -> str:
        return json.dumps(asdict(self.plan(image_id, epoch)), sort_keys=True, separators=(",", ":"))

    def plan_hash(self, image_ids: list[str], epoch: int) -> str:
        return sequence_hash([f"{image_id}:{self.plan_json(image_id, epoch)}" for image_id in image_ids])

    def __call__(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        *,
        image_id: str,
        epoch: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        plan = self.plan(image_id, epoch)
        if plan.horizontal_flip:
            image = TF.hflip(image)
            mask = TF.hflip(mask.unsqueeze(0)).squeeze(0)
        affine = {
            "angle": plan.angle,
            "translate": [plan.translate_x, plan.translate_y],
            "scale": plan.scale,
            "shear": [0.0, 0.0],
        }
        image = TF.affine(
            image,
            **affine,
            interpolation=InterpolationMode.BILINEAR,
            fill=[128.0 / 255.0] * 3,
        )
        mask = TF.affine(
            mask.unsqueeze(0),
            **affine,
            interpolation=InterpolationMode.NEAREST,
            fill=[255],
        ).squeeze(0)
        adjustments = {
            "brightness": lambda value: TF.adjust_brightness(value, plan.brightness),
            "contrast": lambda value: TF.adjust_contrast(value, plan.contrast),
            "saturation": lambda value: TF.adjust_saturation(value, plan.saturation),
            "hue": lambda value: TF.adjust_hue(value, plan.hue),
        }
        for name in plan.color_order:
            image = adjustments[name](image)
        if plan.blur:
            image = TF.gaussian_blur(image, kernel_size=[3, 3], sigma=[plan.blur_sigma, plan.blur_sigma])
        if plan.noise:
            generator = torch.Generator(device="cpu").manual_seed(plan.noise_seed)
            noise = torch.randn(image.shape, generator=generator, dtype=image.dtype) * 0.02
            image = image + noise
        return image.clamp_(0.0, 1.0), mask.to(torch.int64)
