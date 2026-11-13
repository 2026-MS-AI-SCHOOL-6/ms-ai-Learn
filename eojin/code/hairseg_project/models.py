"""Single source of truth for HairSeg model construction."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "vendor"))

import torch  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402


MODEL_BUILDERS = {
    "deeplabv3plus": smp.DeepLabV3Plus,
    "unetplusplus": smp.UnetPlusPlus,
}


def build_model(
    name: str,
    *,
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    classes: int = 3,
) -> torch.nn.Module:
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[name](
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
