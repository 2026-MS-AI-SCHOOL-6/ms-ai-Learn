#!/usr/bin/env python
"""HairSeg standalone inference (MIRO deployment reference).

Reproduces the selected pipeline of experiments/overnight_20261111 (Test J&F 0.8619):
    p = mean over {U-Net++ x0.7, DeepLabV3+ x0.3} x {original, horizontal flip} of softmax probabilities
    hair = p[class 2] > 0.55
Single-model modes are also available ("upp" = U-Net++ argmax, Test J&F 0.8560; "dl" = DeepLabV3+ argmax, 0.8489).

INPUT CONTRACT (same as training/evaluation; results outside it were never measured):
  * RGB uint8 image, 512x512, head-centred square crop of 1.2x the head's long side (head ~426 px),
    out-of-photo area filled with gray (128,128,128). Use `crop_to_head()` with a face/head box from your detector.
  * Preprocessing: /255, ImageNet mean/std, NO resize inside the model.
OUTPUT: bool mask (512x512), True = hair.  Classes of the network: 0 background, 1 face, 2 hair.

Requires: torch, numpy, pillow, and segmentation_models_pytorch 0.6.0 (bundled in ../code/vendor).
Usage:
  python hairseg_inference.py --images img1.jpg img2.jpg --out out_dir [--mode ensemble|upp|dl] [--device cuda|cpu]
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code" / "vendor"))
import segmentation_models_pytorch as smp  # noqa: E402

MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
BUILDERS = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}
CONFIG = json.loads((HERE / "pipeline_config.json").read_text())


def load_model(ckpt_path: str | Path, device: str) -> torch.nn.Module:
    # Checkpoints are trusted local files written by train.py (contain optimizer/RNG state too).
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    name = ck["config"]["model_name"]; cfg = ck["config"]["config"]["model"]
    model = BUILDERS[name](encoder_name=cfg["encoder"], encoder_weights=None, in_channels=3, classes=cfg["classes"])
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)


class HairSegPipeline:
    def __init__(self, mode: str = "ensemble", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mode = mode
        spec = CONFIG["modes"][mode]
        self.members = [(load_model(ROOT / m["checkpoint"], self.device), float(m["weight"])) for m in spec["members"]]
        self.flip = bool(spec["flip_tta"]); self.rule = spec["rule"]; self.threshold = float(spec.get("threshold", 0.5))
        self.mean = MEAN.to(self.device); self.std = STD.to(self.device)
        self.amp = self.device.startswith("cuda")  # fp16 autocast on GPU, as in evaluation; fp32 on CPU

    @torch.inference_mode()
    def probabilities(self, images: list[np.ndarray]) -> np.ndarray:
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().to(self.device).div_(255.0)
        x = (x - self.mean) / self.std
        views = [False, True] if self.flip else [False]
        wsum = sum(w for _, w in self.members); total = None
        for model, w in self.members:
            for fl in views:
                xi = torch.flip(x, dims=[3]) if fl else x
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.amp):
                    p = model(xi).float().softmax(1)
                if fl:
                    p = torch.flip(p, dims=[3])
                p = p.half().float() * (w / wsum / len(views))  # same arithmetic as the evaluated pipeline
                total = p if total is None else total + p
        return total.cpu().numpy()

    def __call__(self, images: list[np.ndarray]) -> list[np.ndarray]:
        for im in images:
            if im.shape != (512, 512, 3) or im.dtype != np.uint8:
                raise ValueError(f"expected 512x512x3 uint8 (see crop_to_head), got {im.shape} {im.dtype}")
        probs = self.probabilities(images)
        masks = probs.argmax(1) == 2 if self.rule == "argmax" else probs[:, 2] > self.threshold
        return list(masks)


def crop_to_head(image: np.ndarray, head_box: tuple[float, float, float, float], scale: float = 1.2) -> tuple[np.ndarray, dict]:
    """Square crop centred on the head box (x0,y0,x1,y1 of hair+face), side = scale * long side, gray padding,
    resized to 512 (dataset rule: hairseg-v1-10k README). Returns crop and the transform needed to paste back.
    NOTE: the dataset never upscales (scale<=1); upscaled crops are outside the measured conditions."""
    x0, y0, x1, y1 = head_box
    side = scale * max(x1 - x0, y1 - y0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2)); s = int(round(side))
    canvas = np.full((s, s, 3), 128, np.uint8)
    h, w = image.shape[:2]
    sx0, sy0, sx1, sy1 = max(0, left), max(0, top), min(w, left + s), min(h, top + s)
    canvas[sy0 - top:sy1 - top, sx0 - left:sx1 - left] = image[sy0:sy1, sx0:sx1]
    crop = np.asarray(Image.fromarray(canvas).resize((512, 512), Image.BILINEAR))
    return crop, {"left": left, "top": top, "side": s, "upscaled": s < 512}


def paste_back(mask512: np.ndarray, info: dict, out_hw: tuple[int, int]) -> np.ndarray:
    m = np.asarray(Image.fromarray(mask512.astype(np.uint8) * 255).resize((info["side"], info["side"]), Image.BILINEAR)) >= 128
    full = np.zeros(out_hw, bool); l, t, s = info["left"], info["top"], info["side"]
    y0, x0, y1, x1 = max(0, t), max(0, l), min(out_hw[0], t + s), min(out_hw[1], l + s)
    full[y0:y1, x0:x1] = m[y0 - t:y1 - t, x0 - l:x1 - l]
    return full


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="ensemble", choices=list(CONFIG["modes"]))
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    pipe = HairSegPipeline(a.mode, a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for p in a.images:
        im = np.asarray(Image.open(p).convert("RGB"))
        mask = pipe([im])[0]
        Image.fromarray(mask.astype(np.uint8) * 255).save(out / (Path(p).stem + ".png"))
        print(p, "hair px:", int(mask.sum()))
