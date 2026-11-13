"""Shared helpers for the 2026-11-11 overnight experiments.

Reuses the project's data/model/metric modules unchanged. Nothing here writes outside
experiments/overnight_20261111.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_DIR = EXP_DIR.parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from evaluation import OFFICIAL_EVAL  # noqa: E402
from models import build_model  # noqa: E402

DATA_ROOT = Path("/mnt/hairseg-v1-10k")
DL_CKPT = PROJECT_DIR / "runs/deeplabv3plus_full_20261111/checkpoints/best.pt"
UPP_CKPT = PROJECT_DIR / "runs/unetplusplus_full_20261111/checkpoints/best.pt"
# Official re-evaluation results of the existing checkpoints (reference numbers).
UPP_VAL_JF = 0.8488661735262093
DL_VAL_JF = 0.8408829325520546


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_determinism(seed: int = 2026) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_model(path: Path) -> tuple[torch.nn.Module, dict]:
    """Load a train.py-format checkpoint read-only (same as final_test_eval.py)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]["config"]["model"]
    model = build_model(ckpt["config"]["model_name"], encoder_name=cfg["encoder"], encoder_weights=None, classes=cfg["classes"])
    model.load_state_dict(ckpt["model"], strict=True)
    model = model.cuda().eval()
    model.requires_grad_(False)
    info = {"path": str(path), "model_name": ckpt["config"]["model_name"], "epoch": ckpt["epoch"],
            "best_validation_jf": float(ckpt["best_validation_jf"])}
    del ckpt
    return model, info


def manifest_rows(split: str) -> list[dict]:
    with (DATA_ROOT / "manifest.csv").open(encoding="utf-8", newline="") as h:
        return [r for r in csv.DictReader(h) if r["split"] == split]


def load_split(split: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Images (N,H,W,3 uint8) and GT label maps (N,H,W uint8) in manifest order."""
    from PIL import Image
    rows = manifest_rows(split)
    ids = [r["id"] for r in rows]
    imgs = np.stack([np.asarray(Image.open(DATA_ROOT / r["image"]).convert("RGB")) for r in rows])
    gts = np.stack([np.asarray(Image.open(DATA_ROOT / r["mask"])) for r in rows])
    return ids, imgs, gts


@torch.inference_mode()
def predict_probs(model: torch.nn.Module, imgs: np.ndarray, flip: bool, batch_size: int = 4) -> tuple[np.ndarray, float]:
    """Softmax probabilities (N,3,H,W) float16, preprocessing identical to final_test_eval.py.

    flip=True returns the horizontal-flip prediction mapped back to the original frame.
    Returns (probs, seconds of GPU inference).
    """
    mean = IMAGENET_MEAN.unsqueeze(0).cuda()
    std = IMAGENET_STD.unsqueeze(0).cuda()
    out = np.empty((len(imgs), 3, imgs.shape[1], imgs.shape[2]), np.float16)
    secs = 0.0
    for b in range(0, len(imgs), batch_size):
        x = torch.from_numpy(imgs[b:b + batch_size]).permute(0, 3, 1, 2).float().cuda().div_(255.0)
        x = (x - mean) / std
        torch.cuda.synchronize()
        t = time.perf_counter()
        if flip:
            x = torch.flip(x, dims=[3])
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(x)
        p = logits.float().softmax(1)
        if flip:
            p = torch.flip(p, dims=[3])
        torch.cuda.synchronize()
        secs += time.perf_counter() - t
        out[b:b + batch_size] = p.half().cpu().numpy()
    return out, secs


def decide(probs: np.ndarray, rule: str = "argmax", threshold: float = 0.5) -> np.ndarray:
    """probs (N,3,H,W) -> bool hair masks (N,H,W)."""
    if rule == "argmax":
        return probs.argmax(1) == 2
    if rule == "threshold":
        return probs[:, 2] > threshold
    raise ValueError(rule)


def postprocess(mask: np.ndarray, min_component: int = 0, fill_holes: int = 0) -> np.ndarray:
    """Remove hair components smaller than min_component px; fill enclosed holes smaller than fill_holes px."""
    m = mask
    if min_component > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        small = np.where(stats[1:, cv2.CC_STAT_AREA] < min_component)[0] + 1
        if len(small):
            m = m & ~np.isin(lab, small)
    if fill_holes > 0:
        inv = (~m).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        h, w = m.shape
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist())
        holes = [k for k in range(1, n) if k not in border and stats[k, cv2.CC_STAT_AREA] < fill_holes]
        if holes:
            m = m | np.isin(lab, holes)
    return m


def score(gts: np.ndarray, preds: np.ndarray) -> tuple[dict, list[dict]]:
    """Official per-image jf3-v1 scoring (same call evaluate() makes), averaged per image."""
    rows = []
    for g, p in zip(gts, preds):
        jf, j, f = OFFICIAL_EVAL.jf_score(g, p, labels="hairseg", return_parts=True)
        rows.append({"jf": jf, "j": j, "f": f})
    agg = {k: statistics.fmean(r[k] for r in rows) for k in ("j", "f", "jf")}
    return agg, rows


class Pipeline:
    """Inference pipeline: weighted softmax ensemble (+ optional flip TTA), decision rule, post-processing."""

    def __init__(self, members: list[tuple[str, float]], flip: bool, rule: str = "argmax", threshold: float = 0.5,
                 min_component: int = 0, fill_holes: int = 0):
        self.spec = {"members": [[str(p), w] for p, w in members], "flip": flip, "rule": rule, "threshold": threshold,
                     "min_component": min_component, "fill_holes": fill_holes}
        self.models = [(load_model(Path(p))[0], w) for p, w in members]
        self.mean = IMAGENET_MEAN.unsqueeze(0).cuda()
        self.std = IMAGENET_STD.unsqueeze(0).cuda()

    @torch.inference_mode()
    def __call__(self, images: list[np.ndarray]) -> list[np.ndarray]:
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().cuda().div_(255.0)
        x = (x - self.mean) / self.std
        total = None
        wsum = sum(w for _, w in self.models)
        for model, w in self.models:
            views = [False, True] if self.spec["flip"] else [False]
            for fl in views:
                xi = torch.flip(x, dims=[3]) if fl else x
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    p = model(xi).float().softmax(1)
                if fl:
                    p = torch.flip(p, dims=[3])
                # identical arithmetic to the cached path: fp16 probs, then averaged in float32
                p = p.half().float() * (w / wsum / len(views))
                total = p if total is None else total + p
        probs = total.cpu().numpy()
        masks = decide(probs, self.spec["rule"], self.spec["threshold"])
        return [postprocess(m, self.spec["min_component"], self.spec["fill_holes"]) for m in masks]


def official_evaluate(pipeline: Pipeline, split: str, name: str, out_dir: Path, save_masks: bool) -> dict:
    dataset = OFFICIAL_EVAL.hairseg(split, data_dir=str(DATA_ROOT), check=True)
    if dataset["warning"]:
        raise RuntimeError(dataset["warning"])
    res = OFFICIAL_EVAL.evaluate(pipeline, name=name, data=dataset, out_dir=str(out_dir), batch_size=4,
                                 save_masks=save_masks, verbose=False)
    if res["n_errors"]:
        raise RuntimeError(f"{res['n_errors']} images failed")
    return res
