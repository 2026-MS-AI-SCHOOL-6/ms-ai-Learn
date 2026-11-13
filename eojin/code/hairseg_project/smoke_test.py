#!/usr/bin/env python
"""Measure full training-step memory and time without touching the test split."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
VENDOR_DIR = PROJECT_DIR / "vendor"
sys.path.insert(0, str(VENDOR_DIR))

import torch  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402

from data import build_loader  # noqa: E402
from losses import CrossEntropyDiceLoss, IGNORE_INDEX  # noqa: E402


MODEL_BUILDERS = {
    "deeplabv3plus": smp.DeepLabV3Plus,
    "unetplusplus": smp.UnetPlusPlus,
}
OOM_EXIT_CODE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODEL_BUILDERS))
    parser.add_argument("--data-root", default="/mnt/hairseg-v1-10k")
    parser.add_argument("--batch-size", type=int, default=4, choices=(1, 2, 4))
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measure-steps", type=int, default=20)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--output-dir", default=str(PROJECT_DIR / "reports"))
    args = parser.parse_args()
    if args.warmup_steps < 0 or args.measure_steps < 1 or args.workers < 0:
        parser.error("warmup-steps/workers must be nonnegative and measure-steps must be positive")
    return args


def make_model(name: str) -> torch.nn.Module:
    return MODEL_BUILDERS[name](
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=3,
    )


def parameter_counts(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def next_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def train_step(model, images, masks, criterion, optimizer, scaler) -> float:
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(images)
        loss = criterion(logits, masks)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return float(loss.detach())


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this smoke test requires a CUDA GPU")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    dataset, loader = build_loader(
        args.data_root,
        split="train",
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
    )
    model = make_model(args.model).to(device).train()
    total_parameters, trainable_parameters = parameter_counts(model)
    criterion = CrossEntropyDiceLoss(
        ignore_index=IGNORE_INDEX,
        ce_weight=args.ce_weight,
        dice_weight=args.dice_weight,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    iterator = iter(loader)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    free_before, total_vram = torch.cuda.mem_get_info(device)
    losses: list[float] = []
    times: list[float] = []

    try:
        for step in range(args.warmup_steps + args.measure_steps):
            (images, masks), iterator = next_batch(iterator, loader)
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            loss = train_step(model, images, masks, criterion, optimizer, scaler)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            if step >= args.warmup_steps:
                times.append(elapsed)
                losses.append(loss)
    except torch.OutOfMemoryError as error:
        payload = {
            "status": "oom",
            "model": args.model,
            "batch_size": args.batch_size,
            "error": str(error),
            "retry_batch_sizes": [size for size in (2, 1) if size < args.batch_size],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2), file=sys.stderr)
        return OOM_EXIT_CODE

    free_after, _ = torch.cuda.mem_get_info(device)
    mean_step = statistics.fmean(times)
    steps_per_epoch = math.ceil(len(dataset) / args.batch_size)
    result = {
        "status": "ok",
        "made_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "encoder": "resnet34",
        "encoder_weights": "imagenet",
        "classes": 3,
        "image_size": [512, 512],
        "dataset_split": "train",
        "dataset_size": len(dataset),
        "ignore_index": IGNORE_INDEX,
        "loss": {
            "name": "cross_entropy_plus_multiclass_dice",
            "ce_weight": args.ce_weight,
            "dice_weight": args.dice_weight,
        },
        "optimizer": "AdamW",
        "amp": "fp16",
        "batch_size": args.batch_size,
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.measure_steps,
        "parameters_total": total_parameters,
        "parameters_trainable": trainable_parameters,
        "gpu_name": torch.cuda.get_device_name(device),
        "vram_total_gib": total_vram / 1024**3,
        "vram_free_before_gib": free_before / 1024**3,
        "vram_free_after_gib": free_after / 1024**3,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        "step_seconds_mean": mean_step,
        "step_seconds_median": statistics.median(times),
        "step_seconds_min": min(times),
        "step_seconds_max": max(times),
        "images_per_second": args.batch_size / mean_step,
        "loss_mean": statistics.fmean(losses),
        "steps_per_epoch": steps_per_epoch,
        "estimated_train_hours_30_epochs": mean_step * steps_per_epoch * 30 / 3600,
        "estimated_train_hours_50_epochs": mean_step * steps_per_epoch * 50 / 3600,
        "estimate_scope": "training steps only; validation and checkpoint I/O excluded",
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"smoke_{args.model}_bs{args.batch_size}.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"report={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
