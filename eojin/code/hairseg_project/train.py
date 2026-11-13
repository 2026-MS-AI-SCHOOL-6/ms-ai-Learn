#!/usr/bin/env python
"""HairSeg training driver with deterministic data plans and guarded full runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from augmentations import (
    DeterministicHairAugmentation,
    epoch_order,
    sequence_hash,
)
from checkpointing import (
    atomic_torch_save,
    load_checkpoint,
    make_checkpoint,
    save_training_checkpoints,
)
from data import HairSegDataset, build_loader
from evaluation import evaluate_validation, validation_improved
from losses import CrossEntropyDiceLoss
from models import MODEL_BUILDERS, build_model


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_DIR / "training_config.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODEL_BUILDERS))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", default="/mnt/hairseg-v1-10k")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume")
    parser.add_argument("--smoke-batches", type=int, default=0)
    parser.add_argument("--confirm-full-training", action="store_true")
    parser.add_argument(
        "--save-initial-only",
        action="store_true",
        help="Save the untrained state as checkpoints/initial.pt and exit; train later with --resume it",
    )
    args = parser.parse_args()
    if args.smoke_batches < 0:
        parser.error("--smoke-batches must be nonnegative")
    if args.smoke_batches and args.resume:
        parser.error("Smoke mode does not accept --resume")
    if args.save_initial_only and (args.smoke_batches or args.resume):
        parser.error("--save-initial-only cannot be combined with smoke mode or --resume")
    if not args.smoke_batches and not args.save_initial_only and not args.confirm_full_training:
        parser.error("Full training is locked; pass --confirm-full-training only after approval")
    return args


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def config_hash(config: dict[str, Any], model_name: str) -> str:
    return hashlib.sha256(canonical_json({"model_name": model_name, "config": config}).encode()).hexdigest()


def configure_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def freeze_batchnorm_running_stats(model: torch.nn.Module) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
            count += 1
    return count


def make_objects(model: torch.nn.Module, config: dict[str, Any]):
    loss_config = config["loss"]
    criterion = CrossEntropyDiceLoss(
        ignore_index=loss_config["ignore_index"],
        ce_weight=loss_config["ce_weight"],
        dice_weight=loss_config["dice_weight"],
    )
    optimizer_config = config["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"],
    )
    scheduler_config = config["scheduler"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=scheduler_config["t_max"],
        eta_min=scheduler_config["eta_min"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    return criterion, optimizer, scheduler, scaler


def train_batches(
    *,
    model: torch.nn.Module,
    loader,
    criterion: CrossEntropyDiceLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    freeze_batchnorm: bool,
    maximum_batches: int | None = None,
) -> dict[str, Any]:
    model.train()
    frozen_bn_modules = freeze_batchnorm_running_stats(model) if freeze_batchnorm else 0
    totals = {"loss": 0.0, "ce": 0.0, "dice": 0.0}
    images_seen = 0
    step_times: list[float] = []
    seen_ids: list[str] = []
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    batches = loader if maximum_batches is None else itertools.islice(loader, maximum_batches)
    for images, masks, metadata in batches:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        step_started = time.perf_counter()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            parts = criterion.components(model(images), masks)
        if not torch.isfinite(parts["loss"]):
            raise FloatingPointError(f"Non-finite loss for IDs {list(metadata['id'])}")
        scaler.scale(parts["loss"]).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - step_started)
        batch_size = images.shape[0]
        images_seen += batch_size
        seen_ids.extend(metadata["id"])
        for name in totals:
            totals[name] += float(parts[name].detach()) * batch_size
    if not images_seen:
        raise RuntimeError("No training images were processed")
    return {
        "images": images_seen,
        "batches": len(step_times),
        "loss": totals["loss"] / images_seen,
        "ce": totals["ce"] / images_seen,
        "dice": totals["dice"] / images_seen,
        "seconds": time.perf_counter() - started,
        "step_seconds_mean": statistics.fmean(step_times),
        "step_seconds_median": statistics.median(step_times),
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        "batchnorm_modules_frozen": frozen_bn_modules,
        "seen_ids": seen_ids,
    }


def build_epoch_loader(
    *,
    data_root: str,
    ordered_ids: list[str],
    augmentation: DeterministicHairAugmentation,
    epoch: int,
    config: dict[str, Any],
    smoke: bool,
):
    experiment = config["experiment"]
    return build_loader(
        data_root,
        split="train",
        batch_size=experiment["batch_size"],
        workers=0 if smoke else experiment["workers"],
        seed=experiment["seed"],
        return_metadata=True,
        sample_ids=ordered_ids,
        augmentation=augmentation,
        epoch=epoch,
        shuffle=False,
    )


def default_output(model_name: str, smoke: bool) -> Path:
    root = PROJECT_DIR / ("smoke_runs" if smoke else "runs")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return root / f"{model_name}_{stamp}"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def run_smoke(
    args: argparse.Namespace,
    config: dict[str, Any],
    model: torch.nn.Module,
    criterion,
    optimizer,
    scaler,
    train_ids: list[str],
    augmentation: DeterministicHairAugmentation,
    output_dir: Path,
) -> dict[str, Any]:
    epoch = 1
    ordered_ids = epoch_order(train_ids, seed=config["experiment"]["seed"], epoch=epoch)
    _, loader = build_epoch_loader(
        data_root=args.data_root,
        ordered_ids=ordered_ids,
        augmentation=augmentation,
        epoch=epoch,
        config=config,
        smoke=True,
    )
    device = torch.device("cuda")
    metrics = train_batches(
        model=model,
        loader=loader,
        criterion=criterion,
        optimizer=optimizer,
        scaler=scaler,
        device=device,
        freeze_batchnorm=config["model"]["freeze_batchnorm_running_stats"],
        maximum_batches=args.smoke_batches,
    )
    epoch_steps = math.ceil(len(train_ids) / config["experiment"]["batch_size"])
    report = {
        "status": "ok",
        "mode": "smoke_batches_only",
        "model": args.model,
        "epoch": epoch,
        "requested_batches": args.smoke_batches,
        "train_order_sha256": sequence_hash(ordered_ids),
        "augmentation_plan_sha256": augmentation.plan_hash(ordered_ids, epoch),
        "first_16_ids": ordered_ids[:16],
        "first_4_augmentation_plans": {
            image_id: json.loads(augmentation.plan_json(image_id, epoch))
            for image_id in ordered_ids[:4]
        },
        "metrics": {key: value for key, value in metrics.items() if key != "seen_ids"},
        "seen_ids": metrics["seen_ids"],
        "estimated_train_hours_30_epochs": metrics["step_seconds_mean"] * epoch_steps * 30 / 3600,
        "validation_run": False,
        "checkpoint_written": False,
        "config_sha256": config_hash(config, args.model),
    }
    write_json(output_dir / "smoke_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def append_epoch_log(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def append_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def save_initial_checkpoint(
    args: argparse.Namespace,
    config: dict[str, Any],
    model: torch.nn.Module,
    optimizer,
    scheduler,
    scaler,
    output_dir: Path,
) -> None:
    """Save the exact untrained state; full training then starts from it with --resume."""
    payload = make_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        epoch=0,
        global_step=0,
        best_validation_jf=float("-inf"),
        config={"model_name": args.model, "config": config, "config_sha256": config_hash(config, args.model)},
    )
    path = output_dir / "checkpoints" / "initial.pt"
    atomic_torch_save(payload, path)
    weights = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        weights.update(name.encode())
        weights.update(tensor.detach().cpu().numpy().tobytes())
    record = {
        "type": "initial_checkpoint",
        "made_utc": datetime.now(timezone.utc).isoformat(),
        "path": str(path),
        "epoch": 0,
        "model_weights_sha256": weights.hexdigest(),
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    append_event(output_dir / "events.jsonl", record)
    write_json(output_dir / "initial_checkpoint.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def run_full_training(
    args: argparse.Namespace,
    config: dict[str, Any],
    model: torch.nn.Module,
    criterion,
    optimizer,
    scheduler,
    scaler,
    train_ids: list[str],
    augmentation: DeterministicHairAugmentation,
    output_dir: Path,
) -> None:
    experiment = config["experiment"]
    signature = config_hash(config, args.model)
    start_epoch, global_step, best_jf = 1, 0, float("-inf")
    if args.resume:
        restored = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location="cpu",
            restore_rng=True,
        )
        saved_config = restored["config"]
        if saved_config.get("config_sha256") != signature:
            raise ValueError("Resume checkpoint config does not match this model/config")
        start_epoch = restored["epoch"] + 1
        global_step = restored["global_step"]
        best_jf = restored["best_validation_jf"]
    device = torch.device("cuda")
    training_started = time.perf_counter()
    for epoch in range(start_epoch, experiment["epochs"] + 1):
        ordered_ids = epoch_order(train_ids, seed=experiment["seed"], epoch=epoch)
        _, loader = build_epoch_loader(
            data_root=args.data_root,
            ordered_ids=ordered_ids,
            augmentation=augmentation,
            epoch=epoch,
            config=config,
            smoke=False,
        )
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = train_batches(
            model=model,
            loader=loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            freeze_batchnorm=config["model"]["freeze_batchnorm_running_stats"],
        )
        global_step += train_metrics["batches"]
        best_before = best_jf
        scheduled_visualization = epoch == 1 or epoch % config["visualization"]["interval_epochs"] == 0
        validation = evaluate_validation(
            model,
            model_name=args.model,
            checkpoint_label=f"epoch_{epoch:04d}",
            baseline_type="trained_validation",
            data_root=args.data_root,
            batch_size=experiment["batch_size"],
            workers=experiment["workers"],
            seed=experiment["seed"],
            output_dir=output_dir / "validation",
            save_visualizations=scheduled_visualization,
            visualize_on_improvement_over=best_before,
        )
        is_best = validation_improved(validation["jf"], best_before)
        if is_best:
            best_jf = validation["jf"]
        scheduler.step()
        checkpoint_config = {
            "model_name": args.model,
            "config": config,
            "config_sha256": signature,
        }
        payload = make_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            global_step=global_step,
            best_validation_jf=best_jf,
            config=checkpoint_config,
            loader_generator=loader.generator,
        )
        checkpoint_sizes = save_training_checkpoints(
            checkpoint_dir=output_dir / "checkpoints",
            payload=payload,
            epoch=epoch,
            is_best=is_best,
            interval=config["checkpoint"]["interval_epochs"],
        )
        row = {
            "epoch": epoch,
            "lr": learning_rate,
            "next_lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_ce": train_metrics["ce"],
            "train_dice": train_metrics["dice"],
            "val_jf": validation["jf"],
            "val_j": validation["j"],
            "val_f": validation["f"],
            "is_best": is_best,
            "best_jf": best_jf,
            "train_seconds": train_metrics["seconds"],
            "val_seconds": validation["total_seconds"],
            "train_peak_reserved_gib": train_metrics["peak_reserved_gib"],
            "val_peak_reserved_gib": validation["peak_reserved_gib"],
            "train_order_sha256": sequence_hash(ordered_ids),
            "augmentation_plan_sha256": augmentation.plan_hash(ordered_ids, epoch),
        }
        append_epoch_log(output_dir / "epochs.csv", row)
        append_event(
            output_dir / "events.jsonl",
            {"type": "epoch_complete", "made_utc": datetime.now(timezone.utc).isoformat(), **row, "checkpoints": checkpoint_sizes},
        )
        print(json.dumps(row, ensure_ascii=False), flush=True)
    final = {
        "status": "complete",
        "model": args.model,
        "epochs": experiment["epochs"],
        "best_validation_jf": best_jf,
        "total_hours": (time.perf_counter() - training_started) / 3600,
        "config_sha256": signature,
    }
    write_json(output_dir / "final_summary.json", final)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = config["experiment"]["seed"]
    configure_reproducibility(seed)
    smoke = args.smoke_batches > 0
    output_dir = Path(args.output_dir) if args.output_dir else default_output(args.model, smoke)
    if output_dir.exists() and not args.resume:
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.json", {"model_name": args.model, "config": config})
    (output_dir / "config.sha256").write_text(config_hash(config, args.model) + "\n", encoding="utf-8")

    train_manifest = HairSegDataset(args.data_root, split="train")
    train_ids = [row["id"] for row in train_manifest.rows]
    augmentation = DeterministicHairAugmentation(seed=seed, image_size=512)
    model_config = config["model"]
    model = build_model(
        args.model,
        encoder_name=model_config["encoder"],
        encoder_weights=model_config["encoder_weights"],
        classes=model_config["classes"],
    ).to("cuda")
    criterion, optimizer, scheduler, scaler = make_objects(model, config)
    if args.save_initial_only:
        save_initial_checkpoint(args, config, model, optimizer, scheduler, scaler, output_dir)
    elif smoke:
        run_smoke(
            args,
            config,
            model,
            criterion,
            optimizer,
            scaler,
            train_ids,
            augmentation,
            output_dir,
        )
    else:
        run_full_training(
            args,
            config,
            model,
            criterion,
            optimizer,
            scheduler,
            scaler,
            train_ids,
            augmentation,
            output_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
