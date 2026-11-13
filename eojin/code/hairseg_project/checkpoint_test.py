#!/usr/bin/env python
"""GPU round-trip test for complete training checkpoints; not a training run."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "vendor"))

import torch  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402

from checkpointing import atomic_torch_save, load_checkpoint, make_checkpoint  # noqa: E402
from data import build_loader  # noqa: E402
from losses import CrossEntropyDiceLoss, IGNORE_INDEX  # noqa: E402


MODEL_BUILDERS = {
    "deeplabv3plus": smp.DeepLabV3Plus,
    "unetplusplus": smp.UnetPlusPlus,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODEL_BUILDERS))
    parser.add_argument("--scheduler", required=True, choices=("cosine", "polynomial"))
    parser.add_argument("--data-root", default="/mnt/hairseg-v1-10k")
    parser.add_argument("--batch-size", type=int, default=4, choices=(1, 2, 4))
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--keep-test-checkpoint", action="store_true")
    return parser.parse_args()


def make_model(name: str, device: torch.device) -> torch.nn.Module:
    return MODEL_BUILDERS[name](
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=3,
    ).to(device)


def make_training_objects(model, scheduler_name: str):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: max(0.0, 1.0 - step / 100) ** 0.9
        )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    return optimizer, scheduler, scaler


def train_step(model, batch, criterion, optimizer, scaler, device) -> float:
    images, masks = (tensor.to(device, non_blocking=True) for tensor in batch)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        loss = criterion(model(images), masks)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize(device)
    return float(loss.detach())


def tensor_state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def nested_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return torch.equal(left.cpu(), right.cpu())
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            nested_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(map(lambda pair: nested_equal(*pair), zip(left, right)))
    return left == right


def state_to_cpu(value: Any) -> Any:
    """Detach expected state so the original GPU objects can actually be released."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: state_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [state_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(state_to_cpu(item) for item in value)
    return value


def next_random_values(loader_generator: torch.Generator, device: torch.device) -> dict[str, Any]:
    return {
        "python": random.random(),
        "numpy": float(np.random.random()),
        "torch_cpu": torch.rand(4),
        "torch_cuda": torch.rand(4, device=device),
        "loader_generator": torch.rand(4, generator=loader_generator),
    }


def random_values_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return (
        left["python"] == right["python"]
        and left["numpy"] == right["numpy"]
        and torch.equal(left["torch_cpu"], right["torch_cpu"])
        and torch.equal(left["torch_cuda"].cpu(), right["torch_cuda"].cpu())
        and torch.equal(left["loader_generator"], right["loader_generator"])
    )


def is_on_current_cuda(value: torch.Tensor) -> bool:
    return (
        value.device.type == "cuda"
        and value.device.index == torch.cuda.current_device()
    )


def optimizer_moments_on_device(
    optimizer: torch.optim.Optimizer,
) -> bool:
    moments = [
        state[name]
        for state in optimizer.state.values()
        for name in ("exp_avg", "exp_avg_sq")
        if name in state
    ]
    return bool(moments) and all(is_on_current_cuda(value) for value in moments)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the checkpoint round-trip test")

    random.seed(args.seed)
    np.random.seed(args.seed)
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
    loader_generator = loader.generator
    criterion = CrossEntropyDiceLoss(ignore_index=IGNORE_INDEX)

    model = make_model(args.model, device).train()
    optimizer, scheduler, scaler = make_training_objects(model, args.scheduler)
    first_loss = train_step(model, next(iter(loader)), criterion, optimizer, scaler, device)
    scheduler.step()
    expected_model_hash = tensor_state_hash(model.state_dict())
    expected_optimizer = state_to_cpu(optimizer.state_dict())
    expected_scheduler = state_to_cpu(scheduler.state_dict())
    expected_scaler = state_to_cpu(scaler.state_dict())

    config = {
        "model": args.model,
        "encoder": "resnet34",
        "encoder_weights": "imagenet",
        "classes": 3,
        "image_size": [512, 512],
        "batch_size": args.batch_size,
        "loss": "cross_entropy_plus_multiclass_dice",
        "optimizer": "AdamW",
        "scheduler": args.scheduler,
        "amp": "fp16",
        "ignore_index": IGNORE_INDEX,
    }
    payload = make_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        epoch=3,
        global_step=6001,
        best_validation_jf=0.625,
        config=config,
        loader_generator=loader_generator,
    )
    test_dir = PROJECT_DIR / "checkpoints" / "_tests" / args.model
    checkpoint_path = test_dir / "roundtrip.pt"
    torch.cuda.synchronize(device)
    save_started = time.perf_counter()
    size_bytes = atomic_torch_save(payload, checkpoint_path)
    save_seconds = time.perf_counter() - save_started
    expected_random_values = next_random_values(loader_generator, device)

    del model, optimizer, scheduler, scaler, payload
    torch.cuda.empty_cache()

    restored_model = make_model(args.model, device).train()
    restored_optimizer, restored_scheduler, restored_scaler = make_training_objects(
        restored_model, args.scheduler
    )
    torch.cuda.synchronize(device)
    load_started = time.perf_counter()
    restored = load_checkpoint(
        checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        scaler=restored_scaler,
        loader_generator=loader_generator,
        map_location="cpu",
        restore_rng=True,
    )
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - load_started
    restored_random_values = next_random_values(loader_generator, device)
    checks = {
        "model_exact": tensor_state_hash(restored_model.state_dict()) == expected_model_hash,
        "optimizer_exact": nested_equal(restored_optimizer.state_dict(), expected_optimizer),
        "scheduler_exact": nested_equal(restored_scheduler.state_dict(), expected_scheduler),
        "scaler_exact": nested_equal(restored_scaler.state_dict(), expected_scaler),
        "epoch": restored["epoch"] == 3,
        "global_step": restored["global_step"] == 6001,
        "best_validation_jf": restored["best_validation_jf"] == 0.625,
        "config_exact": restored["config"] == config,
        "random_state_present": all(
            key in restored["random_state"]
            for key in ("python", "numpy", "torch_cpu", "torch_cuda", "loader_generator")
        ),
        "random_state_exact": random_values_equal(
            restored_random_values, expected_random_values
        ),
        "model_parameters_on_cuda": all(
            is_on_current_cuda(parameter) for parameter in restored_model.parameters()
        ),
        "optimizer_moments_on_cuda": optimizer_moments_on_device(restored_optimizer),
    }
    second_loss = train_step(
        restored_model, next(iter(loader)), criterion, restored_optimizer, restored_scaler, device
    )
    restored_scheduler.step()
    checks["continued_step_finite"] = bool(np.isfinite(second_loss))
    if not all(checks.values()):
        raise RuntimeError(f"Checkpoint verification failed: {checks}")

    report = {
        "status": "ok",
        "model": args.model,
        "scheduler": args.scheduler,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_size_bytes": size_bytes,
        "checkpoint_size_mib": size_bytes / 1024**2,
        "save_seconds": save_seconds,
        "load_seconds": load_seconds,
        "estimated_best_last_mib": 2 * size_bytes / 1024**2,
        "estimated_best_last_plus_one_interval_mib": 3 * size_bytes / 1024**2,
        "estimated_policy_b_30_epochs_mib": 5 * size_bytes / 1024**2,
        "estimated_policy_b_50_epochs_mib": 7 * size_bytes / 1024**2,
        "first_loss": first_loss,
        "continued_loss": second_loss,
        "checks": checks,
        "test_checkpoint_retained": args.keep_test_checkpoint,
        "training_checkpoint_root": str(PROJECT_DIR / "checkpoints" / args.model),
        "test_checkpoint_root": str(test_dir),
        "dataset_size": len(dataset),
    }
    reports = PROJECT_DIR / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    report_path = reports / f"checkpoint_test_{args.model}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.keep_test_checkpoint:
        shutil.rmtree(test_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
