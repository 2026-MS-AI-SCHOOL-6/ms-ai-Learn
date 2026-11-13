"""Atomic, resumable checkpoints and the selected best/last/interval policy."""

from __future__ import annotations

import os
import random
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch


FORMAT_VERSION = 1


def capture_random_state(loader_generator: torch.Generator | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    if loader_generator is not None:
        state["loader_generator"] = loader_generator.get_state()
    return state


def restore_random_state(
    state: dict[str, Any], loader_generator: torch.Generator | None = None
) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if loader_generator is not None and "loader_generator" in state:
        loader_generator.set_state(state["loader_generator"])


def make_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_validation_jf: float,
    config: dict[str, Any],
    loader_generator: torch.Generator | None = None,
) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "amp_scaler": scaler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_validation_jf": float(best_validation_jf),
        "config": config,
        "random_state": capture_random_state(loader_generator),
    }


def atomic_torch_save(payload: dict[str, Any], destination: str | Path) -> int:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path.stat().st_size


def load_checkpoint(
    source: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    loader_generator: torch.Generator | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    # The file is produced locally and contains Python/NumPy RNG tuples, so the
    # restricted tensor-only loader cannot represent the full resume state.
    checkpoint = torch.load(source, map_location=map_location, weights_only=False)
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format {checkpoint.get('format_version')}; "
            f"expected {FORMAT_VERSION}"
        )
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["amp_scaler"])
    if restore_rng:
        restore_random_state(checkpoint["random_state"], loader_generator)
    return checkpoint


def save_training_checkpoints(
    *,
    checkpoint_dir: str | Path,
    payload: dict[str, Any],
    epoch: int,
    is_best: bool,
    interval: int = 10,
) -> dict[str, int]:
    """Policy B: last every epoch, best on improvement, snapshot every interval."""
    root = Path(checkpoint_dir)
    written = {"last.pt": atomic_torch_save(payload, root / "last.pt")}
    if is_best:
        written["best.pt"] = atomic_torch_save(payload, root / "best.pt")
    if interval > 0 and epoch % interval == 0:
        name = f"epoch_{epoch:04d}.pt"
        written[name] = atomic_torch_save(payload, root / name)
    return written
