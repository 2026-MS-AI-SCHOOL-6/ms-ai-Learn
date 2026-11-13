"""Official validation evaluation for three-class HairSeg models."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import inspect
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data import build_loader
from visualization import save_selected_visualizations


PROJECT_DIR = Path(__file__).resolve().parent
OFFICIAL_EVAL_PATH = PROJECT_DIR.parent / "eval_methods.py"
FIXED_VISUALIZATION_SEED = 2026


def _load_official_eval():
    spec = importlib.util.spec_from_file_location("hairseg_official_eval_methods", OFFICIAL_EVAL_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import official metrics from {OFFICIAL_EVAL_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    signature = inspect.signature(module.jf_score)
    for parameter in ("gt", "pred", "labels", "ignore", "return_parts"):
        if parameter not in signature.parameters:
            raise RuntimeError(f"Official jf_score is missing parameter {parameter!r}")
    return module


OFFICIAL_EVAL = _load_official_eval()


def logits_to_hair(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 4 or logits.shape[1] != 3:
        raise ValueError(f"Expected three-class NCHW logits, got {tuple(logits.shape)}")
    return logits.argmax(dim=1).eq(2)


def fixed_visualization_ids(rows: list[dict[str, str]], count: int = 4) -> list[str]:
    def key(row: dict[str, str]) -> str:
        token = f"{FIXED_VISUALIZATION_SEED}:{row['id']}".encode()
        return hashlib.sha256(token).hexdigest()

    return [row["id"] for row in sorted(rows, key=key)[:count]]


def smoke_validation_ids(
    rows: list[dict[str, str]], *, count: int = 8, seed: int = 2026
) -> list[str]:
    if count < 1 or count > len(rows):
        raise ValueError(f"count must be between 1 and {len(rows)}")

    def key(row: dict[str, str]) -> str:
        return hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest()

    ordered = sorted(rows, key=key)
    selected = ordered[:count]
    has_ignore = any(float(row.get("ignore_ratio") or 0.0) > 0 for row in selected)
    if not has_ignore:
        ignore_candidate = next(
            (row for row in ordered[count:] if float(row.get("ignore_ratio") or 0.0) > 0),
            None,
        )
        if ignore_candidate is None:
            raise ValueError("No validation row with ignore_ratio > 0 is available")
        selected[-1] = ignore_candidate
    return [row["id"] for row in selected]


def validation_improved(current_jf: float, best_jf: float) -> bool:
    return current_jf > best_jf


def _sample(
    *,
    sample_id: str,
    image_path: str,
    ground_truth: np.ndarray,
    predicted_hair: np.ndarray,
    jf: float,
    j: float,
    f: float,
    selection: str,
) -> dict[str, Any]:
    return {
        "id": sample_id,
        "image_path": image_path,
        "ground_truth": ground_truth.copy(),
        "predicted_hair": predicted_hair.copy(),
        "jf": jf,
        "j": j,
        "f": f,
        "selection": selection,
    }


def evaluate_validation(
    model: torch.nn.Module,
    *,
    model_name: str,
    checkpoint_label: str,
    baseline_type: str,
    data_root: str | Path = "/mnt/hairseg-v1-10k",
    batch_size: int = 4,
    workers: int = 2,
    seed: int = 2026,
    output_dir: str | Path | None = None,
    sample_ids: list[str] | None = None,
    visualize_all: bool = False,
    verify_ignore_invariance: bool = False,
    save_visualizations: bool = True,
    visualize_on_improvement_over: float | None = None,
) -> dict[str, Any]:
    if baseline_type not in {"initialization_baseline", "trained_validation"}:
        raise ValueError("baseline_type must distinguish initialization from trained validation")
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError("Validation evaluator expects the model on CUDA")
    dataset, loader = build_loader(
        data_root,
        split="val",
        batch_size=batch_size,
        workers=workers,
        seed=seed,
        return_metadata=True,
        sample_ids=sample_ids,
    )
    fixed_ids = set(fixed_visualization_ids(dataset.rows, count=4))
    run_name = f"{model_name}_{checkpoint_label}_{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    run_dir = Path(output_dir or PROJECT_DIR / "eval_runs") / run_name
    rows: list[dict[str, Any]] = []
    fixed_samples: list[dict[str, Any]] = []
    worst_samples: list[dict[str, Any]] = []
    all_samples: list[dict[str, Any]] = []
    ignore_invariance_checked = 0
    ignore_invariance_failures: list[str] = []
    inference_seconds = 0.0
    metric_seconds = 0.0
    wall_started = time.perf_counter()
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for images, masks, metadata in loader:
            images = images.to(device, non_blocking=True)
            torch.cuda.synchronize(device)
            inference_started = time.perf_counter()
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                predictions = logits_to_hair(model(images))
            torch.cuda.synchronize(device)
            inference_seconds += time.perf_counter() - inference_started
            predictions = predictions.cpu().numpy()
            ground_truths = masks.numpy()

            metric_started = time.perf_counter()
            for index, predicted_hair in enumerate(predictions):
                sample_id = metadata["id"][index]
                ground_truth = ground_truths[index]
                jf, j, f = OFFICIAL_EVAL.jf_score(
                    ground_truth,
                    predicted_hair,
                    labels="hairseg",
                    return_parts=True,
                )
                row = {"id": sample_id, "jf": jf, "j": j, "f": f}
                rows.append(row)
                candidate = _sample(
                    sample_id=sample_id,
                    image_path=metadata["image_path"][index],
                    ground_truth=ground_truth,
                    predicted_hair=predicted_hair,
                    jf=jf,
                    j=j,
                    f=f,
                    selection="fixed",
                )
                if sample_id in fixed_ids:
                    fixed_samples.append(candidate)
                if visualize_all:
                    all_candidate = dict(candidate)
                    all_candidate["selection"] = "smoke_all"
                    all_samples.append(all_candidate)
                worst_candidate = dict(candidate)
                worst_candidate["selection"] = "worst"
                worst_samples.append(worst_candidate)
                worst_samples = sorted(worst_samples, key=lambda item: (item["jf"], item["id"]))[:4]
                if verify_ignore_invariance and np.any(ground_truth == 255):
                    altered = predicted_hair.copy()
                    altered[ground_truth == 255] = ~altered[ground_truth == 255]
                    altered_score = OFFICIAL_EVAL.jf_score(
                        ground_truth,
                        altered,
                        labels="hairseg",
                        return_parts=True,
                    )
                    ignore_invariance_checked += 1
                    if altered_score != (jf, j, f):
                        ignore_invariance_failures.append(sample_id)
            metric_seconds += time.perf_counter() - metric_started

    run_dir.mkdir(parents=True, exist_ok=False)
    mean_jf = statistics.fmean(row["jf"] for row in rows)
    mean_j = statistics.fmean(row["j"] for row in rows)
    mean_f = statistics.fmean(row["f"] for row in rows)
    should_visualize = save_visualizations or (
        visualize_on_improvement_over is not None
        and mean_jf > visualize_on_improvement_over
    )
    visualization_paths: list[str] = []
    visualization_seconds = 0.0
    if should_visualize:
        visualization_started = time.perf_counter()
        visualization_samples = all_samples if visualize_all else fixed_samples + worst_samples
        visualization_paths = save_selected_visualizations(
            visualization_samples, run_dir / "visualizations", maximum=8
        )
        visualization_seconds = time.perf_counter() - visualization_started
    total_seconds = time.perf_counter() - wall_started
    summary = {
        "model": model_name,
        "checkpoint_label": checkpoint_label,
        "split": "val",
        "n": len(rows),
        "sample_ids": [row["id"] for row in dataset.rows],
        "jf": mean_jf,
        "j": mean_j,
        "f": mean_f,
        "baseline_type": baseline_type,
        "is_sam3_zero_shot": False,
        "prediction_rule": "argmax(logits) == 2",
        "labels": "hairseg",
        "ignore_index": 255,
        "metric_version": OFFICIAL_EVAL.METRIC_VERSION,
        "metric_module_version": OFFICIAL_EVAL.MODULE_VERSION,
        "boundary_tolerance_px": OFFICIAL_EVAL.TOL,
        "batch_size": batch_size,
        "amp": "fp16",
        "total_seconds": total_seconds,
        "inference_seconds": inference_seconds,
        "metric_seconds": metric_seconds,
        "visualization_seconds": visualization_seconds,
        "visualizations_saved": should_visualize,
        "images_per_inference_second": len(rows) / inference_seconds,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        "fixed_visualization_ids": sorted(fixed_ids),
        "worst_visualization_ids": [sample["id"] for sample in worst_samples],
        "visualizations": visualization_paths,
        "ignore_invariance": {
            "requested": verify_ignore_invariance,
            "checked_images": ignore_invariance_checked,
            "failures": ignore_invariance_failures,
            "passed": not ignore_invariance_failures
            and (not verify_ignore_invariance or ignore_invariance_checked > 0),
        },
        "run_dir": str(run_dir),
    }
    if not summary["ignore_invariance"]["passed"]:
        raise RuntimeError(f"Ignore invariance verification failed: {summary['ignore_invariance']}")
    with (run_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("id", "jf", "j", "f"))
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
