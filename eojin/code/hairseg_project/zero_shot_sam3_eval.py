#!/usr/bin/env python
"""Read-only zero-shot baseline: unmodified SAM3 with the fixed text prompt "hair".

SAM3 is a separate zero-shot reference model. It is not the DeepLabV3+ model before
training. Settings are fixed ahead of the test run and never tuned on test data.
Ground-truth masks are only read by the official scorer.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluation import OFFICIAL_EVAL
from final_test_eval import (
    DEFAULT_DATA_ROOT,
    DEFAULT_OUTPUT,
    RUN_DIR,
    file_sha256,
    model_sha256,
    subgroup_scores,
)
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model


PROMPT = "hair"
CONFIDENCE_THRESHOLD = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--limit", type=int, help="Connection check on val only")
    parser.add_argument("--compare-to", help="DeepLabV3+ run folder for the paired comparison")
    args = parser.parse_args()
    if args.limit is not None and args.split != "val":
        parser.error("--limit is only allowed with --split val; test is scored once on all images")
    return args


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    output_dir = Path(args.output_dir).resolve()
    if output_dir == RUN_DIR or RUN_DIR in output_dir.parents:
        raise ValueError("Refusing to write inside the training run directory")
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)

    checkpoint_path = Path(args.checkpoint)
    sha_before = file_sha256(checkpoint_path)
    model = build_sam3_image_model(
        device="cuda",
        eval_mode=True,
        checkpoint_path=str(checkpoint_path),
        load_from_HF=False,
    )
    model.requires_grad_(False)
    weights_before = model_sha256(model)
    processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)

    stats = {"images": 0, "empty": 0, "instances": 0}
    torch.cuda.reset_peak_memory_stats()

    def predict(image: np.ndarray) -> np.ndarray:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(Image.fromarray(image))
            state = processor.set_text_prompt(PROMPT, state)
        masks = state["masks"]
        stats["images"] += 1
        stats["instances"] += int(masks.shape[0])
        if masks.shape[0] == 0:
            stats["empty"] += 1
            return np.zeros(image.shape[:2], dtype=bool)
        return masks.any(dim=0).squeeze(0).cpu().numpy().astype(bool)

    dataset = OFFICIAL_EVAL.hairseg(args.split, data_dir=args.data_root, check=True)
    if dataset["warning"]:
        raise RuntimeError(dataset["warning"])
    result = OFFICIAL_EVAL.evaluate(
        predict,
        name=f"sam3_zero_shot_text_hair_{args.split}",
        data=dataset,
        out_dir=str(output_dir),
        limit=args.limit,
        batch_size=1,
        save_masks=args.split == "test",
    )
    if result["n_errors"]:
        raise RuntimeError(f"{result['n_errors']} images failed")

    weights_after = model_sha256(model)
    sha_after = file_sha256(checkpoint_path)
    report = {
        "made_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join([sys.executable, *sys.argv]),
        "role": "zero_shot_reference_model_not_deeplabv3plus_before_training",
        "split": args.split,
        "n": result["n"],
        "jf": result["jf"],
        "j": result["j"],
        "f": result["f"],
        "prompt": PROMPT,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "mask_threshold": 0.5,
        "mask_merge": "union of all instances; empty mask when nothing is detected",
        "amp": "bf16",
        "preprocessing": "Sam3Processor: 1008x1008, mean/std 0.5; masks resized to 512x512",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256_before": sha_before,
        "checkpoint_sha256_after": sha_after,
        "checkpoint_unchanged": sha_before == sha_after,
        "model_weights_sha256_before": weights_before,
        "model_weights_sha256_after": weights_after,
        "model_weights_unchanged": weights_before == weights_after,
        "official_data_check_passed": dataset["warning"] is None,
        "metric_version": OFFICIAL_EVAL.METRIC_VERSION,
        "metric_module_version": OFFICIAL_EVAL.MODULE_VERSION,
        "boundary_tolerance_px": OFFICIAL_EVAL.TOL,
        "sec_per_image": result["sec_per_image"],
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "detection": stats,
        "subgroups": subgroup_scores(result["per_image"], Path(args.data_root)),
    }
    if not (report["checkpoint_unchanged"] and report["model_weights_unchanged"]):
        raise RuntimeError("Checkpoint or model weights changed during evaluation")
    run_dir = Path(result["run_dir"])
    (run_dir / "provenance.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.compare_to:
        comparison = OFFICIAL_EVAL.compare(args.compare_to, run_dir)
        (run_dir / "comparison_with_deeplabv3plus.json").write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
