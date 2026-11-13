#!/usr/bin/env python
"""Eight-image GPU validation connection test; never accesses the test split."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from data import HairSegDataset
from evaluation import evaluate_validation, smoke_validation_ids
from models import MODEL_BUILDERS, build_model


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODEL_BUILDERS))
    parser.add_argument("--data-root", default="/mnt/hairseg-v1-10k")
    parser.add_argument("--sample-count", type=int, default=8, choices=(8,))
    parser.add_argument("--batch-size", type=int, default=4, choices=(1, 2, 4))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", default=str(PROJECT_DIR / "eval_smoke"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the validation connection test")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    manifest_only = HairSegDataset(args.data_root, split="val")
    selected_ids = smoke_validation_ids(
        manifest_only.rows, count=args.sample_count, seed=args.seed
    )
    model = build_model(
        args.model,
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=3,
    ).to("cuda")
    result = evaluate_validation(
        model,
        model_name=args.model,
        checkpoint_label="imagenet_encoder_random_segmentation_head",
        baseline_type="initialization_baseline",
        data_root=args.data_root,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
        output_dir=args.output_dir,
        sample_ids=selected_ids,
        visualize_all=True,
        verify_ignore_invariance=True,
    )
    if result["sample_ids"] != selected_ids:
        raise RuntimeError("Evaluator did not preserve the selected validation IDs")
    if len(result["visualizations"]) != len(selected_ids):
        raise RuntimeError("Expected one four-panel visualization per selected image")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
