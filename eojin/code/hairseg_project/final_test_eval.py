#!/usr/bin/env python
"""Read-only final evaluation of a finished HairSeg checkpoint.

Scoring goes through the official eval_methods.evaluate(); preprocessing and the
hair decision reuse data.py and evaluation.py. Nothing here trains or writes to
the training run. Run --split val first: it must reproduce the logged best score
before --split test is trusted.

--initial-state rebuilds the untrained model exactly as train.py does before its
first optimizer step (ImageNet encoder, randomly initialized decoder and head).
That is an initialization baseline, not a zero-shot model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from data import IMAGENET_MEAN, IMAGENET_STD
from evaluation import OFFICIAL_EVAL, logits_to_hair
from models import build_model


PROJECT_DIR = Path(__file__).resolve().parent
RUN_DIR = PROJECT_DIR / "runs" / "deeplabv3plus_full_20261111"
DEFAULT_CHECKPOINT = RUN_DIR / "checkpoints" / "best.pt"
DEFAULT_OUTPUT = PROJECT_DIR / "final_eval"
DEFAULT_DATA_ROOT = Path("/mnt/hairseg-v1-10k")
VALIDATION_MATCH_TOLERANCE = 1e-3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--initial-state", action="store_true")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def subgroup_scores(per_image: list[dict], data_root: Path) -> dict[str, dict]:
    with (data_root / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        manifest = {row["id"]: row for row in csv.DictReader(handle)}
    groups: dict[str, list[dict]] = {}
    for row in per_image:
        info = manifest[row["id"]]
        names = (info["source"], "hard" if info["tags"].strip() else "normal")
        for name in names:
            groups.setdefault(name, []).append(row)
    return {
        name: {
            "n": len(rows),
            "jf": statistics.fmean(row["jf"] for row in rows),
            "j": statistics.fmean(row["j"] for row in rows),
            "f": statistics.fmean(row["f"] for row in rows),
        }
        for name, rows in sorted(groups.items())
    }


def load_trained_model(checkpoint_path: Path) -> tuple[torch.nn.Module, dict]:
    sha_before = file_sha256(checkpoint_path)
    # Local checkpoint written by train.py; it holds RNG tuples, so weights_only cannot load it.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = checkpoint["config"]["config"]["model"]
    model = build_model(
        checkpoint["config"]["model_name"],
        encoder_name=model_config["encoder"],
        encoder_weights=None,
        classes=model_config["classes"],
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    untrained = checkpoint["epoch"] == 0
    source = {
        "model_name": checkpoint["config"]["model_name"],
        "label": checkpoint_path.stem,
        "baseline_type": "initialization_baseline" if untrained else "trained_checkpoint",
        "is_zero_shot": False,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256_before": sha_before,
        "logged_best_validation_jf": float(checkpoint["best_validation_jf"]),
    }
    return model, source


def build_initial_model() -> tuple[torch.nn.Module, dict]:
    """Repeat train.py main() up to build_model(); nothing in between uses torch RNG."""
    from huggingface_hub import try_to_load_from_cache
    from safetensors.torch import load_file
    from segmentation_models_pytorch.encoders import encoders
    from train import config_hash, configure_reproducibility

    saved = json.loads((RUN_DIR / "config.json").read_text(encoding="utf-8"))
    model_name, config = saved["model_name"], saved["config"]
    signature = config_hash(config, model_name)
    logged = (RUN_DIR / "config.sha256").read_text(encoding="utf-8").strip()
    summary = json.loads((RUN_DIR / "final_summary.json").read_text(encoding="utf-8"))
    if not signature == logged == summary["config_sha256"]:
        raise RuntimeError("Training config does not match the logged run hash")
    model_config = config["model"]

    def build() -> torch.nn.Module:
        configure_reproducibility(config["experiment"]["seed"])
        return build_model(
            model_name,
            encoder_name=model_config["encoder"],
            encoder_weights=model_config["encoder_weights"],
            classes=model_config["classes"],
        )

    model = build()
    rebuilt_matches = model_sha256(model) == model_sha256(build())

    settings = encoders[model_config["encoder"]]["pretrained_settings"][model_config["encoder_weights"]]
    weights_path = try_to_load_from_cache(
        settings["repo_id"], "model.safetensors", revision=settings["revision"]
    )
    if not isinstance(weights_path, str):
        raise FileNotFoundError("Pretrained encoder weights are not in the local cache")
    pretrained = load_file(weights_path, device="cpu")
    encoder_state = model.encoder.state_dict()
    # smp drops the ImageNet classifier (fc.*); BatchNorm counters are not stored in the file.
    dropped_keys = sorted(set(pretrained) - set(encoder_state))
    expected_keys = {key for key in encoder_state if not key.endswith("num_batches_tracked")}
    encoder_matches = (
        dropped_keys == ["fc.bias", "fc.weight"]
        and expected_keys <= set(pretrained)
        and all(torch.equal(encoder_state[key], pretrained[key]) for key in expected_keys)
    )
    if not (rebuilt_matches and encoder_matches):
        raise RuntimeError(
            f"Initial state is not reproducible: rebuilt={rebuilt_matches}, encoder={encoder_matches}"
        )
    source = {
        "model_name": model_name,
        "label": "initial_state",
        "model_source": "rebuilt untrained state (train.py order: configure_reproducibility -> build_model)",
        "baseline_type": "initialization_baseline",
        "is_zero_shot": False,
        "seed": config["experiment"]["seed"],
        "encoder_weights": model_config["encoder_weights"],
        "decoder_and_head": "random PyTorch default initialization, never trained",
        "config_file": str(RUN_DIR / "config.json"),
        "config_sha256": signature,
        "pretrained_encoder_file": weights_path,
        "pretrained_encoder_sha256": file_sha256(Path(weights_path)),
        "pretrained_encoder_revision": settings["revision"],
        "encoder_matches_pretrained_cache": encoder_matches,
        "pretrained_keys_not_used": dropped_keys,
        "rebuild_is_deterministic": rebuilt_matches,
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "torch_version": torch.__version__,
    }
    return model, source


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    output_dir = Path(args.output_dir).resolve()
    protected = [RUN_DIR]
    if not args.initial_state:
        protected.append(Path(args.checkpoint).resolve().parent.parent)
    if any(output_dir == path or path in output_dir.parents for path in protected):
        raise ValueError("Refusing to write inside a training run directory")

    # Same deterministic settings as the training run's validation passes.
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    if args.initial_state:
        model, source = build_initial_model()
    else:
        model, source = load_trained_model(Path(args.checkpoint))
    model = model.to("cuda").eval()
    model.requires_grad_(False)
    weights_before = model_sha256(model)

    mean = IMAGENET_MEAN.unsqueeze(0).cuda()
    std = IMAGENET_STD.unsqueeze(0).cuda()

    def predict(images: list[np.ndarray]) -> list[np.ndarray]:
        batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().cuda().div_(255.0)
        batch = (batch - mean) / std
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            return list(logits_to_hair(model(batch)).cpu().numpy())

    dataset = OFFICIAL_EVAL.hairseg(args.split, data_dir=args.data_root, check=True)
    if dataset["warning"]:
        raise RuntimeError(dataset["warning"])
    result = OFFICIAL_EVAL.evaluate(
        predict,
        name=f"{source['model_name']}_resnet34_{source['label']}_{args.split}",
        data=dataset,
        out_dir=str(output_dir),
        batch_size=args.batch_size,
        save_masks=args.split == "test",
    )
    if result["n_errors"]:
        raise RuntimeError(f"{result['n_errors']} images failed")

    weights_after = model_sha256(model)
    provenance = {
        "made_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join([sys.executable, *sys.argv]),
        "split": args.split,
        "n": result["n"],
        "jf": result["jf"],
        "j": result["j"],
        "f": result["f"],
        **source,
        "model_weights_sha256_before": weights_before,
        "model_weights_sha256_after": weights_after,
        "model_weights_unchanged": weights_before == weights_after,
        "official_data_check_passed": dataset["warning"] is None,
        "prediction_rule": "argmax(logits) == 2",
        "preprocessing": "RGB/255, ImageNet mean/std, no resize, no augmentation",
        "labels": "hairseg",
        "ignore_index": 255,
        "metric_version": OFFICIAL_EVAL.METRIC_VERSION,
        "metric_module_version": OFFICIAL_EVAL.MODULE_VERSION,
        "boundary_tolerance_px": OFFICIAL_EVAL.TOL,
        "batch_size": args.batch_size,
        "amp": "fp16",
        "subgroups": subgroup_scores(result["per_image"], Path(args.data_root)),
    }
    unchanged = provenance["model_weights_unchanged"]
    if not args.initial_state:
        provenance["checkpoint_sha256_after"] = file_sha256(Path(args.checkpoint))
        provenance["checkpoint_unchanged"] = (
            provenance["checkpoint_sha256_before"] == provenance["checkpoint_sha256_after"]
        )
        unchanged = unchanged and provenance["checkpoint_unchanged"]
    if not unchanged:
        raise RuntimeError("Checkpoint or model weights changed during evaluation")
    if args.split == "val" and not args.initial_state:
        difference = abs(result["jf"] - provenance["logged_best_validation_jf"])
        provenance["validation_reproduction_difference"] = difference
        provenance["validation_reproduced"] = difference <= VALIDATION_MATCH_TOLERANCE
    report_path = Path(result["run_dir"]) / "provenance.json"
    report_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(provenance, ensure_ascii=False, indent=2))
    if provenance.get("validation_reproduced") is False:
        raise RuntimeError("Validation score did not reproduce the logged best score")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
