#!/usr/bin/env python
"""Fine-tune the existing U-Net++ best.pt with (boundary-weighted) CE + Dice.

Reuses train.py's train_batches/build_epoch_loader/reproducibility, evaluation.py's
evaluate_validation (official metric, Validation split only) and checkpointing.py.
Augmentation plans continue the original run's deterministic scheme with epochs 31, 32, ...
The source checkpoint is only read. Best checkpoint = highest Validation J&F that beats the
starting model's Validation J&F; early stopping by patience; a wall-clock deadline is checked
before every epoch so no epoch starts that cannot finish in time.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import torch

from common import EXP_DIR, PROJECT_DIR, UPP_CKPT, UPP_VAL_JF, file_sha256, log, now, write_json
from boundary_loss import BoundaryWeightedCEDiceLoss

import train as T  # project's train.py (functions only; main() is not called)
from augmentations import DeterministicHairAugmentation, epoch_order, sequence_hash
from checkpointing import atomic_torch_save, load_checkpoint, make_checkpoint
from data import HairSegDataset
from evaluation import evaluate_validation
from models import build_model


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--init", default=str(UPP_CKPT))
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--radius", type=int, default=3)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--eta-min-ratio", type=float, default=0.02)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--start-jf", type=float, default=UPP_VAL_JF, help="Validation J&F to beat (starting model)")
    p.add_argument("--deadline", type=float, default=0.0, help="unix time; no epoch starts unless it should end before")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="few batches + 16 val images, writes to smoke/")
    return p.parse_args()


def main() -> int:
    a = parse()
    root = EXP_DIR / ("smoke" if a.smoke else "stage2") / a.name
    ckdir = root / "checkpoints"
    status_path = root / "status.json"
    if root.exists() and not a.resume and not a.smoke:
        raise FileExistsError(root)
    root.mkdir(parents=True, exist_ok=True)

    base = json.loads((Path(a.init).parent.parent / "config.json").read_text())
    cfg = copy.deepcopy(base["config"])
    cfg["optimizer"]["learning_rate"] = a.lr
    cfg["scheduler"] = {"name": "CosineAnnealingLR", "t_max": a.epochs, "eta_min": a.lr * a.eta_min_ratio}
    cfg["loss"] = {"name": "boundary_weighted_ce_dice" if a.alpha else "ce_dice", "ce_weight": 1.0, "dice_weight": 1.0,
                   "ignore_index": 255, "boundary_alpha": a.alpha, "boundary_radius_px": a.radius}
    cfg["experiment"]["epochs"] = a.epochs
    cfg["finetune"] = {"init_checkpoint": a.init, "init_sha256": file_sha256(Path(a.init)), "augmentation_epoch_offset": 30,
                       "patience": a.patience, "start_validation_jf": a.start_jf, "smoke": a.smoke}
    model_name = base["model_name"]
    signature = T.config_hash(cfg, model_name)
    write_json(root / "config.json", {"model_name": model_name, "config": cfg, "config_sha256": signature, "argv": sys.argv})

    seed = cfg["experiment"]["seed"]
    T.configure_reproducibility(seed)
    device = torch.device("cuda")
    model = build_model(model_name, encoder_name=cfg["model"]["encoder"], encoder_weights=None, classes=cfg["model"]["classes"]).to(device)
    src = torch.load(a.init, map_location="cpu", weights_only=False)
    model.load_state_dict(src["model"], strict=True)
    del src
    criterion = BoundaryWeightedCEDiceLoss(alpha=a.alpha, radius=a.radius)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=cfg["optimizer"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=a.lr * a.eta_min_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    start_epoch, best_jf, best_epoch, since_best, global_step = 1, a.start_jf, 0, 0, 0
    if a.resume and (ckdir / "last.pt").exists():
        ck = load_checkpoint(ckdir / "last.pt", model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                             map_location="cpu", restore_rng=True)
        st = json.loads(status_path.read_text())
        start_epoch, global_step = ck["epoch"] + 1, ck["global_step"]
        best_jf, best_epoch, since_best = st["best_val_jf"], st["best_epoch"], st["epochs_since_best"]
        log(f"resumed from epoch {ck['epoch']}")

    train_ids = [r["id"] for r in HairSegDataset(T_DATA, split="train").rows]
    aug = DeterministicHairAugmentation(seed=seed, image_size=512)
    val_ids = None
    if a.smoke:
        from common import manifest_rows
        val_ids = [r["id"] for r in manifest_rows("val")[:16]]

    started = time.time()
    epoch_secs_est = 540.0
    stop_reason = "max_epochs"
    for epoch in range(start_epoch, a.epochs + 1):
        if a.deadline and time.time() + epoch_secs_est * 1.1 > a.deadline:
            stop_reason = "time_budget"
            log(f"deadline: not starting epoch {epoch} (est {epoch_secs_est:.0f}s)")
            break
        t0 = time.time()
        aug_epoch = 30 + epoch
        ids = epoch_order(train_ids, seed=seed, epoch=aug_epoch)
        _, loader = T.build_epoch_loader(data_root=T_DATA, ordered_ids=ids, augmentation=aug, epoch=aug_epoch, config=cfg, smoke=a.smoke)
        lr_now = optimizer.param_groups[0]["lr"]
        tm = T.train_batches(model=model, loader=loader, criterion=criterion, optimizer=optimizer, scaler=scaler, device=device,
                             freeze_batchnorm=cfg["model"]["freeze_batchnorm_running_stats"], maximum_batches=5 if a.smoke else None)
        global_step += tm["batches"]
        val = evaluate_validation(model, model_name=model_name, checkpoint_label=f"{a.name}_ep{epoch:02d}", baseline_type="trained_validation",
                                  data_root=T_DATA, batch_size=4, workers=2, seed=seed, output_dir=root / "validation",
                                  sample_ids=val_ids, save_visualizations=False)
        is_best = val["jf"] > best_jf
        if is_best:
            best_jf, best_epoch, since_best = val["jf"], epoch, 0
        else:
            since_best += 1
        scheduler.step()
        payload = make_checkpoint(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch,
                                  global_step=global_step, best_validation_jf=best_jf,
                                  config={"model_name": model_name, "config": cfg, "config_sha256": signature},
                                  loader_generator=loader.generator)
        atomic_torch_save(payload, ckdir / "last.pt")
        if is_best:
            atomic_torch_save(payload, ckdir / "best.pt")
        del payload
        row = {"epoch": epoch, "aug_epoch": aug_epoch, "lr": lr_now, "train_loss": tm["loss"], "train_ce_weighted": tm["ce"],
               "train_dice": tm["dice"], "val_j": val["j"], "val_f": val["f"], "val_jf": val["jf"], "is_best": is_best,
               "best_jf": best_jf, "train_seconds": tm["seconds"], "val_seconds": val["total_seconds"],
               "epoch_seconds": time.time() - t0, "train_peak_reserved_gib": tm["peak_reserved_gib"],
               "val_peak_reserved_gib": val["peak_reserved_gib"], "train_order_sha256": sequence_hash(ids)}
        T.append_epoch_log(root / "epochs.csv", row)
        T.append_event(root / "events.jsonl", {"type": "epoch_complete", "made_utc": now(), **row})
        log(f"{a.name} ep{epoch} val J {val['j']:.4f} F {val['f']:.4f} J&F {val['jf']:.4f} "
            f"{'*BEST*' if is_best else f'(no gain {since_best}/{a.patience})'} train {tm['seconds']:.0f}s loss {tm['loss']:.4f}")
        epoch_secs_est = time.time() - t0
        write_json(status_path, {"name": a.name, "state": "running", "epoch": epoch, "best_val_jf": best_jf, "best_epoch": best_epoch,
                                 "epochs_since_best": since_best, "updated_utc": now()})
        if since_best >= a.patience:
            stop_reason = "early_stopping"
            break
    summary = {"name": a.name, "state": "finished", "stop_reason": stop_reason, "best_val_jf": best_jf, "best_epoch": best_epoch,
               "improved_over_start": best_epoch > 0, "start_val_jf": a.start_jf, "epochs_run": len(list(csv.DictReader(open(root / "epochs.csv")))) if (root / "epochs.csv").exists() else 0,
               "hours_this_process": (time.time() - started) / 3600, "best_checkpoint": str(ckdir / "best.pt") if best_epoch else None,
               "config_sha256": signature, "finished_utc": now(), "epochs_since_best": since_best, "epoch": best_epoch}
    write_json(status_path, summary)
    write_json(root / "summary.json", summary)
    log(json.dumps(summary))
    return 0


T_DATA = "/mnt/hairseg-v1-10k"

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
