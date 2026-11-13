#!/usr/bin/env python
"""Stable fine-tuning of U-Net++ best.pt (2026-11-12).

Differences from the 2026-11-11 overnight fine-tuning (all deliberate):
  * optimizer (AdamW moments, step), AMP GradScaler and RNG state are RESTORED from best.pt
  * per-step LR: linear warm-up (0.1x -> 1x over `warmup_steps`) then cosine to eta_min,
    peak = LR of the epoch that produced best.pt (3.42e-6), eta_min = original eta_min (1e-6)
  * no early stopping: every planned epoch runs (unless the 90-minute budget would be exceeded)
Unchanged: data split, preprocessing, augmentation scheme (plans for epochs 31..), sampling order
function, BN running stats frozen, batch 4, fp16, seed 2026, official Validation evaluator.
Test data is never loaded. Source checkpoints are only read.
"""
from __future__ import annotations

import argparse, csv, json, math, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PROJECT = EXP.parent.parent
sys.path.insert(0, str(PROJECT)); sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import train as T  # noqa: E402  (functions only)
from augmentations import DeterministicHairAugmentation, epoch_order, sequence_hash  # noqa: E402
from checkpointing import atomic_torch_save, make_checkpoint, restore_random_state  # noqa: E402
from data import HairSegDataset  # noqa: E402
from evaluation import evaluate_validation  # noqa: E402
from losses import CrossEntropyDiceLoss  # noqa: E402
from models import build_model  # noqa: E402
from boundary_loss import BoundaryWeightedCEDiceLoss  # noqa: E402

DATA = "/mnt/hairseg-v1-10k"
INIT = PROJECT / "runs/unetplusplus_full_20261111/checkpoints/best.pt"
BASELINE_VAL_JF = 0.8488661735262093  # official re-evaluation of INIT on Val (final_eval)


def now():
    return datetime.now(timezone.utc).isoformat()


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def wjson(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--loss", choices=["ce_dice", "boundary"], required=True)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--radius", type=int, default=3)
    ap.add_argument("--peak-lr", type=float, default=3.42e-6)
    ap.add_argument("--eta-min", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=250)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--budget-min", type=float, default=88.0)
    ap.add_argument("--check-start", action="store_true", help="evaluate the start checkpoint on Val first")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    t_start = time.time(); deadline = t_start + a.budget_min * 60
    run = EXP / ("smoke" if a.smoke else "runs") / a.name
    ck = EXP / "checkpoints" / a.name if not a.smoke else run / "checkpoints"
    if run.exists() and not a.smoke:
        raise FileExistsError(run)
    run.mkdir(parents=True, exist_ok=True)
    status = {"name": a.name, "state": "starting", "started_utc": now()}

    src = torch.load(INIT, map_location="cpu", weights_only=False)
    cfg = json.loads(json.dumps(src["config"]["config"]))
    model_name = src["config"]["model_name"]
    seed = cfg["experiment"]["seed"]
    steps_per_epoch = 8000 // cfg["experiment"]["batch_size"] if not a.smoke else 6
    total = steps_per_epoch * a.epochs
    cfg_out = {"model_name": model_name, "init_checkpoint": str(INIT), "init_epoch": src["epoch"],
               "init_global_step": src["global_step"], "loss": a.loss,
               "boundary_alpha": a.alpha if a.loss == "boundary" else 0.0, "boundary_radius_px": a.radius,
               "peak_lr": a.peak_lr, "eta_min": a.eta_min, "warmup_steps": a.warmup_steps,
               "schedule": "per-step linear warm-up 0.1x->1x then cosine to eta_min",
               "epochs": a.epochs, "early_stopping": "none (all planned epochs run)",
               "restored": ["model", "optimizer(AdamW moments+step)", "amp_scaler", "random_state"],
               "augmentation_epochs": [30 + e for e in range(1, a.epochs + 1)],
               "base_config": cfg, "budget_min": a.budget_min, "argv": sys.argv}
    wjson((EXP / "configs" / f"{a.name}.json") if not a.smoke else run / "config.json", cfg_out)

    T.configure_reproducibility(seed)
    dev = torch.device("cuda")
    model = build_model(model_name, encoder_name=cfg["model"]["encoder"], encoder_weights=None,
                        classes=cfg["model"]["classes"]).to(dev)
    model.load_state_dict(src["model"], strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.peak_lr, weight_decay=cfg["optimizer"]["weight_decay"])
    opt.load_state_dict(src["optimizer"])  # moments + step counters
    for g in opt.param_groups:
        g["weight_decay"] = cfg["optimizer"]["weight_decay"]
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    scaler.load_state_dict(src["amp_scaler"])
    restore_random_state(src["random_state"])
    opt_step0 = float(next(iter(opt.state.values()))["step"])
    del src
    crit = (CrossEntropyDiceLoss() if a.loss == "ce_dice" else BoundaryWeightedCEDiceLoss(alpha=a.alpha, radius=a.radius))

    def lr_at(step):
        if step < a.warmup_steps:
            return a.peak_lr * (0.1 + 0.9 * step / a.warmup_steps)
        p = (step - a.warmup_steps) / max(1, total - a.warmup_steps)
        return a.eta_min + 0.5 * (a.peak_lr - a.eta_min) * (1 + math.cos(math.pi * min(1.0, p)))

    if a.check_start:
        v0 = evaluate_validation(model, model_name=model_name, checkpoint_label=f"{a.name}_ep00_start",
                                 baseline_type="trained_validation", data_root=DATA, output_dir=run / "validation",
                                 save_visualizations=False, sample_ids=None)
        log(f"start check: Val J&F {v0['jf']:.6f} (recorded {BASELINE_VAL_JF:.6f})")
        if abs(v0["jf"] - BASELINE_VAL_JF) > 2e-4:
            raise RuntimeError(f"start checkpoint does not reproduce recorded Val J&F: {v0['jf']} vs {BASELINE_VAL_JF}")
        status["start_check_val_jf"] = v0["jf"]

    train_ids = [r["id"] for r in HairSegDataset(DATA, split="train").rows]
    aug = DeterministicHairAugmentation(seed=seed, image_size=512)
    best = {"jf": -1.0, "epoch": 0}
    step = 0
    epoch_est = 520.0
    stop = "completed"
    for epoch in range(1, a.epochs + 1):
        if time.time() + epoch_est * 1.05 > deadline:
            stop = "time_budget"; log(f"budget: not starting epoch {epoch}"); break
        t0 = time.time()
        aep = 30 + epoch
        ids = epoch_order(train_ids, seed=seed, epoch=aep)
        if a.smoke:
            ids = ids[: steps_per_epoch * 4]
        _, loader = T.build_epoch_loader(data_root=DATA, ordered_ids=ids, augmentation=aug, epoch=aep, config=cfg, smoke=a.smoke)
        model.train(); T.freeze_batchnorm_running_stats(model)
        torch.cuda.reset_peak_memory_stats(dev)
        tot = {"loss": 0.0, "ce": 0.0, "dice": 0.0}; n = 0; skipped0 = scaler.get_scale()
        lr_first = lr_at(step)
        for bi, (x, y, meta) in enumerate(loader):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                parts = crit.components(model(x), y)
            if not torch.isfinite(parts["loss"]):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {bi}: {list(meta['id'])}")
            scaler.scale(parts["loss"]).backward()
            scaler.step(opt); scaler.update()
            step += 1; n += x.shape[0]
            for k in tot:
                tot[k] += float(parts[k].detach()) * x.shape[0]
            if bi % 500 == 0:
                log(f"{a.name} ep{epoch} step {bi}/{steps_per_epoch} lr {lr_at(step):.3e} loss {tot['loss']/n:.4f}")
            if time.time() > deadline:
                raise TimeoutError(f"90-minute budget exceeded inside epoch {epoch}")
        tr_sec = time.time() - t0
        train_peak = torch.cuda.max_memory_reserved(dev) / 1024**3
        train_peak_alloc = torch.cuda.max_memory_allocated(dev) / 1024**3
        val = evaluate_validation(model, model_name=model_name, checkpoint_label=f"{a.name}_ep{epoch:02d}",
                                  baseline_type="trained_validation", data_root=DATA, output_dir=run / "validation",
                                  save_visualizations=False,
                                  sample_ids=[r["id"] for r in HairSegDataset(DATA, split="val").rows][:16] if a.smoke else None)
        is_best = val["jf"] > best["jf"]
        if is_best:
            best = {"jf": val["jf"], "j": val["j"], "f": val["f"], "epoch": epoch}
        payload = make_checkpoint(model=model, optimizer=opt, scheduler=_DummySched(lr_at(step)),
                                  scaler=scaler, epoch=epoch, global_step=step, best_validation_jf=best["jf"],
                                  config={"model_name": model_name, "config": cfg, "finetune": cfg_out})
        if not a.smoke or epoch == a.epochs:
            atomic_torch_save(payload, ck / "last.pt")
            if is_best:
                atomic_torch_save(payload, ck / "best.pt")
        del payload
        row = {"epoch": epoch, "aug_epoch": aep, "lr_first": lr_first, "lr_last": lr_at(step), "train_loss": tot["loss"] / n,
               "train_ce": tot["ce"] / n, "train_dice": tot["dice"] / n, "val_j": val["j"], "val_f": val["f"], "val_jf": val["jf"],
               "delta_jf_vs_start": val["jf"] - BASELINE_VAL_JF, "is_best_in_run": is_best, "beats_start": val["jf"] > BASELINE_VAL_JF,
               "train_seconds": round(tr_sec, 1), "val_seconds": round(val["total_seconds"], 1),
               "train_peak_reserved_gib": round(train_peak, 3), "train_peak_allocated_gib": round(train_peak_alloc, 3),
               "val_peak_reserved_gib": round(val["peak_reserved_gib"], 3), "amp_scale": scaler.get_scale(),
               "train_order_sha256": sequence_hash(ids), "val_run_dir": val["run_dir"]}
        T.append_epoch_log(run / "epochs.csv", row)
        log(f"{a.name} ep{epoch} train loss {row['train_loss']:.4f} | Val J {val['j']:.4f} F {val['f']:.4f} J&F {val['jf']:.4f} "
            f"(Δ {row['delta_jf_vs_start']:+.4f}) {'*best*' if is_best else ''} | {tr_sec:.0f}s, {train_peak:.2f} GiB")
        epoch_est = time.time() - t0
        status.update(state="running", epoch=epoch, best=best, updated_utc=now())
        wjson(run / "status.json", status)
    status.update(state="finished", stop_reason=stop, best=best, beats_start=best["jf"] > BASELINE_VAL_JF,
                  minutes=(time.time() - t_start) / 60, optimizer_step_at_start=opt_step0, finished_utc=now())
    wjson(run / "status.json", status)
    log(json.dumps(status))


class _DummySched:
    """make_checkpoint wants a scheduler; the per-step LR is a pure function of global_step (stored)."""
    def __init__(self, lr):
        self.lr = lr

    def state_dict(self):
        return {"type": "per-step warmup+cosine (see config)", "current_lr": self.lr}


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:  # record OOM / NaN / timeout, then exit non-zero
        name = next((sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--name"), "unknown")
        smoke = "--smoke" in sys.argv
        p = EXP / ("smoke" if smoke else "runs") / name / "status.json"
        try:
            st = json.loads(p.read_text()) if p.exists() else {"name": name}
            kind = ("oom" if isinstance(e, torch.cuda.OutOfMemoryError) else "non_finite_loss" if isinstance(e, FloatingPointError)
                    else "time_budget" if isinstance(e, TimeoutError) else type(e).__name__)
            st.update(state="failed", failure=kind, error=str(e)[:2000], failed_utc=now())
            wjson(p, st)
        except Exception:
            pass
        traceback.print_exc()
        sys.exit(1)
