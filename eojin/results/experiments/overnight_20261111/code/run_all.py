#!/usr/bin/env python
"""Overnight orchestrator: Stage 1 -> Stage 2 fine-tunes (adaptive queue) -> final selection/Test -> report -> backup.

Hard wall-clock budget: 8 h from start for all GPU work. Training stops starting epochs at
HARD_END - FINAL_RESERVE so the final stage can finish. One retry (resume from last.pt) per
fine-tune only for non-deterministic failures. Never touches existing runs/backups; never stops the VM.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

CODE = Path(__file__).resolve().parent
EXP = CODE.parent
LOGS = EXP / "logs"
PY = "/anaconda/envs/ML/bin/python"
HOURS = float(os.environ.get("BUDGET_HOURS", "8"))
T0 = time.time()
HARD_END = T0 + HOURS * 3600
FINAL_RESERVE = 55 * 60
TRAIN_END = HARD_END - FINAL_RESERVE
EPOCH_EST = 540
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTORCH_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1")
LOCK = EXP / "RUNNING.lock"
STATE = {"started_utc": datetime.now(timezone.utc).isoformat(), "budget_hours": HOURS, "hard_end_unix": HARD_END,
         "train_end_unix": TRAIN_END, "pid": os.getpid(), "steps": []}


def iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(m: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)


def save_state() -> None:
    STATE["elapsed_hours"] = (time.time() - T0) / 3600
    tmp = EXP / "run_state.json.tmp"
    tmp.write_text(json.dumps(STATE, ensure_ascii=False, indent=2))
    os.replace(tmp, EXP / "run_state.json")


def gpu_free() -> tuple[bool, str]:
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True)
    apps = [l for l in q.stdout.strip().splitlines() if l.strip()]
    return (not apps, q.stdout.strip())


def disk_free_gb() -> float:
    return shutil.disk_usage("/home/azureuser").free / 1e9


def step(name: str, args: list[str], timeout: float, note: str = "") -> dict:
    rec = {"name": name, "cmd": " ".join(args), "start": iso(), "status": "running", "note": note, "log": str(LOGS / f"{name}.log")}
    STATE["steps"].append(rec)
    save_state()
    ok, apps = gpu_free()
    if not ok:
        rec.update(status="skipped_gpu_busy", end=iso(), minutes=0, note=f"other GPU process: {apps}")
        save_state()
        log(f"{name}: GPU busy, skipped")
        return rec
    t = time.time()
    log(f"start {name}: {' '.join(args)}")
    with open(rec["log"], "a") as fh:
        try:
            rc = subprocess.run([PY, *args], cwd=CODE, env=ENV, stdout=fh, stderr=subprocess.STDOUT, timeout=max(60, timeout)).returncode
            rec["status"] = "ok" if rc == 0 else f"failed_rc{rc}"
        except subprocess.TimeoutExpired:
            rec["status"] = "killed_timeout"
    rec.update(end=iso(), minutes=(time.time() - t) / 60)
    if rec["status"] != "ok":
        tail = Path(rec["log"]).read_text(errors="replace").strip().splitlines()[-6:]
        rec["error_tail"] = tail
    save_state()
    log(f"end {name}: {rec['status']} ({rec['minutes']:.1f} min)")
    return rec


def ft_summary(name: str) -> dict | None:
    p = EXP / "stage2" / name / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def run_ft(name: str, alpha: float, lr: float, epochs: int, radius: int = 3, patience: int = 4) -> dict | None:
    remaining = TRAIN_END - time.time()
    if remaining < 2 * EPOCH_EST:
        STATE["steps"].append({"name": name, "status": "skipped_time", "start": iso(), "end": iso(), "minutes": 0,
                               "note": f"only {remaining/60:.0f} min of training budget left"})
        save_state()
        log(f"skip {name}: time")
        return None
    if disk_free_gb() < 5:
        STATE["steps"].append({"name": name, "status": "skipped_disk", "start": iso(), "end": iso(), "minutes": 0, "note": f"{disk_free_gb():.1f} GB free"})
        save_state()
        return None
    args = ["finetune.py", "--name", name, "--alpha", str(alpha), "--radius", str(radius), "--lr", str(lr), "--epochs", str(epochs),
            "--patience", str(patience), "--deadline", str(TRAIN_END)]
    note = f"alpha={alpha} r={radius} lr={lr} epochs<={epochs} patience={patience}"
    rec = step(name, args, HARD_END - time.time(), note)
    if rec["status"] not in ("ok", "skipped_gpu_busy"):
        text = "\n".join(rec.get("error_tail", []))
        deterministic = any(k in text for k in ("FloatingPointError", "FileExistsError", "ValueError", "KeyError", "TypeError", "AssertionError"))
        if not deterministic and rec["status"] != "killed_timeout" and TRAIN_END - time.time() > 2 * EPOCH_EST:
            log(f"{name}: retrying once with --resume")
            rec2 = step(name + "_retry", args + ["--resume"], HARD_END - time.time(), "retry after: " + (text[-200:] if text else rec["status"]))
            rec["retried"] = rec2["status"]
        else:
            rec["retry"] = "not retried (deterministic error, timeout, or no time)"
        save_state()
    return ft_summary(name)


def main() -> int:
    if LOCK.exists():
        try:
            os.kill(int(LOCK.read_text().strip()), 0)
            log("another run_all is active; exiting")
            return 1
        except (ProcessLookupError, ValueError):
            pass
    LOCK.write_text(str(os.getpid()))
    LOGS.mkdir(exist_ok=True)
    try:
        ok, apps = gpu_free()
        pre = {"gpu_free": ok, "gpu_apps": apps, "disk_free_gb": disk_free_gb(), "data_present": Path("/mnt/hairseg-v1-10k/manifest.csv").exists(),
               "budget_hours": HOURS, "hard_end": datetime.fromtimestamp(HARD_END).isoformat(), "train_end": datetime.fromtimestamp(TRAIN_END).isoformat()}
        STATE["preflight"] = pre
        save_state()
        log(f"preflight {pre}")
        if not (ok and pre["data_present"] and pre["disk_free_gb"] > 10):
            STATE["end_reason"] = "preflight failed"
            return 2

        # ---------------- Stage 1 (no training)
        step("stage1", ["stage1.py", "--budget-end", str(T0 + 70 * 60)], min(80 * 60, HARD_END - time.time()))

        # ---------------- Stage 2 (adaptive queue, one GPU job at a time)
        res = {}
        res["ft01_bw_a4_r3_lr3e-5"] = run_ft("ft01_bw_a4_r3_lr3e-5", 4.0, 3e-5, 10)
        res["ft02_cedice_lr3e-5"] = run_ft("ft02_cedice_lr3e-5", 0.0, 3e-5, 8)

        def best_of(keys):
            got = [(k, res[k]) for k in keys if res.get(k)]
            return max(got, key=lambda kv: kv[1]["best_val_jf"]) if got else (None, None)

        bw = (res.get("ft01_bw_a4_r3_lr3e-5") or {}).get("best_val_jf", -1)
        ce = (res.get("ft02_cedice_lr3e-5") or {}).get("best_val_jf", -1)
        if bw >= ce:
            res["ft03_bw_a10_r3_lr3e-5"] = run_ft("ft03_bw_a10_r3_lr3e-5", 10.0, 3e-5, 10)
            k, _ = best_of(["ft01_bw_a4_r3_lr3e-5", "ft03_bw_a10_r3_lr3e-5"])
            alpha = 10.0 if k == "ft03_bw_a10_r3_lr3e-5" else 4.0
            res[f"ft04_bw_a{alpha:g}_r3_lr6e-5"] = run_ft(f"ft04_bw_a{alpha:g}_r3_lr6e-5", alpha, 6e-5, 10)
            k2, _ = best_of(list(res))
            a5 = 10.0 if "a10" in (k2 or "") else 4.0
            lr5 = 6e-5 if "lr6e-5" in (k2 or "") else 3e-5
            res[f"ft05_bw_a{a5:g}_r5_lr{lr5:g}"] = run_ft(f"ft05_bw_a{a5:g}_r5_lr{lr5:g}", a5, lr5, 10, radius=5)
        else:
            res["ft03_cedice_lr1e-5"] = run_ft("ft03_cedice_lr1e-5", 0.0, 1e-5, 8)
            res["ft04_bw_a4_r3_lr1e-5"] = run_ft("ft04_bw_a4_r3_lr1e-5", 4.0, 1e-5, 8)
            res["ft05_cedice_lr6e-5"] = run_ft("ft05_cedice_lr6e-5", 0.0, 6e-5, 10)
        STATE["stage2_results"] = {k: (v or {}).get("best_val_jf") for k, v in res.items()}
        save_state()

        # ---------------- Final selection + single Test evaluation
        step("final", ["final.py", "--budget-end", str(HARD_END - 20 * 60)], max(10 * 60, HARD_END - time.time()))
        STATE["end_reason"] = "completed plan" if time.time() < HARD_END else "time budget reached"
    except Exception as e:  # keep going to report/backup whatever exists
        STATE["end_reason"] = f"orchestrator error: {type(e).__name__}: {e}"
        log(STATE["end_reason"])
    finally:
        save_state()
        # report + backup (I/O only, no GPU)
        for name, script in (("report", "report.py"), ("backup", "backup.py"), ("report_after_backup", "report.py")):
            rec = {"name": name, "start": iso(), "status": "running"}
            STATE["steps"].append(rec)
            save_state()
            with open(LOGS / f"{name}.log", "a") as fh:
                rc = subprocess.run([PY, script], cwd=CODE, env=ENV, stdout=fh, stderr=subprocess.STDOUT, timeout=3600).returncode
            rec.update(status="ok" if rc == 0 else f"failed_rc{rc}", end=iso(), minutes=0)
            save_state()
        STATE["finished_utc"] = iso()
        save_state()
        (EXP / "DONE").write_text(iso())
        LOCK.unlink(missing_ok=True)
        log("all done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
