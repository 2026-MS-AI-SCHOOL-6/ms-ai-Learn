#!/usr/bin/env python
"""Stage 1: improvements without training, on Validation only (existing DeepLabV3+ / U-Net++ best.pt)."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from common import DL_CKPT, EXP_DIR, UPP_CKPT, UPP_VAL_JF, Pipeline, load_split, log, now, official_evaluate, set_determinism, write_json
from search import build_cache, label_of, run_search, write_results

p = argparse.ArgumentParser()
p.add_argument("--limit", type=int, default=0)
p.add_argument("--budget-end", type=float, default=0.0)
a = p.parse_args()

out = EXP_DIR / ("smoke/stage1" if a.limit else "stage1")
out.mkdir(parents=True, exist_ok=True)
set_determinism()
t0 = time.time()
ids, imgs, gts = load_split("val")
if a.limit:
    ids, imgs, gts = ids[:a.limit], imgs[:a.limit], gts[:a.limit]
log(f"loaded val {len(ids)} images")
cache, cost, info = build_cache({"upp": UPP_CKPT, "dl": DL_CKPT}, imgs)
results: list = []
sel = run_search(cache, cost, gts, "upp", "dl", "stage1", results, a.budget_end or None)
write_results(out / "results.csv", results)
base = next(r for r in results if r["config"] == "upp")
if not a.limit and abs(base["jf"] - UPP_VAL_JF) > 1e-3:
    raise RuntimeError(f"U-Net++ baseline {base['jf']} does not reproduce official {UPP_VAL_JF}")
del cache

# confirm the selected pipeline end-to-end with the official evaluate() (Validation only)
members = [((UPP_CKPT if k == "upp" else DL_CKPT), w) for k, w in sel["spec"]["members"]]
pipe = Pipeline(members, sel["spec"]["flip"], sel["spec"]["rule"], sel["spec"]["threshold"], sel["spec"]["min_component"], sel["spec"]["fill_holes"])
if a.limit:
    import common
    res = common.OFFICIAL_EVAL.evaluate(pipe, name="stage1_selected_val", data=common.OFFICIAL_EVAL.hairseg("val", data_dir=str(common.DATA_ROOT)),
                                        out_dir=str(out / "official"), batch_size=4, save_masks=False, verbose=False, limit=a.limit)
else:
    res = official_evaluate(pipe, "val", "stage1_selected_val", out / "official", save_masks=False)
summary = {"made_utc": now(), "n_val": len(ids), "selected": sel, "official_val": {k: res[k] for k in ("j", "f", "jf", "n")},
           "official_run_dir": res["run_dir"], "official_minus_cached": res["jf"] - sel["val_jf"],
           "upp_baseline_val": {k: base[k] for k in ("j", "f", "jf")}, "gain_over_upp": res["jf"] - base["jf"],
           "inference_ms_per_img": {f"{k}{'_flip' if f else ''}": v for (k, f), v in cost.items()},
           "checkpoints": info, "minutes": (time.time() - t0) / 60, "n_configs": len(results)}
write_json(out / "summary.json", summary)
write_json(out / "best_pipeline.json", {"spec": sel["spec"], "label": sel["label"], "paths": {"upp": str(UPP_CKPT), "dl": str(DL_CKPT)}})
log(json.dumps({k: summary[k] for k in ("selected", "official_val", "gain_over_upp", "minutes")}, default=str))
