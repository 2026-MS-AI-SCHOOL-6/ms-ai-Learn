#!/usr/bin/env python
"""Final stage: pick the best Validation pipeline, run Test exactly once, analyse and visualise.

Candidates (all chosen on Validation only):
  A. Stage-1 pipeline (existing checkpoints, no training)
  B. Best Stage-2 fine-tuned U-Net++ + the same search (TTA / ensemble with DeepLabV3+ or the original
     U-Net++ / threshold / post-processing)
Test runs only if the selected pipeline beats the original U-Net++ Validation J&F.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import common
from common import (DATA_ROOT, DL_CKPT, EXP_DIR, PROJECT_DIR, UPP_CKPT, UPP_VAL_JF, Pipeline, load_split, log, now,
                    set_determinism, write_json)
from search import MIN_GAIN, build_cache, run_search, write_results

p = argparse.ArgumentParser()
p.add_argument("--smoke", action="store_true", help="24 val images; 'test' step runs on val subset")
p.add_argument("--budget-end", type=float, default=0.0)
a = p.parse_args()
LIMIT = 24 if a.smoke else 0
base_dir = EXP_DIR / "smoke" if a.smoke else EXP_DIR
out = base_dir / "final"
out.mkdir(parents=True, exist_ok=True)
set_determinism()
t_start = time.time()
FE = PROJECT_DIR / "final_eval"
REF = {
    "unetplusplus": {"val": next((FE / "unetplusplus_resnet34").glob("unetplusplus_resnet34_best_val_*")),
                     "test": next((FE / "unetplusplus_resnet34").glob("unetplusplus_resnet34_best_test_*"))},
    "deeplabv3plus": {"val": FE / "deeplabv3plus_resnet34_best_val_20261111-061458",
                      "test": FE / "deeplabv3plus_resnet34_best_test_20261111-061526"},
}

# ------------------------------------------------------------------ candidates
s1 = json.loads((base_dir / "stage1" / "summary.json").read_text()) if (base_dir / "stage1" / "summary.json").exists() else None
stage2 = []
for sp in sorted((base_dir / "stage2").glob("*/summary.json")) if not a.smoke else sorted((base_dir).glob("smoke_*/summary.json")):
    stage2.append(json.loads(sp.read_text()))
ft_ok = [s for s in stage2 if s.get("improved_over_start") and s.get("best_checkpoint") and Path(s["best_checkpoint"]).exists()]
best_ft = max(ft_ok, key=lambda s: s["best_val_jf"]) if ft_ok else None
log(f"stage1: {s1['selected']['label'] if s1 else None} val {s1['official_val']['jf'] if s1 else None}; best FT: {best_ft and best_ft['name']} {best_ft and best_ft['best_val_jf']}")

candidates = []
if s1:
    candidates.append({"source": "stage1", "label": s1["selected"]["label"], "val_jf": s1["official_val"]["jf"],
                       "spec": s1["selected"]["spec"], "paths": {"upp": str(UPP_CKPT), "dl": str(DL_CKPT)}})
results: list = []
if best_ft:
    ids, imgs, gts = load_split("val")
    if LIMIT:
        ids, imgs, gts = ids[:LIMIT], imgs[:LIMIT], gts[:LIMIT]
    paths = {"ft": best_ft["best_checkpoint"], "dl": str(DL_CKPT), "upp": str(UPP_CKPT)}
    cache, cost, info = build_cache({k: Path(v) for k, v in paths.items()}, imgs)
    for sec in ("dl", "upp"):
        try:
            r = run_search(cache, cost, gts, "ft", sec, f"final_ft+{sec}", results, a.budget_end or None)
            candidates.append({"source": f"stage2:{best_ft['name']}", "label": r["label"], "val_jf": r["val_jf"], "spec": r["spec"], "paths": paths})
        except TimeoutError as e:
            log(f"search ft+{sec} stopped: {e}")
    if results:
        write_results(out / "final_search_results.csv", results)
    del cache
write_json(out / "candidates.json", candidates)

decision = {"made_utc": now(), "reference_upp_val_jf": UPP_VAL_JF, "min_gain": MIN_GAIN, "candidates": [{k: c[k] for k in ("source", "label", "val_jf")} for c in candidates]}
if not candidates:
    decision.update(selected=None, test_run=False, reason="no candidate pipelines were produced")
else:
    sel = max(candidates, key=lambda c: c["val_jf"])
    decision["selected"] = {k: sel[k] for k in ("source", "label", "val_jf", "spec", "paths")}
    ref_val = UPP_VAL_JF if not LIMIT else None
    if ref_val is not None and sel["val_jf"] < ref_val + MIN_GAIN:
        decision.update(test_run=False, reason=f"best Validation J&F {sel['val_jf']:.4f} does not beat U-Net++ {ref_val:.4f} by {MIN_GAIN}")
write_json(out / "decision.json", decision)
if decision.get("test_run") is False:
    log(decision["reason"])
    raise SystemExit(0)


# ------------------------------------------------------------------ official Validation confirm + single Test run
def build_pipe(c):
    members = [(c["paths"][k], w) for k, w in c["spec"]["members"]]
    s = c["spec"]
    return Pipeline(members, s["flip"], s["rule"], s["threshold"], s["min_component"], s["fill_holes"])


pipe = build_pipe(sel)
ds_val = common.OFFICIAL_EVAL.hairseg("val", data_dir=str(DATA_ROOT), check=True)
res_val = common.OFFICIAL_EVAL.evaluate(pipe, name="final_selected_val", data=ds_val, out_dir=str(out), batch_size=4,
                                        save_masks=False, verbose=False, limit=LIMIT or None)
log(f"official val: J {res_val['j']:.4f} F {res_val['f']:.4f} J&F {res_val['jf']:.4f} (cached {sel['val_jf']:.4f})")
marker = out / "TEST_DONE.json"
if marker.exists():
    raise RuntimeError("Test was already evaluated once; refusing to evaluate again")
test_split = "val" if a.smoke else "test"
ds_test = common.OFFICIAL_EVAL.hairseg(test_split, data_dir=str(DATA_ROOT), check=True)
t = time.time()
res_test = common.OFFICIAL_EVAL.evaluate(pipe, name=f"final_selected_{test_split}", data=ds_test, out_dir=str(out), batch_size=4,
                                         save_masks=True, verbose=False, limit=LIMIT or None)
test_secs = time.time() - t
write_json(marker, {"made_utc": now(), "split": test_split, "run_dir": res_test["run_dir"], "jf": res_test["jf"]})
log(f"official {test_split}: J {res_test['j']:.4f} F {res_test['f']:.4f} J&F {res_test['jf']:.4f}")


# ------------------------------------------------------------------ analysis vs existing models
def per_image(run: Path) -> dict:
    with (Path(run) / "per_image.csv").open() as h:
        return {r["id"]: {k: float(r[k]) for k in ("j", "f", "jf")} for r in csv.DictReader(h)}


new = {r["id"]: {k: r[k] for k in ("j", "f", "jf")} for r in res_test["per_image"]}
manifest = {r["id"]: r for r in csv.DictReader(open(DATA_ROOT / "manifest.csv"))}
analysis = {"split": test_split, "n": len(new), "new": {k: res_test[k] for k in ("j", "f", "jf")}, "versus": {}}
for name, runs in REF.items():
    ref = per_image(runs[test_split])
    ids_c = [i for i in new if i in ref]
    block = {"reference": {k: statistics.fmean(ref[i][k] for i in ids_c) for k in ("j", "f", "jf")}}
    for k in ("j", "f", "jf"):
        d = [new[i][k] - ref[i][k] for i in ids_c]
        rnd = random.Random(2026)
        bs = sorted(statistics.fmean(rnd.choices(d, k=len(d))) for _ in range(10000))
        block[f"delta_{k}"] = {"mean": statistics.fmean(d), "ci95": [bs[249], bs[9749]], "better": sum(x > 0 for x in d),
                               "worse": sum(x < 0 for x in d), "tie": sum(x == 0 for x in d)}
    groups = {}
    for i in ids_c:
        m = manifest[i]
        for g in [m["source"], "hard" if m["tags"].strip() else "normal"] + [f"tag:{t}" for t in m["tags"].split(";") if t]:
            groups.setdefault(g, []).append(new[i]["jf"] - ref[i]["jf"])
    block["delta_jf_by_group"] = {g: {"n": len(v), "mean": statistics.fmean(v)} for g, v in sorted(groups.items())}
    analysis["versus"][name] = block
analysis["target_0_9"] = {"reached": res_test["jf"] >= 0.9, "gap": 0.9 - res_test["jf"],
                          "share_images_ge_0_9": sum(v["jf"] >= 0.9 for v in new.values()) / len(new)}
write_json(out / "test_analysis.json", analysis)

ref_upp = per_image(REF["unetplusplus"][test_split])
ref_dl = per_image(REF["deeplabv3plus"][test_split])
with (out / "per_image_comparison.csv").open("w", newline="") as h:
    w = csv.writer(h)
    w.writerow(["id", "source", "tags", "new_j", "new_f", "new_jf", "upp_j", "upp_f", "upp_jf", "dl_jf", "delta_jf_vs_upp", "delta_f_vs_upp"])
    for i in sorted(new):
        if i in ref_upp:
            w.writerow([i, manifest[i]["source"], manifest[i]["tags"], *(f"{new[i][k]:.6f}" for k in ("j", "f", "jf")),
                        *(f"{ref_upp[i][k]:.6f}" for k in ("j", "f", "jf")), f"{ref_dl.get(i, {}).get('jf', float('nan')):.6f}",
                        f"{new[i]['jf'] - ref_upp[i]['jf']:+.6f}", f"{new[i]['f'] - ref_upp[i]['f']:+.6f}"])

# ------------------------------------------------------------------ improved / worsened case figures
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
upp_masks = Path(REF["unetplusplus"][test_split]) / "masks" / f"hairseg-{test_split}"
new_masks = Path(res_test["run_dir"]) / "masks" / f"hairseg-{test_split}"


def err_map(img, gt, pred):
    hair, valid = common.OFFICIAL_EVAL.label_to_hair(gt, "hairseg")
    pred = pred & valid
    e = (img.astype(np.float32) * 0.35).astype(np.uint8)
    e[pred & hair] = (0.5 * e[pred & hair] + 0.5 * np.array([235, 235, 235])).astype(np.uint8)
    e[pred & ~hair] = (227, 73, 72)
    e[~pred & hair & valid] = (237, 161, 0)
    e[~valid] = (0.5 * e[~valid] + 60).astype(np.uint8)
    return e


def figure(i, path, title):
    row = manifest[i]
    img = np.asarray(Image.open(DATA_ROOT / row["image"]).convert("RGB"))
    gt = np.asarray(Image.open(DATA_ROOT / row["mask"]))
    pu = np.asarray(Image.open(upp_masks / f"{i}.png")) > 127 if upp_masks.exists() else np.zeros(gt.shape, bool)
    pn = np.asarray(Image.open(new_masks / f"{i}.png")) > 127
    g = np.full((*gt.shape, 3), 22, np.uint8); g[gt == 1] = (70, 78, 104); g[gt == 2] = (240, 240, 240); g[gt == 255] = (120, 120, 120)
    panels = [img, g, err_map(img, gt, pu), err_map(img, gt, pn)]
    names = ["Image", "Ground truth", f"U-Net++  J&F {ref_upp[i]['jf']:.3f} (F {ref_upp[i]['f']:.3f})",
             f"Selected  J&F {new[i]['jf']:.3f} (F {new[i]['f']:.3f})"]
    S, top = 384, 54
    canvas = Image.new("RGB", (S * 4 + 50, S + top + 34), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    f1, f2 = ImageFont.truetype(FONT, 18), ImageFont.truetype(FONT, 14)
    d.text((10, 8), f"{title}: {i}  ({row['source']}, tags: {row['tags'] or '-'})", fill=(20, 20, 20), font=f1)
    for k, (pnl, nm) in enumerate(zip(panels, names)):
        x = 10 + k * (S + 10)
        canvas.paste(Image.fromarray(pnl).resize((S, S)), (x, top))
        d.text((x, top + S + 8), nm, fill=(40, 40, 40), font=f2)
    canvas.save(path, quality=88)


cases_dir = out / "cases"
cases_dir.mkdir(exist_ok=True)
deltas = sorted(((new[i]["jf"] - ref_upp[i]["jf"], i) for i in new if i in ref_upp))
case_list = []
for tag, lst in (("improved", list(reversed(deltas[-6:]))), ("worsened", deltas[:6])):
    for rank, (dv, i) in enumerate(lst, 1):
        pth = cases_dir / f"{tag}_{rank:02d}_{i}.jpg"
        figure(i, pth, f"{tag} #{rank} (J&F {dv:+.3f})")
        case_list.append({"type": tag, "rank": rank, "id": i, "delta_jf": dv, "file": str(pth.relative_to(base_dir))})
write_json(out / "cases.json", case_list)

final = {"made_utc": now(), "selected": decision["selected"], "official_val": {k: res_val[k] for k in ("j", "f", "jf", "n")},
         "official_val_run": res_val["run_dir"], "test": {k: res_test[k] for k in ("j", "f", "jf", "n")}, "test_split": test_split,
         "test_run": res_test["run_dir"], "test_seconds": test_secs, "sec_per_image_test": res_test.get("sec_per_image"),
         "analysis_file": "final/test_analysis.json", "minutes": (time.time() - t_start) / 60}
write_json(out / "final_results.json", final)
log("final stage done")
