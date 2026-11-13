"""Read-only analysis of saved HairSeg results -> reports/hairseg_comprehensive_20261112/assets.
No model is loaded, no training/inference is run. Only saved CSV/JSON/mask PNGs are read."""
import csv, json, importlib.util, statistics, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, cv2
from PIL import Image

P = Path("/home/azureuser/workspace/hairseg_project")
O = P / "experiments/overnight_20261111"
D = Path("/mnt/hairseg-v1-10k")
OUT = P / "reports/hairseg_comprehensive_20261112"
A = OUT / "assets"
for s in ("charts", "cases", "data"):
    (A / s).mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("em", "/home/azureuser/workspace/eval_methods.py")
em = importlib.util.module_from_spec(spec); spec.loader.exec_module(em)

TEST = {
    "dl": P / "final_eval/deeplabv3plus_resnet34_best_test_20261111-061526",
    "upp": P / "final_eval/unetplusplus_resnet34/unetplusplus_resnet34_best_test_20261111-125713",
    "sam3": P / "final_eval/sam3_zero_shot_text_hair_test_20261111-063616",
    "final": O / "final/final_selected_test_20261111-165550",
}
VAL = {
    "dl": P / "final_eval/deeplabv3plus_resnet34_best_val_20261111-061458",
    "upp": P / "final_eval/unetplusplus_resnet34/unetplusplus_resnet34_best_val_20261111-125638",
    "final": O / "final/final_selected_val_20261111-165447",
}
NAMES = {"sam3": "SAM3 zero-shot", "dl": "DeepLabV3+", "upp": "U-Net++", "final": "Final pipeline"}

manifest = {r["id"]: r for r in csv.DictReader(open(D / "manifest.csv", encoding="utf-8"))}


def read_pi(d):
    return {r["id"]: {k: float(r[k]) for k in ("jf", "j", "f")} for r in csv.DictReader(open(d / "per_image.csv"))}


def groups_of(i):
    m = manifest[i]
    tags = [t for t in m["tags"].split(";") if t]
    return [m["source"], "hard" if tags else "normal"] + [f"tag:{t}" for t in tags]


def group_table(pi):
    g = {}
    for i, s in pi.items():
        for k in ["all"] + groups_of(i):
            g.setdefault(k, []).append(s)
    return {k: {"n": len(v), **{m: statistics.fmean(x[m] for x in v) for m in ("j", "f", "jf")}} for k, v in g.items()}


def boot_ci(x, n=10000, seed=2026):
    x = np.asarray(x); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


res = {"test": {}, "val": {}}
pis_test = {k: read_pi(v) for k, v in TEST.items()}
pis_val = {k: read_pi(v) for k, v in VAL.items()}
for k, pi in pis_test.items():
    res["test"][k] = {"groups": group_table(pi), "ci_jf": boot_ci([s["jf"] for s in pi.values()]),
                      "share_ge_090": float(np.mean([s["jf"] >= 0.9 for s in pi.values()]))}
for k, pi in pis_val.items():
    res["val"][k] = {"groups": group_table(pi), "share_ge_090": float(np.mean([s["jf"] >= 0.9 for s in pi.values()]))}

# fine-tuning: val group tables at the best epoch of each run + per-epoch deltas vs U-Net++ start
ft = {}
for run in sorted((O / "stage2").iterdir()):
    eps = sorted((run / "validation").iterdir())
    rows = []
    for e in eps:
        pi = read_pi(e)
        d = [pi[i]["jf"] - pis_val["upp"][i]["jf"] for i in pi]
        rows.append({"dir": e.name, "jf": statistics.fmean(s["jf"] for s in pi.values()),
                     "better": int(sum(x > 0 for x in d)), "worse": int(sum(x < 0 for x in d)),
                     "delta_ci": boot_ci(d, n=4000),
                     "groups": {k: v["jf"] - res["val"]["upp"]["groups"][k]["jf"] for k, v in group_table(pi).items()}})
    ft[run.name] = rows
res["finetune_val"] = ft

# DL vs UPP disagreement on Test (image level): how complementary are the members?
d = np.array([pis_test["upp"][i]["jf"] - pis_test["dl"][i]["jf"] for i in pis_test["upp"]])
res["upp_vs_dl_test"] = {"upp_better": int((d > 0).sum()), "dl_better": int((d < 0).sum()),
                         "corr_jf": float(np.corrcoef([pis_test["upp"][i]["jf"] for i in pis_test["upp"]],
                                                      [pis_test["dl"][i]["jf"] for i in pis_test["upp"]])[0, 1])}

# ---------------------------------------------------------------- pixel-level analysis on saved Test masks
K3 = np.ones((3, 3), np.uint8)
THIN_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
ZONES = ["crown", "forehead_bangs", "sides", "below_face", "face_inner"]


def mask_path(model, i):
    return TEST[model] / "masks/hairseg-test" / f"{i}.png"


def per_image(i):
    gt = np.asarray(Image.open(D / manifest[i]["mask"]))
    valid = gt != 255
    G = gt == 2
    face = gt == 1
    ys, xs = np.nonzero(face)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    fh = y1 - y0 + 1
    H, W = gt.shape
    yy, xx = np.mgrid[:H, :W]
    inx = (xx >= x0) & (xx <= x1)
    zone = np.full(gt.shape, 4, np.int8)  # face_inner default
    zone[yy < y0 - 0.1 * fh] = 0
    zone[(yy >= y0 - 0.1 * fh) & (yy <= y0 + 0.3 * fh) & inx] = 1
    zone[(yy >= y0 - 0.1 * fh) & (yy <= y1) & ~inx] = 2
    zone[yy > y1] = 3
    gb = G & ~cv2.erode(G.astype(np.uint8), K3, borderType=cv2.BORDER_REPLICATE).astype(bool)
    dist = cv2.distanceTransform((~gb).astype(np.uint8), cv2.DIST_L2, 5) if gb.any() else np.full(G.shape, 1e9, np.float32)
    near = dist <= 3
    thin = G & ~cv2.morphologyEx(G.astype(np.uint8), cv2.MORPH_OPEN, THIN_K).astype(bool)
    # boundary complexity: scored GT outline length / sqrt(hair area)
    out = {"id": i, "hair_ratio": float(manifest[i]["hair_ratio"]), "complexity": float(gb.sum() / max(1, np.sqrt(G.sum()))),
           "thin_px": int(thin.sum()), "zone_gt": [int((G & (zone == z)).sum()) for z in range(5)], "m": {}}
    for mdl in TEST:
        Pm = np.asarray(Image.open(mask_path(mdl, i))) > 0
        Pm = Pm & valid
        fp, fn = Pm & ~G & valid, G & ~Pm
        f, bp, br = em.f_score(gt, Pm, labels="hairseg", return_parts=True)
        j = em.j_score(gt, Pm, labels="hairseg")
        out["m"][mdl] = {
            "j": j, "f": f, "bp": bp, "br": br,
            "fp": int(fp.sum()), "fn": int(fn.sum()), "gt": int(G.sum()),
            "fp_near": int((fp & near).sum()), "fn_near": int((fn & near).sum()),
            "thin_hit": int((thin & Pm).sum()),
            "zone_fp": [int((fp & (zone == z)).sum()) for z in range(5)],
            "zone_fn": [int((fn & (zone == z)).sum()) for z in range(5)],
        }
    return out


if __name__ == "__main__":
    ids = list(pis_test["upp"].keys())
    with Pool(4) as pool:
        px = pool.map(per_image, ids, chunksize=20)
    # consistency check vs per_image.csv
    maxdiff = max(abs(r["m"][m]["j"] - pis_test[m][r["id"]]["j"]) + abs(r["m"][m]["f"] - pis_test[m][r["id"]]["f"])
                  for r in px for m in TEST)
    res["pixel_check_max_abs_diff_vs_csv"] = maxdiff
    agg = {}
    for m in TEST:
        a = {"bp": statistics.fmean(r["m"][m]["bp"] for r in px), "br": statistics.fmean(r["m"][m]["br"] for r in px)}
        fp = sum(r["m"][m]["fp"] for r in px); fn = sum(r["m"][m]["fn"] for r in px); gt = sum(r["m"][m]["gt"] for r in px)
        a.update(fp_rate=fp / gt, fn_rate=fn / gt,
                 err_near_share=(sum(r["m"][m]["fp_near"] + r["m"][m]["fn_near"] for r in px)) / (fp + fn),
                 fp_share=fp / (fp + fn),
                 thin_recall=sum(r["m"][m]["thin_hit"] for r in px) / sum(r["thin_px"] for r in px),
                 zone_err_rate={ZONES[z]: (sum(r["m"][m]["zone_fp"][z] + r["m"][m]["zone_fn"][z] for r in px)
                                           / max(1, sum(r["zone_gt"][z] for r in px))) for z in range(5)},
                 zone_fn_rate={ZONES[z]: sum(r["m"][m]["zone_fn"][z] for r in px) / max(1, sum(r["zone_gt"][z] for r in px)) for z in range(5)},
                 zone_fp_rate={ZONES[z]: sum(r["m"][m]["zone_fp"][z] for r in px) / max(1, sum(r["zone_gt"][z] for r in px)) for z in range(5)},
                 zone_err_share={ZONES[z]: sum(r["m"][m]["zone_fp"][z] + r["m"][m]["zone_fn"][z] for r in px) / (fp + fn) for z in range(5)})
        agg[m] = a
    res["pixel"] = agg
    res["zone_gt_share"] = {ZONES[z]: sum(r["zone_gt"][z] for r in px) / sum(sum(r["zone_gt"]) for r in px) for z in range(5)}
    # quartiles (Test) of hair area and outline complexity
    q = {}
    for key in ("hair_ratio", "complexity"):
        vals = np.array([r[key] for r in px]); edges = np.quantile(vals, [0, .25, .5, .75, 1])
        rows = []
        for b in range(4):
            sel = [r for r in px if (r[key] >= edges[b]) and (r[key] <= edges[b + 1] if b == 3 else r[key] < edges[b + 1])]
            rows.append({"range": [float(edges[b]), float(edges[b + 1])], "n": len(sel),
                         **{m: {"j": statistics.fmean(r["m"][m]["j"] for r in sel), "f": statistics.fmean(r["m"][m]["f"] for r in sel)} for m in TEST}})
        q[key] = rows
    res["quartiles"] = q
    json.dump(px, open(A / "data/pixel_per_image.json", "w"))
    json.dump(res, open(A / "data/analysis.json", "w"), indent=1, ensure_ascii=False)
    print("done; max diff", maxdiff)
