"""Post-hoc comparison on the Validation split only (Test is never touched).

1. Epoch tables of A/B vs baseline and vs the 2026-11-11 FT runs that saw identical data (aug epochs 31..).
2. Paired per-image deltas (bootstrap CI) and subgroup deltas at each run's best epoch, from the
   per_image.csv files written by the official evaluator during training.
3. Boundary analysis: Val predictions of baseline / A-best / B-best (one forward pass each, argmax==2,
   identical preprocessing) -> boundary precision/recall, thin-strand recall, near-boundary error share.
   Scores are cross-checked against the training-time per_image.csv.
"""
import csv, json, statistics, sys
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image

HERE = Path(__file__).resolve().parent; EXP = HERE.parent; P = EXP.parent.parent
sys.path.insert(0, str(P))
from evaluation import OFFICIAL_EVAL as em  # noqa: E402
from data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from models import build_model  # noqa: E402
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

D = Path("/mnt/hairseg-v1-10k"); C = EXP / "comparison"; C.mkdir(exist_ok=True)
RUNS = {"A": "A_cedice_lr3.4e-6", "B": "B_boundary_a4_r3_lr3.4e-6"}
OLD = {"old_ft02 (CE+Dice, lr3e-5, fresh AdamW)": "ft02_cedice_lr3e-5", "old_ft01 (BW a4 r3, lr3e-5, fresh AdamW)": "ft01_bw_a4_r3_lr3e-5"}
BASE_PI = P / "final_eval/unetplusplus_resnet34/unetplusplus_resnet34_best_val_20261111-125638/per_image.csv"
man = {r["id"]: r for r in csv.DictReader(open(D / "manifest.csv", encoding="utf-8"))}
val_ids = [r["id"] for r in man.values() if r["split"] == "val"]


def read_pi(p):
    return {r["id"]: {k: float(r[k]) for k in ("jf", "j", "f")} for r in csv.DictReader(open(p))}


def boot(x, n=10000, seed=2026):
    x = np.asarray(x); idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def groups(i):
    t = [x for x in man[i]["tags"].split(";") if x]
    return ["all", man[i]["source"], "hard" if t else "normal"] + [f"tag:{x}" for x in t]


base = read_pi(BASE_PI)
out = {"baseline_val": {k: statistics.fmean(v[k] for v in base.values()) for k in ("j", "f", "jf")}, "runs": {}}
epochs = {}
for key, name in RUNS.items():
    rows = list(csv.DictReader(open(EXP / "runs" / name / "epochs.csv")))
    epochs[key] = rows
    st = json.loads((EXP / "runs" / name / "status.json").read_text())
    b = max(rows, key=lambda r: float(r["val_jf"]))
    pi = read_pi(Path(b["val_run_dir"]) / "per_image.csv")
    res = {}
    for m in ("jf", "j", "f"):
        d = [pi[i][m] - base[i][m] for i in val_ids]
        res[f"delta_{m}"] = {"mean": float(np.mean(d)), "ci95": boot(d), "better": int(sum(x > 0 for x in d)), "worse": int(sum(x < 0 for x in d))}
    g = {}
    for i in val_ids:
        for k in groups(i):
            g.setdefault(k, []).append((pi[i]["jf"] - base[i]["jf"], pi[i]["f"] - base[i]["f"], pi[i]["j"] - base[i]["j"]))
    res["groups"] = {k: {"n": len(v), "d_jf": float(np.mean([x[0] for x in v])), "d_f": float(np.mean([x[1] for x in v])), "d_j": float(np.mean([x[2] for x in v]))} for k, v in g.items()}
    # every epoch's paired CI (stability over time)
    res["per_epoch"] = []
    for r in rows:
        pe = read_pi(Path(r["val_run_dir"]) / "per_image.csv")
        d = [pe[i]["jf"] - base[i]["jf"] for i in val_ids]
        res["per_epoch"].append({"epoch": int(r["epoch"]), "val_jf": float(r["val_jf"]), "delta": float(np.mean(d)), "ci95": boot(d, n=4000)})
    res.update(best_epoch=int(b["epoch"]), best_val={k: float(b[f"val_{k}"]) for k in ("j", "f", "jf")}, status=st)
    out["runs"][key] = res

# ---------------------------------------------------------------- boundary analysis with saved/new Val masks
K3 = np.ones((3, 3), np.uint8); THIN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
CK = {"baseline": P / "runs/unetplusplus_full_20261111/checkpoints/best.pt",
      "A": EXP / "checkpoints" / RUNS["A"] / "best.pt", "B": EXP / "checkpoints" / RUNS["B"] / "best.pt"}
imgs = np.stack([np.asarray(Image.open(D / man[i]["image"]).convert("RGB")) for i in val_ids])
gts = np.stack([np.asarray(Image.open(D / man[i]["mask"])) for i in val_ids])
mean = IMAGENET_MEAN.unsqueeze(0).cuda(); std = IMAGENET_STD.unsqueeze(0).cuda()
preds = {}
for key, path in CK.items():
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model("unetplusplus", encoder_weights=None).cuda().eval(); m.load_state_dict(ck["model"]); del ck
    pr = np.empty(gts.shape, bool)
    with torch.inference_mode():
        for s in range(0, len(imgs), 4):
            x = (torch.from_numpy(imgs[s:s + 4]).permute(0, 3, 1, 2).float().cuda() / 255 - mean) / std
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                pr[s:s + 4] = (m(x).argmax(1) == 2).cpu().numpy()
    preds[key] = pr; del m; torch.cuda.empty_cache()
rec = {}
per_rows = []
for key in CK:
    acc = {"bp": [], "br": [], "j": [], "f": [], "thin_hit": 0, "thin": 0, "err": 0, "err_near": 0, "fp": 0, "fn": 0, "gt": 0}
    for n, i in enumerate(val_ids):
        gt = gts[n]; Pm = preds[key][n] & (gt != 255); G = gt == 2
        f, bp, br = em.f_score(gt, Pm, labels="hairseg", return_parts=True); j = em.j_score(gt, Pm, labels="hairseg")
        gb = G & ~cv2.erode(G.astype(np.uint8), K3, borderType=cv2.BORDER_REPLICATE).astype(bool)
        near = cv2.distanceTransform((~gb).astype(np.uint8), cv2.DIST_L2, 5) <= 3
        thin = G & ~cv2.morphologyEx(G.astype(np.uint8), cv2.MORPH_OPEN, THIN).astype(bool)
        e = (Pm ^ G) & (gt != 255)
        acc["bp"].append(bp); acc["br"].append(br); acc["j"].append(j); acc["f"].append(f)
        acc["thin_hit"] += int((thin & Pm).sum()); acc["thin"] += int(thin.sum())
        acc["err"] += int(e.sum()); acc["err_near"] += int((e & near).sum())
        acc["fp"] += int((Pm & ~G & (gt != 255)).sum()); acc["fn"] += int((G & ~Pm).sum()); acc["gt"] += int(G.sum())
        per_rows.append({"model": key, "id": i, "j": j, "f": f, "bp": bp, "br": br})
    rec[key] = {"j": float(np.mean(acc["j"])), "f": float(np.mean(acc["f"])), "jf": float(np.mean(acc["j"]) + np.mean(acc["f"])) / 2,
                "boundary_precision": float(np.mean(acc["bp"])), "boundary_recall": float(np.mean(acc["br"])),
                "thin_recall": acc["thin_hit"] / acc["thin"], "err_near_boundary_share": acc["err_near"] / acc["err"],
                "fp_rate": acc["fp"] / acc["gt"], "fn_rate": acc["fn"] / acc["gt"]}
out["boundary_val"] = rec
# cross-check with training-time official evaluation
chk = {"baseline": base}
for key, name in RUNS.items():
    b = max(epochs[key], key=lambda r: float(r["val_jf"])); chk[key] = read_pi(Path(b["val_run_dir"]) / "per_image.csv")
out["crosscheck_max_abs_jf_diff"] = {k: max(abs((r["j"] + r["f"]) / 2 - chk[k][r["id"]]["jf"]) for r in per_rows if r["model"] == k) for k in CK}
with open(C / "val_boundary_per_image.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(per_rows[0])); w.writeheader(); w.writerows(per_rows)
json.dump(out, open(C / "comparison.json", "w"), indent=1, ensure_ascii=False)

# ---------------------------------------------------------------- charts
COL = {"A": "#2a78d6", "B": "#1baf7a", "old_ft02": "#eb6834", "old_ft01": "#e87ba4"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df", "font.size": 10})
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for key, lab in (("A", "A: CE+Dice, stable restart"), ("B", "B: boundary a4 r3, stable restart")):
    r = epochs[key]
    for k, a_ in zip(("val_jf", "val_f", "val_j"), ax):
        a_.plot([0] + [int(x["epoch"]) for x in r], [out["baseline_val"][k[4:]]] + [float(x[k]) for x in r], marker="o", color=COL[key], label=lab, lw=2)
for lab, name in OLD.items():
    r = list(csv.DictReader(open(P / "experiments/overnight_20261111/stage2" / name / "epochs.csv")))
    c = COL["old_ft02"] if "ft02" in name else COL["old_ft01"]
    for k, a_ in zip(("val_jf", "val_f", "val_j"), ax):
        a_.plot([0] + [int(x["epoch"]) for x in r], [out["baseline_val"][k[4:]]] + [float(x[k]) for x in r], marker="s", ls="--", color=c, label=lab, lw=1.5)
for k, a_, t in zip(("jf", "f", "j"), ax, ("Validation J&F", "Validation F (boundary)", "Validation J (IoU)")):
    a_.axhline(out["baseline_val"][k], color="#0b0b0b", lw=1, ls=":"); a_.set_title(t, fontweight="bold"); a_.set_xlabel("fine-tuning epoch (0 = U-Net++ best.pt)")
ax[0].legend(fontsize=7.5, loc="lower right")
fig.tight_layout(); fig.savefig(C / "val_curves_vs_old_ft.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for key in ("A", "B"):
    r = epochs[key]; ax[0].plot([int(x["epoch"]) for x in r], [float(x["train_loss"]) for x in r], marker="o", color=COL[key], label=f"{key} train loss ({'CE+Dice' if key=='A' else 'boundary-weighted CE + Dice'})")
ax[0].set_title("Train loss per epoch (note: B's loss has a different scale)", fontweight="bold"); ax[0].legend(fontsize=8); ax[0].set_xlabel("epoch")
G = ["all", "celebamask-hq", "lapa", "normal", "hard", "tag:bangs", "tag:receding_bald", "tag:beard", "tag:eyeglasses", "tag:side_face"]
x = np.arange(len(G))
for k, key in enumerate(("A", "B")):
    ax[1].bar(x + (k - 0.5) * 0.38, [out["runs"][key]["groups"][g]["d_jf"] for g in G], 0.36, color=COL[key], label=f"{key} (best epoch {out['runs'][key]['best_epoch']})")
ax[1].axhline(0, color="#0b0b0b", lw=1); ax[1].set_xticks(x, [g.replace("tag:", "") + f"\n({out['runs']['A']['groups'][g]['n']})" for g in G], fontsize=8)
ax[1].set_title("Δ Val J&F vs U-Net++ best.pt, by subgroup", fontweight="bold"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(C / "train_loss_and_groups.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.8))
ks = ["boundary_precision", "boundary_recall", "thin_recall"]; x = np.arange(3)
for k, (key, c) in enumerate((("baseline", "#eb6834"), ("A", COL["A"]), ("B", COL["B"]))):
    v = [rec[key][m] for m in ks]; ax.bar(x + (k - 1) * 0.27, v, 0.25, color=c, label=key)
    for xi, vi in zip(x + (k - 1) * 0.27, v): ax.text(xi, vi + 0.005, f"{vi:.3f}", ha="center", fontsize=8)
ax.set_xticks(x, ["boundary precision", "boundary recall", "thin-strand recall"]); ax.set_ylim(0.4, 0.9)
ax.set_title("Validation boundary components (best epochs)", fontweight="bold"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(C / "boundary_components.png", dpi=130); plt.close(fig)
print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
for key in ("A", "B"):
    r = out["runs"][key]; print(key, r["best_epoch"], r["best_val"], r["delta_jf"], r["delta_f"], r["delta_j"])
