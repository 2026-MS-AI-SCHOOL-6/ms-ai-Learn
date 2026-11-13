"""Charts + case figures from saved results only (no inference)."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

P = Path("/home/azureuser/workspace/hairseg_project")
O = P / "experiments/overnight_20261111"
D = Path("/mnt/hairseg-v1-10k")
A = P / "reports/hairseg_comprehensive_20261112/assets"
C = A / "charts"; CS = A / "cases"
R = json.load(open(A / "data/analysis.json"))
PX = {r["id"]: r for r in json.load(open(A / "data/pixel_per_image.json"))}
manifest = {r["id"]: r for r in csv.DictReader(open(D / "manifest.csv", encoding="utf-8"))}

COL = {"dl": "#2a78d6", "upp": "#eb6834", "final": "#1baf7a", "sam3": "#6250d6"}
NAME = {"sam3": "SAM3 zero-shot", "dl": "DeepLabV3+", "upp": "U-Net++", "final": "Final pipeline"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#b9b8b2", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white",
                     "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C / name, dpi=130)
    plt.close(fig)


def epochs(m):
    return list(csv.DictReader(open(P / f"runs/{m}_full_20261111/epochs.csv")))


# 1 model scores (val vs test)
T = R["test"]; V = R["val"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (split, src, models) in zip(axes, [("Validation (1,000)", V, ["dl", "upp", "final"]), ("Test (1,000)", T, ["sam3", "dl", "upp", "final"])]):
    x = np.arange(3); w = 0.8 / len(models)
    for k, m in enumerate(models):
        vals = [src[m]["groups"]["all"][q] for q in ("j", "f", "jf")]
        b = ax.bar(x + (k - (len(models) - 1) / 2) * w, vals, w * 0.92, color=COL[m], label=NAME[m])
        for xi, v in zip(x + (k - (len(models) - 1) / 2) * w, vals):
            ax.text(xi, v + 0.006, f"{v:.3f}", ha="center", fontsize=7.5, color=INK2, rotation=90)
    ax.axhline(0.9, color=INK, lw=1, ls="--"); ax.text(2.45, 0.902, "target 0.90", ha="right", fontsize=8, color=INK)
    ax.set_xticks(x, ["J (IoU)", "F (boundary ±3px)", "J&F"]); ax.set_ylim(0.6, 1.0); ax.set_title(split)
axes[0].legend(loc="upper right", fontsize=8); axes[1].legend(loc="upper right", fontsize=8)
save(fig, "c01_model_scores.png")

# 2 train loss + 3 val curves
dl, up = epochs("deeplabv3plus"), epochs("unetplusplus")
ep = [int(r["epoch"]) for r in dl]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, key, title in zip(axes, ("train_loss", "train_ce", "train_dice"), ("Train loss (CE+Dice)", "Train CE", "Train Dice")):
    for m, rows in (("dl", dl), ("upp", up)):
        ax.plot(ep, [float(r[key]) for r in rows], color=COL[m], label=NAME[m])
    ax.set_title(title); ax.set_xlabel("epoch")
axes[0].legend()
save(fig, "c02_train_loss.png")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, key, title in zip(axes, ("val_jf", "val_j", "val_f"), ("Validation J&F", "Validation J", "Validation F")):
    for m, rows in (("dl", dl), ("upp", up)):
        y = [float(r[key]) for r in rows]
        ax.plot(ep, y, color=COL[m], label=NAME[m], marker="o", ms=3)
        b = int(np.argmax([float(r["val_jf"]) for r in rows]))
        ax.plot(ep[b], y[b], marker="*", ms=13, color=COL[m], mec="white")
    ax.set_title(title); ax.set_xlabel("epoch")
axes[0].legend(); axes[0].text(0.98, 0.04, "★ = best.pt epoch (DL 30, U-Net++ 28)", transform=axes[0].transAxes, ha="right", fontsize=8, color=INK2)
save(fig, "c03_val_curves.png")

# 4 fine-tuning
FT = ["ft01_bw_a4_r3_lr3e-5", "ft02_cedice_lr3e-5", "ft03_bw_a10_r3_lr3e-5", "ft04_bw_a4_r3_lr6e-5", "ft05_bw_a4_r5_lr3e-05"]
FTL = {"ft01_bw_a4_r3_lr3e-5": "ft01 BW a=4 r=3 lr3e-5", "ft02_cedice_lr3e-5": "ft02 CE+Dice lr3e-5",
       "ft03_bw_a10_r3_lr3e-5": "ft03 BW a=10 r=3 lr3e-5", "ft04_bw_a4_r3_lr6e-5": "ft04 BW a=4 r=3 lr6e-5",
       "ft05_bw_a4_r5_lr3e-05": "ft05 BW a=4 r=5 lr3e-5"}
FTC = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
for n, c in zip(FT, FTC):
    rows = list(csv.DictReader(open(O / f"stage2/{n}/epochs.csv")))
    ax.plot([0] + [int(r["epoch"]) for r in rows], [0.84887] + [float(r["val_jf"]) for r in rows], color=c, marker="o", ms=4, label=FTL[n])
ax.axhline(0.84887, color=INK, lw=1, ls="--"); ax.text(4, 0.8492, "start: U-Net++ best.pt (Val 0.8489)", ha="right", fontsize=8)
ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xlabel("fine-tuning epoch (0 = start checkpoint)"); ax.set_title("Validation J&F during fine-tuning")
ax.legend(fontsize=7.5, loc="lower left")
ax = axes[1]
grp = ["celebamask-hq", "lapa", "normal", "hard"]
x = np.arange(len(grp)); w = 0.16
for k, (n, c) in enumerate(zip(FT, FTC)):
    rows = R["finetune_val"][n]; b = int(np.argmax([r["jf"] for r in rows]))
    ax.bar(x + (k - 2) * w, [rows[b]["groups"][g] for g in grp], w * 0.9, color=c, label=FTL[n])
ax.axhline(0, color=INK, lw=1); ax.set_xticks(x, ["CelebAMask-HQ\n(700)", "LaPa\n(300)", "normal\n(700)", "hard\n(300)"])
ax.set_title("Δ Val J&F vs U-Net++ at each run's best epoch"); ax.set_ylabel("Δ J&F")
save(fig, "c04_finetune.png")

# 5 stage1 step chart, 6 sweeps
s1 = list(csv.DictReader(open(O / "stage1/results.csv")))
by = {r["config"]: r for r in s1}
steps = [("U-Net++", "upp"), ("+ flip TTA", "upp+flipTTA"), ("+ DL ensemble\n0.7/0.3", "uppx0.7+dlx0.3+flipTTA"),
         ("+ threshold\n0.55 (selected)", "uppx0.7+dlx0.3+flipTTA+thr0.55"), ("+ fill holes<200\n(rejected)", "uppx0.7+dlx0.3+flipTTA+thr0.55+fill<200")]
fig, ax = plt.subplots(figsize=(9, 4))
vals = [float(by[c]["jf"]) for _, c in steps]
cols = [COL["upp"], "#9e9d97", "#9e9d97", COL["final"], "#d6d5d0"]
ax.bar(range(5), vals, 0.6, color=cols)
for i, v in enumerate(vals):
    ax.text(i, v + 0.0004, f"{v:.4f}\n({v - vals[0]:+.4f})" if i else f"{v:.4f}", ha="center", fontsize=8.5)
    ax.text(i, 0.8432, f"{by[steps[i][1]]['forward_passes']} fwd\n{float(by[steps[i][1]]['gpu_inference_ms_per_img']):.1f} ms", ha="center", fontsize=7.5, color="white" if i < 4 else INK)
ax.set_xticks(range(5), [s for s, _ in steps]); ax.set_ylim(0.842, 0.857); ax.set_ylabel("Validation J&F")
ax.set_title("Stage 1 (no training): Validation J&F per added step")
save(fig, "c05_stage1_steps.png")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
W = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ax = axes[0]
for fl, c, lab in (("", "#9e9d97", "no TTA"), ("+flipTTA", COL["final"], "flip TTA")):
    ax.plot(W, [float(by[f"uppx{w:g}+dlx{round(1-w,2):g}{fl}"]["jf"]) for w in W], marker="o", color=c, label=lab)
ax.axhline(float(by["upp"]["jf"]), color=COL["upp"], ls="--", lw=1); ax.text(0.3, float(by["upp"]["jf"]) + 0.0002, "U-Net++ alone", fontsize=8, color=INK2)
ax.axhline(float(by["upp+flipTTA"]["jf"]), color=COL["upp"], ls=":", lw=1); ax.text(0.3, float(by["upp+flipTTA"]["jf"]) + 0.0002, "U-Net++ + flip", fontsize=8, color=INK2)
ax.set_xlabel("U-Net++ weight (DeepLabV3+ = 1 - w)"); ax.set_title("Ensemble weight sweep (Val J&F)"); ax.legend(loc="lower right")
ax = axes[1]
TH = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
rows = [by[f"uppx0.7+dlx0.3+flipTTA+thr{t:.2f}"] for t in TH]
for key, c, lab in (("jf", COL["final"], "J&F"), ("j", COL["dl"], "J"), ("f", COL["upp"], "F")):
    y = np.array([float(r[key]) for r in rows]); ax.plot(TH, y - y[4], marker="o", color=c, label=lab)
ax.axhline(0, color=INK, lw=0.8); ax.axvline(0.55, color=INK2, ls=":", lw=1)
ax.set_xlabel("threshold on p(hair)"); ax.set_ylabel("Δ vs threshold 0.50"); ax.set_title("Threshold sweep (Val)"); ax.legend()
ax = axes[2]
base = float(by["uppx0.7+dlx0.3+flipTTA+thr0.55"]["jf"])
for kind, c, lab in (("rmCC", COL["dl"], "remove components < N px"), ("fill", COL["upp"], "fill holes < N px")):
    ax.plot([50, 200, 800, 3000], [float(by[f"uppx0.7+dlx0.3+flipTTA+thr0.55+{kind}<{n}"]["jf"]) - base for n in (50, 200, 800, 3000)], marker="o", color=c, label=lab)
ax.axhline(0, color=INK, lw=0.8); ax.axhline(0.0003, color=INK2, ls="--", lw=1); ax.text(50, 0.00033, "adoption bar +0.0003", fontsize=8, color=INK2)
ax.set_xscale("log"); ax.set_xlabel("N (px)"); ax.set_ylabel("Δ Val J&F"); ax.set_title("Post-processing (Val)"); ax.legend(fontsize=8, loc="lower left")
save(fig, "c06_stage1_sweeps.png")

# 7 per-image delta
ids = list(PX)
pi = {m: {i: PX[i]["m"][m] for i in ids} for m in ("dl", "upp", "final", "sam3")}
jf = {m: np.array([(pi[m][i]["j"] + pi[m][i]["f"]) / 2 for i in ids]) for m in pi}
d = jf["final"] - jf["upp"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.hist(d[d >= 0], bins=np.arange(0, 0.1, 0.004), color=COL["final"], label=f"improved ({(d > 0).sum()})")
ax.hist(d[d < 0], bins=np.arange(-0.1, 0.0001, 0.004), color=COL["upp"], label=f"worsened ({(d < 0).sum()})")
ax.axvline(d.mean(), color=INK, lw=1, ls="--"); ax.text(d.mean() + 0.002, ax.get_ylim()[1] * 0.9, f"mean {d.mean():+.4f}", fontsize=8)
ax.set_xlim(-0.1, 0.1); ax.set_xlabel("Δ J&F per image (Final − U-Net++), Test"); ax.set_ylabel("images"); ax.legend(); ax.set_title("Per-image change, Test")
ax = axes[1]
ax.scatter(jf["upp"], jf["final"], s=9, color=COL["final"], alpha=0.6, edgecolor="none")
ax.plot([0.3, 1], [0.3, 1], color=INK2, lw=1); ax.axhline(0.9, color=INK, ls="--", lw=0.8); ax.axvline(0.9, color=INK, ls="--", lw=0.8)
ax.set_xlim(0.3, 1); ax.set_ylim(0.3, 1); ax.set_xlabel("U-Net++ J&F"); ax.set_ylabel("Final pipeline J&F"); ax.set_title("Per-image J&F, Test (dashed = 0.90)")
save(fig, "c07_per_image_delta.png")

# 8 cost vs accuracy (Test, evaluate() wall time per image)
cost = {"sam3": 2958.6, "dl": 9.80, "upp": 16.91, "final": 53.18}
fig, ax = plt.subplots(figsize=(7.5, 4))
for m, ms in cost.items():
    v = T[m]["groups"]["all"]["jf"]; lo, hi = T[m]["ci_jf"]
    ax.errorbar(ms, v, yerr=[[v - lo], [hi - v]], fmt="o", ms=9, color=COL[m], capsize=3)
    ax.annotate(f"{NAME[m]}\n{v:.4f} · {ms:.1f} ms", (ms, v), textcoords="offset points", xytext=(8, -14 if m != "final" else 4), fontsize=8)
ax.axhline(0.9, color=INK, ls="--", lw=1); ax.text(6, 0.902, "target 0.90", fontsize=8)
ax.set_xscale("log"); ax.set_xlim(5, 8000); ax.set_ylim(0.75, 0.92)
ax.set_xlabel("Test time per image (ms, log; official evaluate() wall time, T4)"); ax.set_ylabel("Test J&F (95% bootstrap CI)")
ax.set_title("Accuracy vs inference cost")
save(fig, "c08_cost_accuracy.png")

# 9 groups (Test)
G = ["all", "lapa", "celebamask-hq", "normal", "hard", "tag:bangs", "tag:receding_bald", "tag:beard", "tag:eyeglasses", "tag:side_face"]
GL = ["All", "LaPa", "CelebAMask-HQ", "normal (no tag)", "hard (any tag)", "bangs", "receding/bald", "beard", "eyeglasses", "side face"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, key, title in ((axes[0], "jf", "Test J&F by subgroup"), (axes[1], "f", "Test F by subgroup")):
    y = np.arange(len(G))[::-1]
    for m in ("sam3", "dl", "upp", "final"):
        ax.plot([T[m]["groups"][g][key] for g in G], y, "o", color=COL[m], ms=7, label=NAME[m], mec="white", mew=1.5)
    ax.set_yticks(y, [f"{l} (n={T['final']['groups'][g]['n']})" for l, g in zip(GL, G)]); ax.set_title(title)
    if key == "jf": ax.axvline(0.9, color=INK, ls="--", lw=1)
axes[0].legend(loc="lower left", fontsize=8)
save(fig, "c09_groups.png")

# 10 boundary analysis
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
ax = axes[0]; ms = ["sam3", "dl", "upp", "final"]; x = np.arange(2); w = 0.2
for k, m in enumerate(ms):
    v = [R["pixel"][m]["bp"], R["pixel"][m]["br"]]
    ax.bar(x + (k - 1.5) * w, v, w * 0.9, color=COL[m], label=NAME[m])
ax.set_xticks(x, ["boundary precision", "boundary recall"]); ax.set_ylim(0.6, 0.85); ax.set_title("F components (Test, mean per image)"); ax.legend(fontsize=7.5)
for ax, key, title in ((axes[1], "hair_ratio", "By hair-area quartile (Test)"), (axes[2], "complexity", "By outline-complexity quartile (Test)")):
    rows = R["quartiles"][key]
    for m in ("upp", "final"):
        ax.plot(range(4), [r[m]["j"] for r in rows], marker="o", color=COL[m], ls="-", label=f"{NAME[m]} J")
        ax.plot(range(4), [r[m]["f"] for r in rows], marker="s", color=COL[m], ls="--", label=f"{NAME[m]} F")
    ax.set_xticks(range(4), ["Q1\nsmall" if key == "hair_ratio" else "Q1\nsimple", "Q2", "Q3", "Q4\nlarge" if key == "hair_ratio" else "Q4\ncomplex"])
    ax.set_title(title); ax.legend(fontsize=7.5)
save(fig, "c10_boundary.png")

# 11 zones
Z = ["crown", "forehead_bangs", "sides", "below_face", "face_inner"]
ZL = ["crown\n(above face)", "forehead/\nbangs", "side hair", "below face\n(long ends)", "inside face box\n(beard/sideburn)"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [3, 1.2]})
ax = axes[0]; x = np.arange(5); w = 0.2
for k, m in enumerate(ms):
    ax.bar(x + (k - 1.5) * w, [R["pixel"][m]["zone_fn_rate"][z] for z in Z], w * 0.9, color=COL[m], label=f"{NAME[m]}")
    ax.bar(x + (k - 1.5) * w, [R["pixel"][m]["zone_fp_rate"][z] for z in Z], w * 0.9, bottom=[R["pixel"][m]["zone_fn_rate"][z] for z in Z],
           color=COL[m], alpha=0.45, hatch="///", edgecolor="white", lw=0)
ax.set_xticks(x, ZL); ax.set_ylabel("error px / GT hair px in zone")
ax.set_title("Pixel error rate by head zone (Test) — solid = missed (FN), hatched = false hair (FP)"); ax.legend(fontsize=8)
ax = axes[1]
ax.bar(range(4), [R["pixel"][m]["thin_recall"] for m in ms], 0.6, color=[COL[m] for m in ms])
for i, m in enumerate(ms): ax.text(i, R["pixel"][m]["thin_recall"] + 0.01, f"{R['pixel'][m]['thin_recall']:.3f}", ha="center", fontsize=8.5)
ax.set_xticks(range(4), ["SAM3", "DL", "U-Net++", "Final"]); ax.set_ylim(0, 0.65); ax.set_title("Thin-strand recall (Test)")
save(fig, "c11_zones.png")

# ---------------------------------------------------------------- case figures
def overlay(img, gt, pred):
    base = (img.astype(np.float32) * 0.45 + 255 * 0.15)
    G = gt == 2; ign = gt == 255; Pm = pred & ~ign
    out = base.copy()
    def paint(m, rgb, a):
        out[m] = out[m] * (1 - a) + np.array(rgb, np.float32) * a
    paint(G & Pm, (27, 175, 122), 0.55)
    paint(Pm & ~G, (227, 73, 72), 0.9)
    paint(G & ~Pm, (237, 161, 0), 0.9)
    paint(ign, (160, 160, 160), 0.6)
    return out.clip(0, 255).astype(np.uint8)


def gt_view(img, gt):
    out = img.astype(np.float32).copy()
    out[gt == 2] = out[gt == 2] * 0.4 + np.array((27, 175, 122)) * 0.6
    out[gt == 1] = out[gt == 1] * 0.7 + np.array((42, 120, 214)) * 0.3
    out[gt == 255] = (160, 160, 160)
    return out.clip(0, 255).astype(np.uint8)


def mpath(m, i):
    d = {"upp": P / "final_eval/unetplusplus_resnet34/unetplusplus_resnet34_best_test_20261111-125713",
         "final": O / "final/final_selected_test_20261111-165550"}[m]
    return d / "masks/hairseg-test" / f"{i}.png"


def case(i, fname, title):
    img = np.asarray(Image.open(D / manifest[i]["image"]).convert("RGB"))
    gt = np.asarray(Image.open(D / manifest[i]["mask"]))
    pu = np.asarray(Image.open(mpath("upp", i))) > 0
    pf = np.asarray(Image.open(mpath("final", i))) > 0
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.45))
    s = PX[i]["m"]
    panels = [(img, "Original"), (gt_view(img, gt), "Ground truth (green = hair)"),
              (overlay(img, gt, pu), f"U-Net++  J {s['upp']['j']:.3f} F {s['upp']['f']:.3f} J&F {(s['upp']['j']+s['upp']['f'])/2:.3f}"),
              (overlay(img, gt, pf), f"Final  J {s['final']['j']:.3f} F {s['final']['f']:.3f} J&F {(s['final']['j']+s['final']['f'])/2:.3f}")]
    for ax, (im, t) in zip(axes, panels):
        ax.imshow(im); ax.set_title(t, fontsize=8.5, fontweight="normal"); ax.axis("off")
    fig.suptitle(f"{title} — {i}  ({manifest[i]['source']}, tags: {manifest[i]['tags'] or '-'})", fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(CS / fname, dpi=85, pil_kwargs={"quality": 82})
    plt.close(fig)


cases = []
order = np.argsort(d)
used = set()
def add(i, kind, title):
    used.add(i); fn = f"{len(cases)+1:02d}_{kind}_{i}.jpg"
    cases.append({"id": i, "kind": kind, "title": title, "file": f"assets/cases/{fn}", "source": manifest[i]["source"], "tags": manifest[i]["tags"],
                  "upp_jf": float(jf["upp"][ids.index(i)]), "final_jf": float(jf["final"][ids.index(i)]), "dl_jf": float(jf["dl"][ids.index(i)]),
                  "sam3_jf": float(jf["sam3"][ids.index(i)]), "upp_f": PX[i]["m"]["upp"]["f"], "final_f": PX[i]["m"]["final"]["f"]})
    case(i, fn, title)
for r in order[::-1][:4]: add(ids[r], "improved", f"Improved (Δ J&F {d[r]:+.3f})")
for r in order[:4]: add(ids[r], "worsened", f"Worsened (Δ J&F {d[r]:+.3f})")
for tag in ("side_face", "eyeglasses", "beard", "receding_bald", "bangs"):
    cand = [k for k in np.argsort(jf["final"]) if tag in manifest[ids[k]]["tags"].split(";") and ids[k] not in used]
    add(ids[cand[0]], f"tag_{tag}", f"Lowest Final J&F with tag '{tag}'")
for src in ("lapa", "celebamask-hq"):
    cand = [k for k in np.argsort(jf["final"]) if manifest[ids[k]]["source"] == src and not manifest[ids[k]]["tags"] and ids[k] not in used]
    add(ids[cand[0]], f"worst_{src}", f"Lowest Final J&F, {src}, no tag")
med = np.argsort(np.abs(jf["final"] - np.median(jf["final"])))
add(ids[[k for k in med if ids[k] not in used][0]], "typical", "Typical (Final J&F ≈ median)")
json.dump(cases, open(A / "data/cases.json", "w"), indent=1, ensure_ascii=False)
print(len(cases), "cases")
