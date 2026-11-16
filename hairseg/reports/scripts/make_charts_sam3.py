"""SAM3 작업 보고서용 그래프 4장 → outputs/report_sam3/*.png (기존 결과 파일만 읽음, GPU 안 씀)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

O = Path("/home/azureuser/workspace/outputs")
D = O / "report_sam3"
D.mkdir(exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(D / name, dpi=150)
    plt.close(fig)
    print("saved", D / name)


# 1) J&F 진행 (막대)
steps = [("SAM3 zero-shot (no LoRA)", 0.7667), ("SAM3+LoRA(4000), 16:00 interim", 0.8296),
         ("SAM3+LoRA(8000), end of epoch", 0.8204), ("SAM3+LoRA(6000), best ckpt", 0.8321),
         ("SAM3+LoRA(6000) + TTA", 0.8341), ("SAM3+LoRA(6000) + TTA + thr 0.4", 0.8496),
         ("... + Sapiens2 10% blend, thr 0.45", 0.8529)]
fig, ax = plt.subplots(figsize=(8, 4.2))
y = np.arange(len(steps))[::-1]
vals = [v for _, v in steps]
cols = [BLUE if i != 2 else "#9fb9dc" for i in range(len(steps))]
ax.barh(y, [v - 0.70 for v in vals], left=0.70, height=0.6, color=cols)
for yi, v in zip(y, vals):
    ax.text(v + 0.002, yi, f"{v:.4f}", va="center", color=INK, fontsize=9)
ax.axvline(0.9, color=INK2, lw=1.2, ls="--")
ax.text(0.897, -0.45, "target 0.9", ha="right", va="center", color=INK2, fontsize=9)
ax.set_yticks(y, [s for s, _ in steps])
ax.set_xlim(0.70, 0.92)
ax.set_xlabel("val J&F (1,000 images)")
ax.set_title("SAM3 val J&F by step (only the top row has no LoRA)", loc="left", fontsize=11)
ax.grid(axis="y", visible=False)
save(fig, "fig1_progress.png")

# 2) 저장본별 val 점수 (선)
ck = {r["name"]: r for r in json.load(open(O / "val_table_ckpts.json"))}
order = [(0, "zeroshot"), (2000, "lora_s2000"), (3000, "lora_s3000"), (4000, "lora_1600"), (5000, "lora_s5000"),
         (6000, "lora_s6000"), (7000, "lora_s7000"), (8000, "lora_final")]
xs = [s for s, _ in order]
fig, ax = plt.subplots(figsize=(8, 4.2))
for key, col, lab in (("j", ORANGE, "J (area IoU)"), ("jf", BLUE, "J&F"), ("f", AQUA, "F (boundary)")):
    ys = [ck[n][key] for _, n in order]
    ax.plot(xs, ys, color=col, lw=2, marker="o", ms=6, markeredgecolor=SURF, markeredgewidth=1.5)
    ax.text(8150, ys[-1], lab, va="center", color=INK, fontsize=9)
ax.axvspan(3000, 6000, color=BLUE, alpha=0.06)
ax.text(4500, 0.665, "plateau 3000-6000", ha="center", color=INK2, fontsize=8)
ax.annotate("drop after 6000\n(-0.013, not chance)", xy=(7000, ck["lora_s7000"]["jf"]), xytext=(6200, 0.775),
            fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xticks(xs, ["0\n(zero-shot)"] + [str(s) for s in xs[1:]])
ax.set_xlim(-300, 9300)
ax.set_ylim(0.64, 0.94)
ax.set_xlabel("training step (run2, 1 epoch = 8,000 steps)")
ax.set_ylabel("val score (threshold 0.5, no TTA)")
ax.set_title("Val score by checkpoint", loc="left", fontsize=11)
save(fig, "fig2_ckpt_curve.png")

# 3) 학습 손실 (run2)
r = [json.loads(l) for l in open(O / "step_log.jsonl") if '"loss"' in l]
s = np.array([x["step"] for x in r])
l = np.array([x["loss"] for x in r])
k = 20                                                           # 기록 간격 10스텝 × 20 = 200스텝 이동 평균
ma = np.convolve(l, np.ones(k) / k, mode="valid")
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.scatter(s, l, s=6, color="#b9b8b2", lw=0, label="loss (every 10 steps)")
ax.plot(s[k - 1:], ma, color=BLUE, lw=2, label="200-step moving average")
ax.set_ylim(0, 200)
ax.set_xlabel("training step (run2)")
ax.set_ylabel("train loss (SAM3 total loss)")
ax.set_title("Train loss did not trend down (constant LR 1e-4, batch 1)", loc="left", fontsize=11)
ax.text(8000, 190, "val loss: measured once at epoch end = 5.13\n(no per-checkpoint val-loss curve exists)",
        ha="right", va="top", fontsize=8, color=INK2)
ax.legend(loc="upper left", frameon=False, fontsize=8)
save(fig, "fig3_train_loss.png")

# 4) 임계값 곡선 (step 6000 + TTA)
sw = json.load(open(O / "val_table_postproc.json"))["sweep"]["6000+TTA"]
t = sorted(sw, key=float)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot([float(x) for x in t], [sw[x][0] for x in t], color=BLUE, lw=2, marker="o", ms=6, markeredgecolor=SURF, markeredgewidth=1.5)
for th, lab, xy in ((0.5, "0.5 (default): 0.8341", (0.53, 0.842)), (0.4, "0.4 (best): 0.8496", (0.31, 0.856))):
    v = sw[f"{th:.2f}"][0]
    ax.annotate(lab, xy=(th, v), xytext=xy, fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_ylim(0.705, 0.87)
ax.set_xlabel("threshold on probability map")
ax.set_ylabel("val J&F")
ax.set_title("Threshold sweep, SAM3+LoRA(6000) + TTA (paints hair too narrow at 0.5)", loc="left", fontsize=11)
save(fig, "fig4_threshold.png")
