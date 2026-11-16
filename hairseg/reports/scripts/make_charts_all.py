"""11/11~11/13 전체 실험 보고서용 그래프 → outputs/report_all/*.png (기존 로그·표만 읽음, GPU 안 씀)
2026-11-16: 마지막 실험(11/13 04:04 KST test 1회) 기준으로 갱신 — figA에 최종 모델·test 점수, figC·figE에 U-Net++ 3클래스 추가"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

O = Path("/home/azureuser/workspace/outputs")
D = O / "report_all"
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


def line(ax, x, y, col, lab=None, ms=5):
    ax.plot(x, y, color=col, lw=2, marker="o", ms=ms, markeredgecolor=SURF, markeredgewidth=1.2)
    if lab:
        ax.text(x[-1] + (x[-1] - x[0]) * 0.015, y[-1], lab, va="center", color=INK, fontsize=9)


# A) 전체 점수 비교 (각 모델·조합의 최고 설정)
un = [json.loads(l) for l in open(O / "unetpp" / "log.jsonl")]
un3 = [json.loads(l) for l in open(O / "unetpp3" / "log.jsonl")]
ub = max(un, key=lambda r: r["val_jf"])
# val 점수는 표 파일에서, test 점수는 test_table_final.json에서 읽는다 (test는 1회 채점한 5개만)
S4 = {s["combo"]: s for s in json.load(open(O / "val_table_ensemble4.json"))["summary"]}
TT = json.load(open(O / "test_table_final.json"))["results"]
tj = lambda k: TT[k]["test_jf"]
rows = [  # (이름, val J&F, test J&F 또는 None, 종류)
    ("SAM3 zero-shot (no LoRA)", 0.7667, tj(1), "base"),
    ("Sapiens2 zero-shot + TTA, thr 0.75", S4["sapiens2"]["jf"], None, "base"),
    ("SAM3+LoRA(8000), end of epoch", 0.8204, None, "base"),
    ("SAM3+LoRA(6000)", 0.8321, None, "base"),
    ("SAM3+LoRA(6000) + TTA", 0.8341, None, "base"),
    ("SAM3+LoRA(6000) + TTA, thr 0.4", S4["sam3"]["jf"], tj(2), "base"),
    ("SAM3+LoRA + refiner (dropped)", 0.8500, None, "base"),
    ("SAM3 ckpt ensemble (dropped)", 0.8511, None, "base"),
    ("SAM3+LoRA 0.9 + Sapiens2 0.1", S4["sam3+sapiens2"]["jf"], None, "base"),
    ("U-Net++ binary + multi-scale TTA", S4["unetpp"]["jf"], tj(3), "base"),
    ("U-Net++ 3-class + multi-scale TTA", S4["unetpp3"]["jf"], tj(4), "base"),
    ("SAM3+LoRA 0.6 + U-Net++ binary 0.4", S4["sam3+unetpp"]["jf"], None, "base"),
    ("FINAL: SAM3+LoRA 0.6 + U-Net++ 3-class 0.4", S4["sam3+unetpp3"]["jf"], tj(0), "best"),
    ("SAM3+LoRA + U-Net++ binary + 3-class", S4["sam3+unetpp+unetpp3"]["jf"], None, "base"),
    ("all 4 models (val best, not chosen)", S4["sam3+sapiens2+unetpp+unetpp3"]["jf"], None, "base"),
]
assert TT[0]["role"] == "최종 조합" and abs(S4["sam3+unetpp3"]["jf"] - TT[0]["val_jf"]) < 1e-9
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(9, 6.2))
y = np.arange(len(rows))
col = {"base": "#9fb9dc", "best": BLUE}
ax.barh(y, [v - 0.74 for _, v, _, _ in rows], left=0.74, height=0.62, color=[col[k] for *_, k in rows])
for yi, (_, v, t, k) in zip(y, rows):
    if t is None:
        ax.text(v + 0.0015, yi, f"{v:.4f}", va="center", fontsize=9, color=INK)
    else:
        ax.scatter([t], [yi], marker="D", s=46, color=ORANGE, edgecolor=SURF, linewidth=1.2, zorder=3)
        ax.text(max(v, t) + 0.0025, yi, f"{v:.4f}  |  test {t:.4f}", va="center", fontsize=9, color=INK)
ax.axvline(0.9, color=INK2, lw=1.2, ls="--")
ax.text(0.9015, len(rows) - 0.6, "target 0.9", ha="left", va="center", color=INK2, fontsize=9)
ax.set_yticks(y, [r[0] for r in rows])
ax.set_xlim(0.74, 0.93)
ax.set_ylim(-1, len(rows))
ax.set_xlabel("J&F (1,000 images each)")
ax.set_title("Best setting per model / combination\nbars = val, diamonds = test (scored once, after the final choice was fixed)",
             loc="left", fontsize=10)
ax.grid(axis="y", visible=False)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="final model (val)"), Patch(color="#9fb9dc", label="other (val)"),
                   Line2D([], [], marker="D", ls="", color=ORANGE, label="test")],
          loc="lower left", bbox_to_anchor=(0.56, 0.07), frameon=False, fontsize=8)
save(fig, "figA_all_scores.png")

# B) SAM3+LoRA: train loss(위) vs val 점수(아래) — 두 척도라 한 축에 겹치지 않고 위아래로
r = [json.loads(l) for l in open(O / "step_log.jsonl") if '"loss"' in l]
s, l = np.array([x["step"] for x in r]), np.array([x["loss"] for x in r])
k = 20
ma = np.convolve(l, np.ones(k) / k, mode="valid")
ck = {x["name"]: x for x in json.load(open(O / "val_table_ckpts.json"))}
order = [(2000, "lora_s2000"), (3000, "lora_s3000"), (4000, "lora_1600"), (5000, "lora_s5000"), (6000, "lora_s6000"),
         (7000, "lora_s7000"), (8000, "lora_final")]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]})
a1.scatter(s, l, s=5, color="#c4c3bd", lw=0)
a1.plot(s[k - 1:], ma, color=BLUE, lw=2)
a1.set_ylim(0, 160)
a1.set_ylabel("train loss")
a1.set_title("SAM3+LoRA run2: train loss (top) vs val score by checkpoint (bottom)", loc="left", fontsize=11)
a1.text(7950, 150, "grey = every 10 steps, blue = 200-step mean\nval loss: only once at epoch end = 5.13 (different formula, not comparable)",
        ha="right", va="top", fontsize=8, color=INK2)
xs = [a for a, _ in order]
for key, c, lab in (("j", ORANGE, "J"), ("jf", BLUE, "J&F"), ("f", AQUA, "F")):
    line(a2, xs, [ck[n][key] for _, n in order], c, lab)
a2.axvline(6000, color=INK2, lw=0.8, ls=":")
a2.text(6050, 0.70, "chosen: 6000", fontsize=8, color=INK2)
a2.set_ylim(0.69, 0.93)
a2.set_xlim(-100, 8700)
a2.set_ylabel("val score (thr 0.5)")
a2.set_xlabel("training step")
save(fig, "figB_sam3_train_vs_val.png")

# C) U-Net++ 이진·3클래스: train loss vs val 점수 (500스텝마다). 손실 식이 달라(BCE+dice / CE+dice) 왼쪽·오른쪽으로 나눔
fig, axs = plt.subplots(2, 2, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]})
for c_, (log_, name_, lossname) in enumerate(((un, "binary", "BCE+dice"), (un3, "3-class", "CE+dice (3 classes)"))):
    a1, a2 = axs[0, c_], axs[1, c_]
    st = [x["step"] for x in log_]
    b_ = max(log_, key=lambda r: r["val_jf"])
    line(a1, st, [x["loss"] for x in log_], BLUE, ms=4)
    a1.set_ylabel(f"train loss ({lossname})")
    a1.set_title(f"U-Net++ {name_} (ResNet-34), 20 epochs", loc="left", fontsize=11)
    a1.text(st[-1], max(x["loss"] for x in log_), "mean of last 500 steps\nval loss not logged (val J&F used instead)",
            ha="right", va="top", fontsize=8, color=INK2)
    for key, c, lab in (("val_j", ORANGE, "J"), ("val_jf", BLUE, "J&F"), ("val_f", AQUA, "F")):
        line(a2, st, [x[key] for x in log_], c, lab, ms=4)
    a2.axvline(b_["step"], color=INK2, lw=0.8, ls=":")
    a2.text(b_["step"] - 300, 0.645, f"best: step {b_['step']} = {b_['val_jf']:.4f}", ha="right", fontsize=8, color=INK2)
    a2.axhline(0.8496, color=INK2, lw=1, ls="--")
    a2.text(6000, 0.8496 + 0.004, "SAM3+LoRA best 0.8496 (TTA + thr 0.4)", fontsize=8, color=INK2, va="bottom")
    a2.set_ylim(0.63, 0.94)
    a2.set_xlim(0, 22000)
    a2.set_ylabel("val score (thr 0.5, no TTA)")
    a2.set_xlabel("training step (1 epoch = 1,000 steps)")
save(fig, "figC_unetpp_train_vs_val.png")

# D) 정제기: train loss vs 고르기용 J&F
rf = [json.loads(l) for l in open(O / "refiner" / "train_log.jsonl")]
ep = [x["epoch"] for x in rf]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True)
line(a1, ep, [x["loss"] for x in rf], BLUE, ms=4)
a1.set_ylabel("train loss")
a1.set_title("Refiner pilot: train loss (top) vs held-out score (bottom)", loc="left", fontsize=11)
line(a2, ep, [x["hold_jf_refined"] for x in rf], BLUE, "refined", ms=4)
a2.axhline(rf[0]["hold_jf_sam3_t0.4"], color=INK2, lw=1, ls="--")
a2.text(1, rf[0]["hold_jf_sam3_t0.4"] + 0.0004, "SAM3 input alone (thr 0.4)", fontsize=8, color=INK2)
a2.set_ylim(0.834, 0.8445)
a2.set_ylabel("held-out J&F\n(200 train images)")
a2.set_xlabel("epoch")
a2.set_xlim(0.5, 16.8)
save(fig, "figD_refiner_train_vs_holdout.png")


# E) 학습 곡선 (사용자 예시: x=에폭, y=손실, training/validation). validation loss는 기록이 없어 training만 그림
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
# SAM3+LoRA: 1에폭(8,000스텝) → x를 에폭 단위(0~1)로
r = [json.loads(l) for l in open(O / "step_log.jsonl") if '"loss"' in l]
s, l = np.array([x["step"] for x in r]) / 8000, np.array([x["loss"] for x in r])
k = 20
axs[0].plot(s[k - 1:], np.convolve(l, np.ones(k) / k, mode="valid"), color=BLUE, lw=2)
axs[0].scatter([1.0], [5.13], color=ORANGE, s=40, zorder=3)
axs[0].annotate("validation loss\n(once, epoch end) 5.13", xy=(1.0, 5.13), xytext=(0.35, 20), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
axs[0].set_title("SAM3+LoRA (run2, 1 epoch)", loc="left", fontsize=10)
axs[0].set_xlabel("epoch")
axs[0].set_ylabel("loss")
axs[0].text(0.98, 0.95, "training (200-step mean)", transform=axs[0].transAxes, ha="right", va="top", fontsize=8, color=BLUE)
axs[0].set_ylim(0, 110)
# U-Net++: 500스텝마다 = 0.5에폭
axs[1].plot([x["epoch"] for x in un], [x["loss"] for x in un], color=BLUE, lw=2)
axs[1].set_title("U-Net++ binary (20 epochs)", loc="left", fontsize=10)
axs[1].set_xlabel("epoch")
axs[1].text(0.98, 0.95, "training", transform=axs[1].transAxes, ha="right", va="top", fontsize=8, color=BLUE)
axs[1].text(0.98, 0.80, "validation loss: not recorded", transform=axs[1].transAxes, ha="right", va="top", fontsize=8, color=INK2)
# U-Net++ 3클래스
axs[2].plot([x["epoch"] for x in un3], [x["loss"] for x in un3], color=BLUE, lw=2)
axs[2].set_title("U-Net++ 3-class (20 epochs)", loc="left", fontsize=10)
axs[2].set_xlabel("epoch")
axs[2].text(0.98, 0.95, "training", transform=axs[2].transAxes, ha="right", va="top", fontsize=8, color=BLUE)
axs[2].text(0.98, 0.80, "validation loss: not recorded", transform=axs[2].transAxes, ha="right", va="top", fontsize=8, color=INK2)
# 정제기
axs[3].plot(ep, [x["loss"] for x in rf], color=BLUE, lw=2)
axs[3].set_title("Refiner pilot (15 epochs)", loc="left", fontsize=10)
axs[3].set_xlabel("epoch")
axs[3].text(0.98, 0.95, "training", transform=axs[3].transAxes, ha="right", va="top", fontsize=8, color=BLUE)
axs[3].text(0.98, 0.80, "validation loss: not recorded", transform=axs[3].transAxes, ha="right", va="top", fontsize=8, color=INK2)
fig.suptitle("Learning curves: training loss (validation loss was not logged per epoch)", x=0.01, ha="left", fontsize=11)
save(fig, "figE_learning_curves.png")
