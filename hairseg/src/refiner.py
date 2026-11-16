"""시험판 정제기(refiner): SAM3 확률 지도 + 원본 사진 → 경계를 다시 그린 확률 지도. 2026-11-12 사용자 지시 B.

SAM3는 그대로 두고 작은 U-Net만 학습한다. 출력 = logit(SAM3 확률) + 보정값 (보정값이 0이면 SAM3 그대로).

  train: train 일부(prob_cache/train_6000, eval_val.py infer --split train --sample 2000 으로 만든 것)로 학습
         - 10%는 떼어 저장본 고르기에만 쓴다 (valid는 고르는 데 안 씀)
         - 입력 확률 지도 흔들기: 흐리게·1~3px 팽창/침식·온도 → SAM3 출력을 그대로 베끼지 않게
         - 손실: BCE(경계 ±3px 가중 ×5) + dice, 무시(255) 픽셀 제외
  eval:  valid 1,000장. 원본(p)과 반전(pf)에 각각 정제기 → 평균 = 정제기+TTA
         - **판정 기준(미리 고정)**: 정제기+TTA @0.5 vs 6000+TTA@0.4 (0.8496). +0.005 미만이면 포기
         - 참고: 임계값 0.30~0.70 훑기와 반 나눠 고른 추정, 정제기 단독(p만)
         - 공식: em.evaluate_folder → em.compare(기준 pp_6000+TTA_t0.40)

  python refiner.py train [--epochs 15] [--bs 8]
  python refiner.py eval
결과: outputs/refiner/{refiner_best.pt, train_log.jsonl, val_refiner.json}, pred_masks/refiner_*
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

WS = Path("/home/azureuser/workspace")
DATA = Path("/mnt/hairseg-v1-10k")
CACHE = WS / "outputs" / "prob_cache"
OUT = WS / "outputs" / "refiner"
sys.path.insert(0, str(WS))
sys.path.insert(0, str(WS / "hairseg_tools"))
import eval_methods as em  # noqa: E402
from eval_val import split_rows, val_rows  # noqa: E402

TRAIN_CACHE = CACHE / "train_6000"
VAL_CACHE = CACHE / "lora_6000"
BASELINE = {"name": "pp_6000+TTA_t0.40", "jf": 0.8496}
GAIN_MIN = 0.005
THRS = [round(0.30 + 0.05 * k, 2) for k in range(9)]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------- 모델

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Refiner(nn.Module):
    """입력 5채널: RGB(정규화) 3 + SAM3 확률 1 + SAM3 logit/8 1. 출력: logit 보정값 (마지막 층 0 초기화)"""

    def __init__(self, c=24):
        super().__init__()
        ch = [c, 2 * c, 4 * c, 8 * c]
        self.e = nn.ModuleList([block(5, ch[0]), block(ch[0], ch[1]), block(ch[1], ch[2]), block(ch[2], ch[3])])
        self.u = nn.ModuleList([nn.ConvTranspose2d(ch[k + 1], ch[k], 2, stride=2) for k in range(3)])
        self.d = nn.ModuleList([block(2 * ch[k], ch[k]) for k in range(3)])
        self.head = nn.Conv2d(ch[0], 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, rgb, p):
        p = p.clamp(1e-4, 1 - 1e-4)
        lg = torch.log(p) - torch.log1p(-p)
        x = torch.cat([rgb, p, lg / 8], 1)
        skips = []
        for k, e in enumerate(self.e):
            x = e(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips[-1]
        for k in (2, 1, 0):
            x = self.d[k](torch.cat([self.u[k](x), skips[k]], 1))
        return lg + self.head(x)                                  # 최종 logit


# ---------------------------------------------------------------- 데이터

def load_rgb(row):
    return np.asarray(Image.open(DATA / row["image"]).convert("RGB"))


def jitter_prob(p, rng):
    """SAM3 확률 지도 흔들기 (학습 때만)"""
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5, 7]))
        p = cv2.GaussianBlur(p, (k, k), 0)
    if rng.random() < 0.5:
        r = int(rng.integers(1, 4))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        p = cv2.dilate(p, ker) if rng.random() < 0.5 else cv2.erode(p, ker)
    if rng.random() < 0.5:
        t = float(rng.uniform(0.6, 1.6))
        q = np.clip(p, 1e-4, 1 - 1e-4)
        p = 1 / (1 + np.exp(-np.log(q / (1 - q)) / t))
    return p.astype(np.float32)


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, rows, aug):
        self.rows, self.aug = rows, aug

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        r = self.rows[k]
        rng = np.random.default_rng() if self.aug else np.random.default_rng(k)
        img = load_rgb(r).astype(np.float32) / 255
        p = np.load(TRAIN_CACHE / f"{r['id']}.npz")["p"].astype(np.float32) / 255
        gt = np.asarray(Image.open(DATA / r["mask"]))
        if self.aug:
            if rng.random() < 0.5:
                img, p, gt = img[:, ::-1], p[:, ::-1], gt[:, ::-1]
            img = np.clip(img * rng.uniform(0.8, 1.2) + rng.uniform(-0.08, 0.08), 0, 1)
            p = jitter_prob(np.ascontiguousarray(p), rng)
        hair = (gt == 2).astype(np.uint8)
        valid = (gt != 255).astype(np.float32)
        edge = cv2.morphologyEx(hair, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        near = cv2.dilate(edge, np.ones((7, 7), np.uint8)).astype(np.float32)       # 경계 ±3px
        w = valid * (1 + 4 * near)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return (t(((img - MEAN) / STD).transpose(2, 0, 1)), t(p[None]), t(hair[None].astype(np.float32)),
                t(w[None]), t(valid[None]))


def loss_fn(logit, y, w, valid):
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).sum() / w.sum().clamp(min=1)
    pr = torch.sigmoid(logit) * valid
    yy = y * valid
    dice = 1 - (2 * (pr * yy).sum((1, 2, 3)) + 1) / (pr.sum((1, 2, 3)) + yy.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


# ---------------------------------------------------------------- 학습

def cmd_train(a):
    torch.manual_seed(42)
    np.random.seed(42)
    meta = json.load(open(TRAIN_CACHE / "meta.json"))
    by_id = {r["id"]: r for r in split_rows("train")}
    rows = [by_id[i] for i in meta["ids"] if (TRAIN_CACHE / f"{i}.npz").exists()]
    if len(rows) < 100:
        raise SystemExit(f"train 캐시가 {len(rows)}장뿐 — infer --split train 먼저")
    perm = np.random.default_rng(42).permutation(len(rows))
    n_hold = max(len(rows) // 10, 50)
    hold = [rows[i] for i in perm[:n_hold]]
    tr = [rows[i] for i in perm[n_hold:]]
    print(f"학습 {len(tr)}장 · 고르기용 {len(hold)}장 (train에서 뗌)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    dl = torch.utils.data.DataLoader(TrainSet(tr, True), batch_size=a.bs, shuffle=True, num_workers=3, drop_last=True,
                                     persistent_workers=True)
    dh = torch.utils.data.DataLoader(TrainSet(hold, False), batch_size=a.bs, num_workers=3)
    net = Refiner().cuda()
    print(f"정제기 파라미터 {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda")
    log = open(OUT / "train_log.jsonl", "w")
    best = -1
    for ep in range(1, a.epochs + 1):
        net.train()
        t0, run = time.perf_counter(), []
        for rgb, p, y, w, v in dl:
            rgb, p, y, w, v = (x.cuda(non_blocking=True) for x in (rgb, p, y, w, v))
            with torch.autocast("cuda", dtype=torch.float16):
                logit = net(rgb, p)
            loss = loss_fn(logit.float(), y, w, v)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run.append(loss.item())
        # 고르기용 셋: 정제 전(SAM3@0.4)과 정제 후(@0.5) J&F
        net.eval()
        jf_ref, jf_base = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            k = 0
            for rgb, p, y, w, v in dh:
                pr = torch.sigmoid(net(rgb.cuda(), p.cuda()).float()).cpu().numpy()[:, 0]
                for b in range(pr.shape[0]):
                    gt = np.asarray(Image.open(DATA / hold[k]["mask"]))
                    jf_ref.append(em.jf_score(gt, pr[b] >= 0.5, labels="hairseg"))
                    jf_base.append(em.jf_score(gt, p[b, 0].numpy() >= 0.4, labels="hairseg"))
                    k += 1
        rec = {"epoch": ep, "loss": float(np.mean(run)), "hold_jf_refined": float(np.mean(jf_ref)),
               "hold_jf_sam3_t0.4": float(np.mean(jf_base)), "sec": time.perf_counter() - t0,
               "max_vram_gb": torch.cuda.max_memory_allocated() / 2**30}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"ep {ep:2d} loss {rec['loss']:.4f} · 고르기용 J&F 정제 {rec['hold_jf_refined']:.4f} vs SAM3@0.4 "
              f"{rec['hold_jf_sam3_t0.4']:.4f} · {rec['sec']:.0f}s · VRAM {rec['max_vram_gb']:.1f}GB", flush=True)
        if rec["hold_jf_refined"] > best:
            best = rec["hold_jf_refined"]
            torch.save({"state": net.state_dict(), "epoch": ep, "hold_jf": best}, OUT / "refiner_best.pt")
    print(f"저장: refiner_best.pt (고르기용 J&F {best:.4f})")


# ---------------------------------------------------------------- 평가 (valid)

def cmd_eval(a):
    ck = torch.load(OUT / "refiner_best.pt", map_location="cpu")
    net = Refiner().cuda().eval()
    net.load_state_dict(ck["state"])
    print(f"정제기 epoch {ck['epoch']} (고르기용 J&F {ck['hold_jf']:.4f})", flush=True)
    rows = val_rows()
    variants = ["refiner", "refiner+TTA"]
    S = np.zeros((len(rows), len(variants), len(THRS), 3), np.float32)
    probs = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for n, r in enumerate(rows):
            img = load_rgb(r).astype(np.float32) / 255
            z = np.load(VAL_CACHE / f"{r['id']}.npz")
            p, pf = (z[k].astype(np.float32) / 255 for k in ("p", "pf"))
            rgb = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy())[None].cuda()
            rgbf = torch.flip(rgb, [3])
            a0 = torch.sigmoid(net(rgb, torch.from_numpy(p)[None, None].cuda()).float())[0, 0].cpu().numpy()
            a1 = torch.sigmoid(net(rgbf, torch.from_numpy(np.ascontiguousarray(pf[:, ::-1]))[None, None].cuda()).float())
            a1 = a1[0, 0].cpu().numpy()[:, ::-1]                  # 반전 입력의 결과를 다시 뒤집음
            m = {"refiner": a0, "refiner+TTA": (a0 + a1) / 2}
            gt = np.asarray(Image.open(DATA / r["mask"]))
            for vi, v in enumerate(variants):
                for ti, t in enumerate(THRS):
                    S[n, vi, ti] = em.jf_score(gt, m[v] >= t, labels="hairseg", return_parts=True)
            probs[r["id"]] = m
            if (n + 1) % 200 == 0:
                print(f"  {n + 1}/{len(rows)}", flush=True)
    M = S.mean(0)
    t5 = THRS.index(0.5)
    print("\nJ&F (행: 변형, 열: 임계값)")
    print("| 변형 | " + " | ".join(f"{t:.2f}" for t in THRS) + " |\n|---|" + "---|" * len(THRS))
    for vi, v in enumerate(variants):
        print(f"| {v} | " + " | ".join(f"{M[vi, ti, 0]:.4f}" for ti in range(len(THRS))) + " |")
    idx = np.arange(len(rows))
    summary = []
    for vi, v in enumerate(variants):
        held = [S[te][:, vi, int(S[tr][:, vi, :, 0].mean(0).argmax()), 0].mean()
                for tr, te in ((idx % 2 == 0, idx % 2 == 1), (idx % 2 == 1, idx % 2 == 0))]
        b = int(M[vi, :, 0].argmax())
        summary.append({"variant": v, "jf_0.5": float(M[vi, t5, 0]), "j_0.5": float(M[vi, t5, 1]), "f_0.5": float(M[vi, t5, 2]),
                        "best_thr": THRS[b], "jf_best": float(M[vi, b, 0]), "jf_heldout": float(np.mean(held))})

    # 공식 채점: 판정용(정제기+TTA@0.5) + 정제기 단독@0.5
    base_dir = {r["name"]: r["run_dir"] for r in json.load(open(WS / "outputs" / "val_table_postproc.json"))["official"]}[BASELINE["name"]]
    official = []
    for v in ("refiner+TTA", "refiner"):
        name = f"refiner_{v.replace('+', '_')}_t0.50"
        md = WS / "outputs" / "pred_masks" / name
        md.mkdir(parents=True, exist_ok=True)
        for r in rows:
            Image.fromarray(np.where(probs[r["id"]][v] >= 0.5, 255, 0).astype(np.uint8)).save(md / f"{r['id']}.png")
        res = em.evaluate_folder(str(md), data=em.hairseg("val"), name=name, out_dir=str(WS / "outputs" / "eval_runs"), verbose=False)
        official.append({k: res[k] for k in ("name", "j", "f", "jf", "n", "run_dir")})
        print(f"\n공식 {name}: J&F {res['jf']:.4f} J {res['j']:.4f} F {res['f']:.4f}", flush=True)
        em.compare(res["run_dir"], base_dir)

    gain = official[0]["jf"] - BASELINE["jf"]
    verdict = "계속 검토" if gain >= GAIN_MIN else "포기 (사전 기준 +0.005 미만)"
    print(f"\n| 변형 | J&F@0.5 | J | F | 최적 임계값 | J&F@최적 | 반 나눠 고른 추정 |\n|---|---|---|---|---|---|---|")
    for s in summary:
        print(f"| {s['variant']} | {s['jf_0.5']:.4f} | {s['j_0.5']:.4f} | {s['f_0.5']:.4f} | {s['best_thr']:.2f} | "
              f"{s['jf_best']:.4f} | {s['jf_heldout']:.4f} |")
    print(f"\n판정: 정제기+TTA@0.5 {official[0]['jf']:.4f} − 기준 {BASELINE['jf']} = {gain:+.4f} → {verdict}")
    json.dump({"checkpoint_epoch": ck["epoch"], "sweep": M.tolist(), "thrs": THRS, "summary": summary,
               "official": official, "baseline": BASELINE, "gain": gain, "verdict": verdict},
              open(OUT / "val_refiner.json", "w"), ensure_ascii=False, indent=1)
    print("저장:", OUT / "val_refiner.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("train")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    sp.add_parser("eval")
    a = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval}[a.cmd](a)
