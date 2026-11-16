"""U-Net++ 3클래스(배경 0 / 얼굴 1 / 머리카락 2) 학습·추론. 2026-11-12 사용자 지시 마지막 실험 1단계.

기존 이진 U-Net++(unetpp_train.py)와 같은 설정에서 출력만 3클래스로 바꾼 것. 채점·앙상블에는 머리카락 확률(softmax의 2번)만 쓴다.
기존 이진 결과(outputs/unetpp, prob_cache/unetpp)는 건드리지 않는다 → 이 스크립트는 outputs/unetpp3, prob_cache/unetpp3만 쓴다.

모델: smp.UnetPlusPlus(encoder resnet34, encoder_weights imagenet, classes 3)
데이터: manifest 원래 분할 train 8,000장 학습, val 1,000장으로 저장본 고르기 (test 안 씀). 512 그대로
정답: 0 배경 · 1 얼굴 · 2 머리카락 그대로, 255는 손실에서 제외
증강: 이진과 동일 — 좌우 반전, 크기 0.85~1.15·회전 ±10°(새 가장자리는 255로 채움), 대비 ±15%·밝기 ±20
손실: 교차 엔트로피(ignore_index=255) + 3클래스 soft dice 평균(무시 픽셀 제외)  ← 이진의 BCE+dice를 3클래스로 옮긴 것
최적화: AdamW lr 3e-4, weight decay 1e-4, warmup 300스텝 + cosine 감소, fp16 AMP, grad clip 1.0, 시드 42, 배치 8, 20에폭
저장: --save_every 스텝마다 ckpt_step{N}.pt + val J&F(머리카락 확률 ≥ 0.5, TTA 없음, labels="hairseg") → 최고면 best.pt

  python unetpp3_train.py train --epochs 20 --bs 8 --save_every 500 [--max_steps 60 --val_limit 50 --out smoke]
  python unetpp3_train.py infer --ckpt ../outputs/unetpp3/best.pt   # val 머리카락 확률(원본+반전) → prob_cache/unetpp3
결과: outputs/unetpp3[/<out>]/{ckpt_step*.pt, best.pt, log.jsonl}
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

WS = Path("/home/azureuser/workspace")
DATA = Path("/mnt/hairseg-v1-10k")
OUT_ROOT = WS / "outputs" / "unetpp3"
CACHE = WS / "outputs" / "prob_cache" / "unetpp3"
sys.path.insert(0, str(WS))
sys.path.insert(0, str(WS / "hairseg_tools"))
import eval_methods as em  # noqa: E402
from eval_val import split_rows  # noqa: E402
import unetpp_train as U  # noqa: E402  (증강·정규화는 이진과 같은 코드를 그대로 씀)

NC, HAIR = 3, 2


def build():
    import segmentation_models_pytorch as smp
    return smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=NC)


class DS3(U.DS):
    """이진 DS와 같은 증강, 정답만 0/1/2/255 그대로"""

    def __getitem__(self, k):
        r = self.rows[k]
        img = np.asarray(Image.open(DATA / r["image"]).convert("RGB"))
        gt = np.asarray(Image.open(DATA / r["mask"]))
        if self.aug:
            import cv2
            if not hasattr(self, "_rng"):
                self._rng = np.random.default_rng(torch.initial_seed() % 2**32)
            rng = self._rng
            if rng.random() < 0.5:
                img, gt = img[:, ::-1], gt[:, ::-1]
            if rng.random() < 0.7:
                h, w = gt.shape
                M = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(-10, 10)), float(rng.uniform(0.85, 1.15)))
                img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                gt = cv2.warpAffine(np.ascontiguousarray(gt), M, (w, h), flags=cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-20, 20), 0, 255)
        return U.norm(np.asarray(img)), torch.from_numpy(np.ascontiguousarray(gt).astype(np.int64))


def loss_fn(logit, y):
    ce = F.cross_entropy(logit, y, ignore_index=255)
    v = (y != 255).unsqueeze(1).float()
    oh = F.one_hot(y.clamp(max=NC - 1), NC).permute(0, 3, 1, 2).float() * v
    p = logit.softmax(1) * v
    dice = 1 - (2 * (p * oh).sum((2, 3)) + 1) / (p.sum((2, 3)) + oh.sum((2, 3)) + 1)   # (B, 3)
    return ce + dice.mean()


@torch.inference_mode()
def hair_prob(net, x):
    """x: (B,3,H,W) 정규화된 입력 → (B,H,W) 머리카락 확률"""
    with torch.autocast("cuda", dtype=torch.float16):
        return net(x).float().softmax(1)[:, HAIR]


def predict(net, img, flip=False):
    x = U.norm(img)[None].cuda()
    p = hair_prob(net, x)[0]
    if flip:
        pf = hair_prob(net, torch.flip(x, [3]))[0].flip(1)
        return p.cpu().numpy(), pf.cpu().numpy()
    return p.cpu().numpy()


def val_jf(net, rows):
    net.eval()
    s = []
    for r in rows:
        img = np.asarray(Image.open(DATA / r["image"]).convert("RGB"))
        gt = np.asarray(Image.open(DATA / r["mask"]))
        s.append(em.jf_score(gt, predict(net, img) >= 0.5, labels="hairseg", return_parts=True))
    net.train()
    return np.mean(s, 0)


def cmd_train(a):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    out = OUT_ROOT / a.out if a.out else OUT_ROOT
    if (out / "log.jsonl").exists() and not a.out:
        raise SystemExit(f"{out}에 이미 학습 기록이 있음 — 덮어쓰지 않고 멈춤")
    out.mkdir(parents=True, exist_ok=True)
    tr, va = split_rows("train"), split_rows("val")
    va = va[: a.val_limit] if a.val_limit else va
    g = torch.Generator().manual_seed(42)
    dl = torch.utils.data.DataLoader(DS3(tr, True), batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
                                     persistent_workers=True, pin_memory=True, generator=g)
    net = build().cuda().train()
    print(f"U-Net++ 3클래스 ResNet-34 · 파라미터 {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M · 학습 {len(tr)}장 · "
          f"고르기 val {len(va)}장 · 에폭당 {len(dl)}스텝", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.max_steps or a.epochs * len(dl)
    warm = min(300, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda")
    log = open(out / "log.jsonl", "a")
    step, best, t0, run = 0, -1.0, time.perf_counter(), []
    torch.cuda.reset_peak_memory_stats()
    while step < total:
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logit = net(x)
            loss = loss_fn(logit.float(), y)
            if not torch.isfinite(loss):
                raise SystemExit(f"step {step + 1}: 손실이 유한하지 않음({loss.item()}) — 멈춤")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run.append(loss.item())
            if step % 50 == 0:
                el = time.perf_counter() - t0
                print(f"step {step}/{total} loss {np.mean(run[-50:]):.4f} · {el / step:.3f}s/스텝 · "
                      f"VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f}GB · 남은 {el / step * (total - step) / 60:.0f}분", flush=True)
            if step % a.save_every == 0 or step == total:
                tv = time.perf_counter()
                jf, j, f = val_jf(net, va)
                torch.save({"state": net.state_dict(), "step": step}, out / f"ckpt_step{step}.pt")
                rec = {"step": step, "epoch": step / len(dl), "loss": float(np.mean(run[-a.save_every:])), "val_jf": float(jf),
                       "val_j": float(j), "val_f": float(f), "val_sec": time.perf_counter() - tv,
                       "sec_per_step": (time.perf_counter() - t0) / step, "max_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
                       "lr": sched.get_last_lr()[0], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                mark = ""
                if jf > best:
                    best = float(jf)
                    torch.save({"state": net.state_dict(), "step": step, "val_jf": best}, out / "best.pt")
                    mark = " ← 최고"
                print(f"[저장] step {step} · val J&F {jf:.4f} (J {j:.4f} F {f:.4f}) · 채점 {rec['val_sec']:.0f}s{mark}", flush=True)
            if step >= total:
                break
    print(f"끝: 최고 val J&F {best:.4f} → {out / 'best.pt'}")


def cmd_infer(a):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)   # 직접 만든 저장본
    net = build().cuda().eval()
    net.load_state_dict(ck["state"])
    if CACHE.exists() and any(CACHE.glob("*.npz")):
        raise SystemExit(f"{CACHE}에 이미 확률 지도가 있음 — 덮어쓰지 않고 멈춤")
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = split_rows("val")
    for r in rows:
        img = np.asarray(Image.open(DATA / r["image"]).convert("RGB"))
        p, pf = predict(net, img, flip=True)
        np.savez_compressed(CACHE / f"{r['id']}.npz", p=(p * 255).round().astype(np.uint8), pf=(pf * 255).round().astype(np.uint8))
    (CACHE / "meta.json").write_text(json.dumps({"ckpt": str(a.ckpt), "step": ck["step"], "n": len(rows), "flip": True,
                                                 "classes": NC, "prob": "softmax channel 2 (hair)"}, indent=1))
    print("저장:", CACHE, "· step", ck["step"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("train")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--max_steps", type=int)
    p.add_argument("--val_limit", type=int)
    p.add_argument("--out", default="")
    p = sp.add_parser("infer")
    p.add_argument("--ckpt", required=True)
    a = ap.parse_args()
    {"train": cmd_train, "infer": cmd_infer}[a.cmd](a)
