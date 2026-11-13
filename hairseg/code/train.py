"""SegFormer-B2 학습 (3클래스, ignore 255). 공식 train 8k로 학습, 공식 val 1k의 J&F(머리카락)로 최고 모델 저장.

  python train.py --out ~/outputs/b2                     # 본 학습 (30 epoch)
  python train.py --out ~/outputs/smoke --max-steps 50   # 스모크 테스트
  python train.py --out ~/outputs/b2_bw --bw 4 --band 3  # 경계 가중 CE (11/11 저녁 실험 A)
  python train.py --out ~/outputs/b3 --arch b3           # 백본 B3 (11/12), 나머지 기준선과 같음
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import HAIR, IGNORE, HairDS, build_model, em, seed_all, worker_init


def boundary_band(target, band):
    """정답 머리카락 경계 ±band px 띠 (B,H,W) bool. 머리카락과 '무시 아닌 비머리카락'이 맞닿는 곳만 (무시 영역 가장자리는 뺌)."""
    k = 2 * band + 1
    hair = (target == HAIR).float()[:, None]
    other = ((target != HAIR) & (target != IGNORE)).float()[:, None]
    dil = lambda m: F.max_pool2d(m, k, stride=1, padding=band)[:, 0] > 0
    return dil(hair) & dil(other) & (target != IGNORE)


def loss_fn(logits, target, dice_w=0.5, bw=0.0, band=3):
    """CrossEntropy(ignore 255) + dice_w × Dice(머리카락). float32로 계산.
    bw>0이면 경계 가중 CE: 정답 머리카락 경계 ±band px 픽셀의 CE 가중치 = 1+bw, 나머지 1 (가중 평균)."""
    lg = F.interpolate(logits.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
    valid = (target != IGNORE).float()
    if bw > 0:
        px = F.cross_entropy(lg, target, ignore_index=IGNORE, reduction="none")
        w = (1 + bw * boundary_band(target, band).float()) * valid
        ce = (px * w).sum() / w.sum().clamp_min(1)
    else:
        ce = F.cross_entropy(lg, target, ignore_index=IGNORE)
    p = torch.softmax(lg, 1)[:, HAIR] * valid
    g = (target == HAIR).float()
    dice = 1 - (2 * (p * g).sum() + 1) / (p.sum() + g.sum() + 1)
    return ce + dice_w * dice, ce.detach(), dice.detach()


@torch.no_grad()
def validate(model, loader, device):
    """val 전체: 로짓을 원본 크기로 키운 뒤 argmax → 머리카락 마스크 → em.jf_score (팀 채점과 같은 함수)"""
    model.eval()
    jf, j, f = [], [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(pixel_values=x.to(device, non_blocking=True)).logits
        lg = F.interpolate(lg.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
        pred = (lg.argmax(1) == HAIR).cpu().numpy()
        for g, p in zip(y.numpy().astype(np.uint8), pred):
            a, b, c = em.jf_score(g, p, labels="hairseg", return_parts=True)
            jf.append(a), j.append(b), f.append(c)
    model.train()
    return float(np.mean(jf)), float(np.mean(j)), float(np.mean(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr-enc", type=float, default=6e-5)
    ap.add_argument("--lr-dec", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--dice", type=float, default=0.5)
    ap.add_argument("--arch", default="b2", choices=["b2", "b3"], help="SegFormer 백본 크기")
    ap.add_argument("--aug", default="base", choices=["base", "strong"], help="strong = 증강 강화 (common.augment_strong)")
    ap.add_argument("--bw", type=float, default=0.0, help="경계 가중 CE: 경계 띠 픽셀 추가 가중치 (0=끔, 기준선과 같음)")
    ap.add_argument("--band", type=int, default=3, help="경계 띠 반폭 px (채점 F의 허용 거리 ±3px와 맞춤)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0, help="스모크 테스트: 이 스텝까지만 돌고 val·저장까지 확인")
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(f"{out}/config.json", "w"), indent=1)
    seed_all(a.seed)
    dev = "cuda"
    torch.backends.cudnn.benchmark = True

    tr_ds, va_ds = HairDS("train", True, a.seed, a.aug), HairDS("val", False)
    g = torch.Generator().manual_seed(a.seed)
    tr = torch.utils.data.DataLoader(tr_ds, a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                                     worker_init_fn=worker_init, generator=g, persistent_workers=False)
    va = torch.utils.data.DataLoader(va_ds, 16, shuffle=False, num_workers=a.workers, pin_memory=True, worker_init_fn=worker_init)

    model = build_model(arch=a.arch).to(dev).train()
    enc = [p for n, p in model.named_parameters() if n.startswith("segformer.")]
    dec = [p for n, p in model.named_parameters() if not n.startswith("segformer.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr_enc}, {"params": dec, "lr": a.lr_dec}], weight_decay=a.wd)
    spe = len(tr)
    total = a.epochs * spe
    warm = spe                                                   # warmup 1 epoch

    def sched(step):
        if step < warm:
            return 1e-3 + (1 - 1e-3) * step / warm
        return max(0.0, 1 - (step - warm) / max(1, total - warm)) ** 1.0   # poly(power 1)

    lr_s = torch.optim.lr_scheduler.LambdaLR(opt, sched)
    scaler = torch.amp.GradScaler("cuda")
    log = open(f"{out}/log.jsonl", "a")
    best, step, t0 = -1.0, 0, time.time()
    print(f"steps/epoch {spe} · total {total} · warmup {warm}", flush=True)

    for ep in range(a.epochs):
        tr_ds.epoch = ep
        tl, n, te = 0.0, 0, time.time()
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(pixel_values=x).logits
            loss, ce, dc = loss_fn(logits, y, a.dice, a.bw, a.band)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            lr_s.step()
            step += 1
            tl += loss.item()
            n += 1
            if step % 50 == 0:
                el = time.time() - t0
                rec = {"step": step, "epoch": ep, "loss": tl / n, "ce": ce.item(), "dice": dc.item(),
                       "lr_enc": opt.param_groups[0]["lr"], "sec_per_step": el / step,
                       "eta_h": el / step * (total - step) / 3600, "vram_gb": torch.cuda.max_memory_allocated() / 2**30}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"), log.flush()
            if a.max_steps and step >= a.max_steps:
                break
        tv = time.time()
        jf, j, f = validate(model, va, dev)
        rec = {"epoch": ep, "step": step, "train_loss": tl / max(n, 1), "val_jf": jf, "val_j": j, "val_f": f,
               "epoch_min": (tv - te) / 60, "val_min": (time.time() - tv) / 60}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"), log.flush()
        ck = {"model": model.state_dict(), "arch": a.arch, "epoch": ep, "step": step, "val_jf": jf}
        torch.save(ck, f"{out}/last.pt")
        if jf > best:
            best = jf
            torch.save(ck, f"{out}/best.pt")
        if a.max_steps and step >= a.max_steps:
            break
    print(json.dumps({"done": True, "best_val_jf": best, "hours": (time.time() - t0) / 3600}), flush=True)


if __name__ == "__main__":
    main()
