#!/usr/bin/env python
"""SegFormer-B5 · hairseg-v1-10k 학습 (B1: 3클래스 배경·얼굴·머리카락, C1: CrossEntropy ignore_index=255)

  python train_segformer.py --init a --epochs 5 --name init-a-5ep
  python train_segformer.py --init b --epochs 5 --name init-b-5ep
  --smoke : 20스텝 학습 + val 16장 채점 (코드 동작 확인용)

  C2 경계 가중 손실 (best.pt에서 이어서, 대조군과 같은 조건 · 손실만 다름):
  python train_segformer.py --init a --resume runs/main-a-20ep/best.pt --epochs 5 --lr 1.5e-5 --warmup 100 --boundary-lambda 4 --name c2-l4-ft5
  python train_segformer.py --init a --resume runs/main-a-20ep/best.pt --epochs 5 --lr 1.5e-5 --warmup 100 --boundary-lambda 0 --name c2-ctrl-ft5

채점은 eval_methods(em)를 import해서 쓴다. 매 에폭 끝에 val 1,000장 J&F를 재고, 가장 높은 에폭을 best.pt로 저장한다.
"""
import argparse, csv, json, random, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # ~/workspace
import eval_methods as em

INITS = {"a": "nvidia/mit-b5", "b": "nvidia/segformer-b5-finetuned-ade-640-640"}
ROOT = Path("/mnt/hairseg-v1-10k")
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255     # ImageNet 평균·표준편차 (SegFormer 사전학습과 같은 정규화)
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
HAIR = 2


def manifest(split):
    return [r for r in csv.DictReader(open(ROOT / "manifest.csv", encoding="utf-8")) if r["split"] == split]


def to_tensor(img):                                        # (H, W, 3) uint8 RGB → (3, H, W) float 정규화
    return torch.from_numpy(((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())


class HairSeg(Dataset):
    def __init__(self, rows, flip):
        self.rows, self.flip = rows, flip

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.cvtColor(cv2.imread(str(ROOT / r["image"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(ROOT / r["mask"]), cv2.IMREAD_UNCHANGED)
        if self.flip and random.random() < 0.5:            # 좌우 뒤집기 (얼굴은 좌우 대칭이라 라벨 뜻이 안 바뀜)
            img, mask = img[:, ::-1], mask[:, ::-1]
        return to_tensor(img), torch.from_numpy(mask.astype(np.int64).copy())


def logits_full(model, x):                                 # 1/4 해상도 출력 → 입력 크기로 쌍선형 보간 (③ a)
    lo = model(pixel_values=x).logits
    return F.interpolate(lo, size=x.shape[-2:], mode="bilinear", align_corners=False)


def boundary_weight(y, band=3, lam=4.0):
    """정답 머리카락 윤곽 ±band px(정사각 이웃) 안 픽셀 = 1 + lam, 나머지 유효 픽셀 = 1, 무시(255) = 0.

    윤곽 = 머리카락(2)과 '무시가 아닌 나머지'(0·1)가 맞닿는 곳. 무시 영역·사진 테두리와 맞닿은 곳은 윤곽이 아님 (채점 F와 같은 취지)
    """
    valid = y != 255
    hair = (y == HAIR).float()[:, None]
    other = ((y != HAIR) & valid).float()[:, None]
    k = 2 * band + 1
    near_hair = F.max_pool2d(hair, k, 1, band)[:, 0] > 0
    near_other = F.max_pool2d(other, k, 1, band)[:, 0] > 0
    return torch.where(valid, 1.0 + lam * (near_hair & near_other).float(), torch.zeros((), device=y.device))


def weighted_ce(lo, y, w):
    """픽셀별 CrossEntropy × 가중치 / 가중치 합. lam=0이면 CrossEntropyLoss(ignore_index=255)와 같다"""
    ce = F.cross_entropy(lo, y, ignore_index=255, reduction="none")
    return (ce * w).sum() / w.sum().clamp(min=1)


def make_predict(model):
    @torch.no_grad()
    def predict(imgs):                                     # em.evaluate(batch_size>1) 형식: 사진 리스트 → 마스크 리스트
        x = torch.stack([to_tensor(im) for im in imgs]).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            lo = logits_full(model, x)
        return list((lo.argmax(1) == HAIR).cpu().numpy())   # 3클래스 중 머리카락(2)으로 고른 픽셀 = 머리카락 마스크
    return predict


def split_by_tags(per, rows):                              # README 권장: 어려운 경우(tags 있음)·아닌 경우 따로
    hard = {r["id"]: bool(r["tags"]) for r in rows}
    out = {}
    for key, sel in (("hard", True), ("easy", False)):
        v = [p for p in per if hard[p["id"]] == sel]
        out[key] = {"n": len(v), **{k: float(np.mean([p[k] for p in v])) if v else float("nan") for k in ("jf", "j", "f")}}
    return out


def validate(model, out_dir, name, limit=None, save_masks=False):
    model.eval()
    res = em.evaluate(make_predict(model), name=name, data=em.hairseg("val"), out_dir=out_dir, limit=limit,
                      batch_size=8, save_masks=save_masks, verbose=False)
    model.train()
    return res, split_by_tags(res["per_image"], manifest("val"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", choices=list(INITS), required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)      # SegFormer 논문 기본값 (AdamW, poly 감쇠)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)     # 처음 500스텝 학습률을 0에서 올림 (무작위 디코더가 인코더를 망가뜨리지 않게)
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "runs"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", help="이 가중치에서 이어서 학습 (옵티마이저는 새로 시작)")
    ap.add_argument("--boundary-lambda", type=float, default=0.0, help="C2: 머리카락 윤곽 근처 픽셀 가중치 = 1 + lambda (0 = 보통 CE)")
    ap.add_argument("--boundary-band", type=int, default=3, help="C2: 윤곽 ±px")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    run = Path(a.out) / a.name
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "log.txt", "a", encoding="utf-8")
    say = lambda s: (print(s, flush=True), log.write(s + "\n"), log.flush())
    json.dump(vars(a) | {"checkpoint": INITS[a.init]}, open(run / "config.json", "w"), indent=1)

    model = SegformerForSemanticSegmentation.from_pretrained(
        INITS[a.init], num_labels=3, id2label={0: "background", 1: "face", 2: "hair"},
        label2id={"background": 0, "face": 1, "hair": 2}, ignore_mismatched_sizes=True)
    if a.resume:
        model.load_state_dict(torch.load(a.resume, map_location="cpu"))
    model = model.cuda().train()

    g = torch.Generator(); g.manual_seed(a.seed)
    dl = DataLoader(HairSeg(manifest("train"), flip=not a.no_flip), batch_size=a.bs, shuffle=True, drop_last=True,
                    num_workers=a.workers, pin_memory=True, persistent_workers=True, generator=g,
                    worker_init_fn=lambda w: random.seed(a.seed + w + 1000 * torch.initial_seed() % 997))
    steps_per_ep = 20 if a.smoke else len(dl)
    total = steps_per_ep * (1 if a.smoke else a.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / a.warmup if s < a.warmup else (1 - (s - a.warmup) / max(1, total - a.warmup)) ** 1.0)
    scaler = torch.amp.GradScaler()

    say(f"[{a.name}] init={a.init} ({INITS[a.init]}) · resume={a.resume} · 경계 가중 λ={a.boundary_lambda} ±{a.boundary_band}px · "
        f"lr={a.lr} · warmup={a.warmup} · epochs={a.epochs} · bs={a.bs} · {steps_per_ep}스텝/에폭 · 총 {total}스텝")
    best, step, t0 = -1.0, 0, time.time()
    hist = []
    for ep in range(1, (1 if a.smoke else a.epochs) + 1):
        run_loss, n = 0.0, 0
        for i, (x, y) in enumerate(dl):
            if i >= steps_per_ep:
                break
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                lo = logits_full(model, x)
            loss = weighted_ce(lo.float(), y, boundary_weight(y, a.boundary_band, a.boundary_lambda))
            if not torch.isfinite(loss):
                raise RuntimeError(f"손실이 {loss.item()} (스텝 {step})")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            step += 1; run_loss += loss.item(); n += 1
            if step % 100 == 0 or a.smoke:
                el = time.time() - t0
                say(f"  ep {ep} step {step}/{total} · loss {run_loss / n:.4f} · lr {sched.get_last_lr()[0]:.2e} · "
                    f"{el / 60:.1f}분 · 남은 학습 약 {el / step * (total - step) / 60:.0f}분")
        res, tags = validate(model, run / "eval", f"{a.name}-ep{ep}", limit=16 if a.smoke else None)
        row = {"epoch": ep, "train_loss": run_loss / max(n, 1), "val_jf": res["jf"], "val_j": res["j"], "val_f": res["f"],
               "hard": tags["hard"], "easy": tags["easy"], "minutes": (time.time() - t0) / 60}
        hist.append(row)
        json.dump(hist, open(run / "history.json", "w"), indent=1)
        say(f"== ep {ep} · val J&F {res['jf']:.4f} (J {res['j']:.4f} · F {res['f']:.4f}) · "
            f"어려운 {tags['hard']['n']}장 {tags['hard']['jf']:.4f} · 아닌 {tags['easy']['n']}장 {tags['easy']['jf']:.4f} · "
            f"{row['minutes']:.0f}분")
        torch.save(model.state_dict(), run / "last.pt")
        if res["jf"] > best:
            best = res["jf"]
            torch.save(model.state_dict(), run / "best.pt")
    say(f"[{a.name}] 끝 · best val J&F {best:.4f} · {(time.time() - t0) / 60:.0f}분")


if __name__ == "__main__":
    main()
