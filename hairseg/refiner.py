#!/usr/bin/env python
"""B · 경계 리파이너: SegFormer+TTA의 거친 마스크를 원본 해상도(512)에서 다시 그린다.

설계 (사용자 확정 2026-11-12)
  ① 구조   U-Net + ResNet-34 인코더(ImageNet, timm). 입력 4채널 = RGB + 거친 머리카락 확률
           출력 = 거친 로짓 + 수정량(마지막 층 0으로 시작 → 학습 전에는 거친 마스크와 똑같음)
  ② 입출력 학습은 거친 경계 중심 160×160 조각, 추론은 사진 전체.
           거친 경계에서 BAND(15)px 안만 리파이너 결과, 밖은 SegFormer+TTA 결과 그대로
  ③ 흠집   한 장마다 50%: 정답에 흠집 / 50%: SegFormer+TTA의 train 출력(+ 50% 확률로 ≤3px 가벼운 비틀기)
           정답 흠집 = 부호 거리 + 공간에 따라 변하는 부드러운 이동량(진단: 3~6px 위주) + 작은 덩어리 빼기·더하기 + 흐리기
  ④ 손실   이진 CE (머리카락 vs 아님), 무시(255)와 띠 밖 픽셀은 제외

  python refiner.py --epochs 20 --name refiner-v1
  --smoke : 30스텝 + val 16장
"""
import argparse, json, random, sys, time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_segformer as T
import eval_methods as em

HERE = Path(__file__).resolve().parent
BAND = 15
CROP = 160
EPS = 1e-3


# ================================================================ 모델

def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.conv = nn.Sequential(cbr(i + skip, o), cbr(o, o))

    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, s], 1))


class Refiner(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.enc = timm.create_model("resnet34", features_only=True, pretrained=pretrained, in_chans=4)
        c = self.enc.feature_info.channels()                 # [64(/2), 64(/4), 128(/8), 256(/16), 512(/32)]
        self.stem = nn.Sequential(cbr(4, 16), cbr(16, 16))    # 원본 해상도 줄기 (가는 경계용)
        self.u4 = Up(c[4], c[3], 256)
        self.u3 = Up(256, c[2], 128)
        self.u2 = Up(128, c[1], 64)
        self.u1 = Up(64, c[0], 32)
        self.u0 = Up(32, 16, 16)
        self.head = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)   # 수정량 0에서 시작

    def forward(self, rgb, prob):
        """rgb: ImageNet 정규화 (B,3,H,W) · prob: 거친 머리카락 확률 0~1 (B,1,H,W) → 머리카락 로짓 (B,1,H,W)"""
        x = torch.cat([rgb, (prob - 0.5) / 0.5], 1)
        f = self.enc(x)
        y = self.u4(f[4], f[3]); y = self.u3(y, f[2]); y = self.u2(y, f[1]); y = self.u1(y, f[0]); y = self.u0(y, self.stem(x))
        p = prob.float().clamp(EPS, 1 - EPS)
        return torch.log(p / (1 - p)) + self.head(y).float()


# ================================================================ 경계·띠

def inner_boundary(m):
    return em._inner_boundary(m)


def band_of(hard):
    """거친 hard 마스크의 경계에서 BAND px 안 (bool)"""
    b = inner_boundary(hard) | inner_boundary(~hard)
    if not b.any():
        return np.zeros_like(hard)
    return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= BAND


def compose(refined_logit, hard, band):
    """띠 안은 리파이너, 밖은 SegFormer+TTA 그대로"""
    return np.where(band, refined_logit > 0, hard)


# ================================================================ 흠집

def smooth_field(h, w, amp, grid=None, rng=random):
    g = grid or rng.choice([4, 6, 8, 12])
    f = np.array([[rng.uniform(-1, 1) for _ in range(g)] for _ in range(g)], np.float32)
    return cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC) * amp


def sdf(m):
    """부호 거리: 안쪽 +, 바깥 − (px)"""
    m8 = m.astype(np.uint8)
    return (cv2.distanceTransform(m8, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m8, cv2.DIST_L2, 5)).astype(np.float32)


def corrupt_gt(hair, rng=random):
    """정답 머리카락 bool → (흠집 낸 확률 0~1 float32, hard bool)"""
    h, w = hair.shape
    r = rng.choices([rng.uniform(1, 3), rng.uniform(3, 6), rng.uniform(6, 12)], weights=[0.3, 0.45, 0.25])[0]
    d = sdf(hair) + smooth_field(h, w, r, rng=rng) + rng.uniform(-0.3, 0.3) * r       # 곳곳에서 다른 만큼 부풀리기·깎기
    if rng.random() < 0.3:                                                             # 작은 덩어리 빼기·더하기 (경계 근처)
        ys, xs = np.nonzero(inner_boundary(hair))
        for _ in range(rng.randint(1, 3)):
            if len(ys):
                k = rng.randrange(len(ys))
                blob = np.zeros((h, w), np.uint8)
                cv2.ellipse(blob, (int(xs[k]), int(ys[k])), (rng.randint(5, 30), rng.randint(5, 30)), rng.uniform(0, 180), 0, 360, 1, -1)
                d = np.where(blob > 0, -d if rng.random() < 0.5 else np.abs(d) + 1, d)
    tau = rng.uniform(0.7, 3.0)                                                         # 흐리기: 0/1 → 확률처럼
    prob = 1 / (1 + np.exp(-d / tau))
    return prob.astype(np.float32), d > 0


def warp_light(prob, hard, rng=random):
    """SegFormer 출력에 ≤3px 가벼운 국소 비틀기"""
    h, w = prob.shape
    amp = rng.uniform(0.5, 3.0)
    dx, dy = smooth_field(h, w, amp, rng=rng), smooth_field(h, w, amp, rng=rng)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = xx + dx, yy + dy
    p2 = cv2.remap(prob, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return p2, p2 > 0.5                                   # hard = 확률 > 0.5 (거친 로짓 > 0과 일치)


# ================================================================ 데이터

def read_rgb(p):
    return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def read_gray(p):
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)


class RefineTrain(Dataset):
    """train 한 장 → 거친 경계 중심 CROP×CROP 조각 (rgb, prob, target, lossmask)"""
    def __init__(self, rows, coarse_dir, p_gt=0.5, crop=CROP, flip=True):
        self.rows, self.cd, self.p_gt, self.crop, self.flip = rows, Path(coarse_dir), p_gt, crop, flip

    def __len__(self):
        return len(self.rows)

    def sample(self, i, rng=random):
        r = self.rows[i]
        img = read_rgb(T.ROOT / r["image"])
        gt = read_gray(T.ROOT / r["mask"])
        hair, valid = gt == T.HAIR, gt != 255
        src = "gt" if rng.random() < self.p_gt else "segformer"
        if src == "gt":
            prob, hard = corrupt_gt(hair, rng)
        else:
            prob = read_gray(self.cd / "prob" / f"{r['id']}.png").astype(np.float32) / 255
            hard = read_gray(self.cd / "hard" / f"{r['id']}.png") > 0
            if rng.random() < 0.5:
                prob, hard = warp_light(prob, hard, rng)
        band = band_of(hard)
        return img, gt, hair, valid, prob, hard, band, src

    def __getitem__(self, i):
        img, gt, hair, valid, prob, hard, band, _ = self.sample(i)
        h, w = hair.shape
        ys, xs = np.nonzero(inner_boundary(hard) | inner_boundary(~hard))
        if len(ys):
            k = random.randrange(len(ys)); cy, cx = ys[k], xs[k]
        else:
            cy, cx = h // 2, w // 2
        c = self.crop
        y0 = int(np.clip(cy - c // 2 + random.randint(-c // 4, c // 4), 0, h - c))
        x0 = int(np.clip(cx - c // 2 + random.randint(-c // 4, c // 4), 0, w - c))
        sl = (slice(y0, y0 + c), slice(x0, x0 + c))
        img, hair, valid, prob, band = img[sl], hair[sl], valid[sl], prob[sl], band[sl]
        if self.flip and random.random() < 0.5:
            img, hair, valid, prob, band = (a[:, ::-1] for a in (img, hair, valid, prob, band))
        return (T.to_tensor(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(prob))[None],
                torch.from_numpy(np.ascontiguousarray(hair)).float()[None], torch.from_numpy(np.ascontiguousarray(valid & band))[None])


def masked_bce(logit, target, mask):
    m = mask.float()
    l = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return (l * m).sum() / m.sum().clamp(min=1)


# ================================================================ 추론·채점

@torch.no_grad()
def refine_batch(ref, imgs, probs_u8, hards):
    """사진(uint8 RGB) · 거친 확률(uint8) · hard(bool) 리스트 → 최종 머리카락 bool 리스트"""
    x = torch.stack([T.to_tensor(im) for im in imgs]).cuda()
    p = torch.stack([torch.from_numpy(pr.astype(np.float32) / 255)[None] for pr in probs_u8]).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        lo = ref(x, p)
    lo = lo[:, 0].float().cpu().numpy()
    return [compose(l, h, band_of(h)) for l, h in zip(lo, hards)]


def validate(ref, coarse_val, limit=None):
    """캐시한 val 거친 마스크로 채점 (em.jf_score). 기준(SegFormer+TTA)과 리파이너를 같은 사진끼리"""
    ref.eval()
    items = em.hairseg("val")["items"][:limit]
    hard_tag = {r["id"]: bool(r["tags"]) for r in T.manifest("val")}
    per = []
    for b in range(0, len(items), 8):
        batch = items[b:b + 8]
        imgs = [read_rgb(it["image"]) for it in batch]
        probs = [read_gray(Path(coarse_val) / "prob" / f"{it['id']}.png") for it in batch]
        hards = [read_gray(Path(coarse_val) / "hard" / f"{it['id']}.png") > 0 for it in batch]
        outs = refine_batch(ref, imgs, probs, hards)
        for it, h, o in zip(batch, hards, outs):
            gt = read_gray(it["gt"])
            per.append({"id": it["id"], "base": em.jf_score(gt, h, return_parts=True), "ref": em.jf_score(gt, o, return_parts=True),
                        "hard": hard_tag[it["id"]]})
    ref.train()
    out = {}
    for k in ("base", "ref"):
        a = np.array([p[k] for p in per]).mean(0)
        out[k] = {"jf": float(a[0]), "j": float(a[1]), "f": float(a[2])}
        for tag, sel in (("hard", True), ("easy", False)):
            v = [p[k][0] for p in per if p["hard"] == sel]
            out[k][tag] = float(np.mean(v)) if v else float("nan")
    d = np.array([p["ref"][0] - p["base"][0] for p in per])
    idx = np.random.default_rng(0).integers(0, len(d), size=(2000, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    out["diff"], out["ci"], out["n"] = float(d.mean()), [float(lo), float(hi)], len(per)
    return out


def make_predict(segformer, ref):
    """em.evaluate용 전체 파이프라인: 사진 → SegFormer+TTA → 리파이너 → 띠 합성 (최종 test 채점에 사용)"""
    import make_coarse as MC

    def predict(imgs):
        prob, hard = MC.coarse_from_probs(MC.segformer_tta(segformer, imgs))
        ref.eval()
        return refine_batch(ref, imgs, list(prob), list(hard))
    return predict


# ================================================================ 학습

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--p-gt", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--coarse", default=str(HERE / "coarse"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=str(HERE / "runs"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    run = Path(a.out) / a.name
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "log.txt", "a", encoding="utf-8")
    say = lambda s: (print(s, flush=True), log.write(s + "\n"), log.flush())
    json.dump(vars(a) | {"band": BAND, "crop": CROP}, open(run / "config.json", "w"), indent=1)

    rows = T.manifest("train")
    if a.smoke:
        have = {p.stem for p in (Path(a.coarse) / "train" / "prob").glob("*.png")}
        rows = [r for r in rows if r["id"] in have]
    ref = Refiner().cuda().train()
    dl = DataLoader(RefineTrain(rows, Path(a.coarse) / "train", p_gt=a.p_gt), batch_size=a.bs, shuffle=True, drop_last=True,
                    num_workers=a.workers, pin_memory=True, persistent_workers=True,
                    worker_init_fn=lambda w: random.seed(a.seed * 100 + w + 1000 * torch.initial_seed() % 9973))
    steps_per_ep = 30 if a.smoke else len(dl)
    total = steps_per_ep * (1 if a.smoke else a.epochs)
    opt = torch.optim.AdamW(ref.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / a.warmup if s < a.warmup else max(0.0, 1 - (s - a.warmup) / max(1, total - a.warmup)))
    scaler = torch.amp.GradScaler()
    say(f"[{a.name}] 리파이너 U-Net+ResNet34 · {sum(p.numel() for p in ref.parameters()) / 1e6:.1f}M · train {len(rows)}장 · "
        f"{steps_per_ep}스텝/에폭 × {1 if a.smoke else a.epochs} · bs {a.bs} · 조각 {CROP} · 띠 {BAND}px · 정답흠집 {a.p_gt:.0%}")
    best, step, t0, hist = -1.0, 0, time.time(), []
    for ep in range(1, (1 if a.smoke else a.epochs) + 1):
        run_loss, n = 0.0, 0
        for i, (x, p, y, m) in enumerate(dl):
            if i >= steps_per_ep:
                break
            x, p, y, m = (t.cuda(non_blocking=True) for t in (x, p, y, m))
            with torch.autocast("cuda", dtype=torch.float16):
                lo = ref(x, p)
            loss = masked_bce(lo.float(), y, m)
            if not torch.isfinite(loss):
                raise RuntimeError(f"손실 {loss.item()} (스텝 {step})")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            step += 1; run_loss += loss.item(); n += 1
            if step % 50 == 0 or a.smoke and step % 10 == 0:
                el = time.time() - t0
                say(f"  ep {ep} step {step}/{total} · loss {run_loss / n:.4f} · lr {sched.get_last_lr()[0]:.2e} · {el / 60:.1f}분 · "
                    f"남은 학습 약 {el / step * (total - step) / 60:.0f}분")
        v = validate(ref, Path(a.coarse) / "val", limit=16 if a.smoke else None)
        row = {"epoch": ep, "train_loss": run_loss / max(n, 1), **v, "minutes": (time.time() - t0) / 60}
        hist.append(row)
        json.dump(hist, open(run / "history.json", "w"), indent=1)
        verdict = "우연 아님" if v["ci"][0] > 0 or v["ci"][1] < 0 else "같은 수준"
        say(f"== ep {ep} · val J&F 기준 {v['base']['jf']:.4f} → 리파이너 {v['ref']['jf']:.4f} ({v['diff']:+.4f}, {verdict}) · "
            f"J {v['ref']['j']:.4f} · F {v['base']['f']:.4f}→{v['ref']['f']:.4f} · 어려운 {v['ref']['hard']:.4f} · 아닌 {v['ref']['easy']:.4f} · "
            f"{row['minutes']:.0f}분")
        torch.save(ref.state_dict(), run / "last.pt")
        if v["ref"]["jf"] > best:
            best = v["ref"]["jf"]
            torch.save(ref.state_dict(), run / "best.pt")
    say(f"[{a.name}] 끝 · best val J&F {best:.4f} · {(time.time() - t0) / 60:.0f}분")


if __name__ == "__main__":
    main()
