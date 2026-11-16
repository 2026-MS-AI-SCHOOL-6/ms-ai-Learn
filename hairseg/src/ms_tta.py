"""멀티스케일 TTA: U-Net++(이진 / 3클래스)를 0.9·1.0·1.1배 + 좌우 반전으로 추론해 머리카락 확률 지도 캐시를 만든다.
2026-11-12 사용자 지시 마지막 실험 2단계 (4단계 test 1회 채점에서도 같은 함수를 씀).

배율 s마다: 512 사진을 round(512·s)로 bilinear 리사이즈 → 32의 배수가 되게 반사 패딩 → 추론(원본·반전)
           → 패딩 잘라냄 → 확률을 512로 bilinear 리사이즈
저장(prob_cache/<name>/<id>.npz, uint8): p = 배율별 원본 확률의 평균, pf = 배율별 반전 확률(되돌린 것)의 평균
  → 앙상블 코드의 "TTA 확률 = (p + pf) / 2"가 그대로 6개(3배율×원본·반전) 평균이 된다
이미 캐시가 있으면 덮어쓰지 않고 멈춘다. test는 --allow_test를 줄 때만.

  python ms_tta.py --model bin --ckpt ../outputs/unetpp/best.pt  --name unetpp_ms
  python ms_tta.py --model tri --ckpt ../outputs/unetpp3/best.pt --name unetpp3_ms
  (--scales 0.9 1.0 1.1 기본, --split val 기본)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

WS = Path("/home/azureuser/workspace")
DATA = Path("/mnt/hairseg-v1-10k")
CACHE = WS / "outputs" / "prob_cache"
sys.path.insert(0, str(WS / "hairseg_tools"))
from eval_val import split_rows  # noqa: E402
import unetpp_train as UB  # noqa: E402
import unetpp3_train as UT  # noqa: E402


def load(model, ckpt):
    net = (UB.build() if model == "bin" else UT.build()).cuda().eval()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)   # 직접 만든 저장본
    net.load_state_dict(ck["state"])
    return net, ck["step"]


@torch.inference_mode()
def hair(net, model, x):
    with torch.autocast("cuda", dtype=torch.float16):
        out = net(x).float()
    return torch.sigmoid(out[:, 0]) if model == "bin" else out.softmax(1)[:, UT.HAIR]


@torch.inference_mode()
def ms_prob(net, model, img, scales):
    """img: (H,W,3) uint8 → (p, pf) 각 (H,W) float, 배율 평균"""
    H, W = img.shape[:2]
    x0 = UB.norm(img)[None].cuda()
    ps, pfs = [], []
    for s in scales:
        h, w = round(H * s), round(W * s)
        x = x0 if (h, w) == (H, W) else F.interpolate(x0, size=(h, w), mode="bilinear", align_corners=False)
        ph, pw = (-h) % 32, (-w) % 32
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        for flip, acc in ((False, ps), (True, pfs)):
            p = hair(net, model, torch.flip(xp, [3])).flip(2) if flip else hair(net, model, xp)   # 반전 결과는 되돌려 패딩이 다시 오른쪽
            p = p[:, :h, :w]                                     # 패딩 잘라냄
            if (h, w) != (H, W):
                p = F.interpolate(p[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
            acc.append(p[0])
    return torch.stack(ps).mean(0).cpu().numpy(), torch.stack(pfs).mean(0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["bin", "tri"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.9, 1.0, 1.1])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow_test", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    rows = split_rows(a.split, allow_test=a.allow_test)
    rows = rows[: a.limit] if a.limit else rows
    out = CACHE / a.name
    if out.exists() and any(out.glob("*.npz")):
        raise SystemExit(f"{out}에 이미 확률 지도가 있음 — 덮어쓰지 않고 멈춤")
    out.mkdir(parents=True, exist_ok=True)
    net, step = load(a.model, a.ckpt)
    t0 = time.perf_counter()
    for i, r in enumerate(rows, 1):
        img = np.asarray(Image.open(DATA / r["image"]).convert("RGB"))
        p, pf = ms_prob(net, a.model, img, a.scales)
        np.savez_compressed(out / f"{r['id']}.npz", p=(p * 255).round().astype(np.uint8), pf=(pf * 255).round().astype(np.uint8))
        if i % 200 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)} · {(time.perf_counter() - t0) / i:.3f}s/장", flush=True)
    (out / "meta.json").write_text(json.dumps({"model": a.model, "ckpt": a.ckpt, "step": step, "scales": a.scales, "flip": True,
                                               "split": a.split, "n": len(rows)}, indent=1))
    print("저장:", out, "· step", step, "· 배율", a.scales)


if __name__ == "__main__":
    main()
