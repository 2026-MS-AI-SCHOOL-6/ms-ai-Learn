"""Sapiens2-0.4B 몸 부위 분할 제로샷 → val 머리카락 확률 지도 캐시. 2026-11-12 사용자 지시 1단계.

모델: facebook/sapiens2-seg-0.4b (transformers 5.22.2의 Sapiens2ForSemanticSegmentation), 29클래스, Hair = 4
입력: 512 사진 → 768×768로 키움(bilinear) → ImageNet 평균·표준편차로 정규화 → 위아래 128px씩 0(=평균색)으로 채워 1024×768
출력: logit(1024×768)에서 여백을 잘라 768×768 → 512로 줄임(bilinear) → 29클래스 softmax → 4번 채널 = 머리카락 확률
TTA: 좌우 반전 사진도 추론해 다시 뒤집음 (머리카락은 좌우 구분 없는 클래스라 그대로 평균 가능)
저장: outputs/prob_cache/sapiens2/<id>.npz  (p, pf: uint8 0~255, SAM3 캐시와 같은 형식)

  python sapiens_infer.py [--limit N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

WS = Path("/home/azureuser/workspace")
DATA = Path("/mnt/hairseg-v1-10k")
OUT = WS / "outputs" / "prob_cache" / "sapiens2"
sys.path.insert(0, str(WS / "hairseg_tools"))
from eval_val import split_rows  # noqa: E402

MODEL_ID = "facebook/sapiens2-seg-0.4b"
HAIR = 4
SIDE, H, W = 768, 1024, 768
PAD = (H - SIDE) // 2
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_input(pil):
    x = torch.from_numpy(np.asarray(pil.resize((SIDE, SIDE), Image.BILINEAR), np.float32) / 255).permute(2, 0, 1)[None]
    x = (x - MEAN) / STD
    return F.pad(x, (0, 0, PAD, PAD), value=0.0)                 # (1,3,1024,768), 여백 = 정규화 후 0


@torch.inference_mode()
def hair_prob(model, pil, size):
    x = to_input(pil).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        lg = model(pixel_values=x).logits                       # (1,29,1024,768)
    lg = lg.float()[:, :, PAD:PAD + SIDE, :]
    lg = F.interpolate(lg, size=size, mode="bilinear", align_corners=False)
    return lg.softmax(1)[0, HAIR].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow_test", action="store_true", help="test는 최종 조합 확정 후 1회 채점(4단계)에서만")
    ap.add_argument("--name", default="sapiens2", help="prob_cache 아래 폴더 이름")
    a = ap.parse_args()
    from transformers import Sapiens2ForSemanticSegmentation
    model = Sapiens2ForSemanticSegmentation.from_pretrained(MODEL_ID).cuda().eval()
    assert model.config.num_labels == 29, model.config.num_labels
    print(f"모델 {MODEL_ID} · 파라미터 {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M", flush=True)
    global OUT
    OUT = OUT.parent / a.name
    rows = split_rows(a.split, allow_test=a.allow_test)
    rows = rows[: a.limit] if a.limit else rows
    if a.split == "test" and OUT.exists() and any(OUT.glob("*.npz")):
        raise SystemExit(f"{OUT}에 이미 test 확률 지도가 있음 — 덮어쓰지 않고 멈춤")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for i, r in enumerate(rows, 1):
        f = OUT / f"{r['id']}.npz"
        if f.exists():
            continue
        pil = Image.open(DATA / r["image"]).convert("RGB")
        size = (pil.height, pil.width)
        p = hair_prob(model, pil, size)
        pf = np.fliplr(hair_prob(model, ImageOps.mirror(pil), size))
        np.savez_compressed(f, p=(p * 255).round().astype(np.uint8), pf=(pf * 255).round().astype(np.uint8))
        if i % 50 == 0 or i == len(rows):
            el = time.perf_counter() - t0
            print(f"  {i}/{len(rows)} · {el / i:.2f}s/장 · 남은 {el / i * (len(rows) - i) / 60:.1f}분 · "
                  f"VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    (OUT / "meta.json").write_text(json.dumps({"model": MODEL_ID, "hair_class": HAIR, "input": "768 resize + pad to 1024x768",
                                               "n": len(rows), "flip": True,
                                               "sec_per_image": (time.perf_counter() - t0) / max(len(rows), 1)}, indent=1))
    print("저장:", OUT)


if __name__ == "__main__":
    main()
