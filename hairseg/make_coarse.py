#!/usr/bin/env python
"""SegFormer-B5(best.pt) + 좌우 뒤집기 TTA로 '거친 마스크'를 만들어 저장한다 (리파이너의 입력).

  coarse/<split>/prob/<id>.png   머리카락 확률 p(hair) × 255 (uint8, 리파이너 입력 채널)
  coarse/<split>/hard/<id>.png   3클래스 argmax == 머리카락 (0/255) = SegFormer+TTA의 최종 예측
  coarse/<split>/score.json      hard를 em.jf_score로 채점한 평균 (train은 'SegFormer가 train을 얼마나 외웠나')

  python make_coarse.py --split val
  python make_coarse.py --split train
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_segformer as T
import eval_methods as em

HERE = Path(__file__).resolve().parent
CKPT = HERE / "runs/main-a-20ep/best.pt"


def load_segformer(ckpt=CKPT):
    m = SegformerForSemanticSegmentation.from_pretrained(T.INITS["a"], num_labels=3, ignore_mismatched_sizes=True)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.cuda().eval()


@torch.no_grad()
def segformer_tta(model, imgs):
    """사진 리스트 → (B, 3, H, W) 클래스 확률, 원본과 좌우 뒤집기의 평균 (diagnose_val.py의 '뒤집기 TTA'와 같음)"""
    x = torch.stack([T.to_tensor(im) for im in imgs]).cuda()
    acc = 0
    for fl in (False, True):
        xi = x.flip(-1) if fl else x
        with torch.autocast("cuda", dtype=torch.float16):
            lo = model(pixel_values=xi).logits
        p = F.interpolate(lo.float(), size=x.shape[-2:], mode="bilinear", align_corners=False).softmax(1)
        acc = acc + (p.flip(-1) if fl else p)
    return acc / 2


def coarse_from_probs(p):
    """클래스 확률 → (머리카락 확률 uint8, hard bool)

    확률 = p(머리카락) / (p(머리카락) + 나머지 두 클래스 중 큰 쪽). 이 값이 0.5를 넘는 것 ⇔ argmax == 머리카락 이라서
    리파이너의 '거친 로짓 > 0'이 SegFormer+TTA의 최종 예측(hard)과 정확히 같아진다.
    """
    other = torch.maximum(p[:, 0], p[:, 1])
    q = p[:, T.HAIR] / (p[:, T.HAIR] + other).clamp(min=1e-6)
    prob = (q * 255).round().clamp(0, 255).byte().cpu().numpy()
    hard = (p.argmax(1) == T.HAIR).cpu().numpy()
    return prob, hard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)      # test는 만들지 않음 (최종 채점은 전체 파이프라인으로)
    ap.add_argument("--out", default=str(HERE / "coarse"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ckpt", default=str(CKPT), help="SegFormer 가중치 (기본: 본 학습 best.pt)")
    a = ap.parse_args()
    out = Path(a.out) / a.split
    (out / "prob").mkdir(parents=True, exist_ok=True)
    (out / "hard").mkdir(parents=True, exist_ok=True)
    model = load_segformer(a.ckpt)
    import diagnose_val as DV
    dists = []
    items = em.hairseg(a.split)["items"][:a.limit]
    scores, t0 = [], time.time()
    for b in range(0, len(items), 8):
        batch = items[b:b + 8]
        imgs = [np.asarray(Image.open(it["image"]).convert("RGB")) for it in batch]
        prob, hard = coarse_from_probs(segformer_tta(model, imgs))
        for it, pr, hd in zip(batch, prob, hard):
            Image.fromarray(pr).save(out / "prob" / f"{it['id']}.png")
            Image.fromarray(np.where(hd, 255, 0).astype(np.uint8)).save(out / "hard" / f"{it['id']}.png")
            g = np.asarray(Image.open(it["gt"]))
            scores.append(em.jf_score(g, hd, return_parts=True))
            dists.append(DV.boundary_dists(g, hd)[0])
        if (b // 8) % 100 == 0:
            print(f"  {a.split} {len(scores)}/{len(items)} · {time.time() - t0:.0f}초", flush=True)
    s = np.array(scores).mean(0)
    d = np.concatenate(dists)
    bins = {"<=3": float((d <= 3).mean()), "3-6": float(((d > 3) & (d <= 6)).mean()), "6-15": float(((d > 6) & (d <= 15)).mean()),
            ">15": float((d > 15).mean())}
    res = {"split": a.split, "ckpt": a.ckpt, "boundary_dist": bins, "n": len(scores), "jf": float(s[0]), "j": float(s[1]), "f": float(s[2]), "seconds": time.time() - t0}
    json.dump(res, open(out / "score.json", "w"), indent=1)
    print(f"[{a.split}] SegFormer+TTA J&F {s[0]:.4f} (J {s[1]:.4f} · F {s[2]:.4f}) · {len(scores)}장 · {res['seconds']:.0f}초 · "
          f"경계 오차 ≤3 {bins['<=3']:.1%} · 3~6 {bins['3-6']:.1%} · 6~15 {bins['6-15']:.1%} · >15 {bins['>15']:.1%}")


if __name__ == "__main__":
    main()
