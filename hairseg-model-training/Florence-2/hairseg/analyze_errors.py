"""오류 분석: 저장된 예측 마스크(0/255 PNG)에서 경계 F를 깎는 픽셀이 어디서 나는지 분류한다.

채점과 같은 정의를 쓰려고 eval_methods 내부 함수(_inner_boundary, _dist_to)와 같은 '무시·사진 테두리 제외' 규칙을 쓴다.
  놓친 윤곽 (재현율 손실): 정답 윤곽 픽셀 중 예측 윤곽이 3px 안에 없는 것
  틀린 윤곽 (정밀도 손실): 예측 윤곽 픽셀 중 정답 윤곽이 3px 안에 없는 것
분류
  경계 종류: 정답 윤곽 픽셀 주변(3px)에 정답 얼굴이 있으면 '얼굴쪽(이마선 등)', 아니면 '배경쪽'
             틀린 윤곽은 그 위치 주변(3px)의 정답 클래스로 같은 방식
  거리: 상대 윤곽까지 3~6 / 6~10 / 10~20 / 20px 초과 (ViTMatte 띠 폭 5·10·20과 비교용)
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "/home/azureuser/workspace")
import eval_methods as em  # noqa: E402

from common import HAIR, IGNORE, contour_preview, items, read_image, read_mask  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pred", default="/home/azureuser/workspace/runs/ft_a_best/masks")
ap.add_argument("--out", default="/home/azureuser/workspace/runs/analysis_ft_a")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
TOL = em.TOL
BINS = [(3, 6), (6, 10), (10, 20), (20, 1e9)]
K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOL + 1, 2 * TOL + 1))


def keep_mask(valid):
    h, w = valid.shape
    yy, xx = np.ogrid[:h, :w]
    d = np.minimum(np.minimum(yy + 1, h - yy), np.minimum(xx + 1, w - xx)).astype(np.float32)
    if not valid.all():
        d = np.minimum(d, cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE))
    return d > TOL + 1


tot = collections.Counter()
per = []
for it in items("val"):
    gt = read_mask(it["mask"])
    pr = np.asarray(Image.open(Path(a.pred) / f"{it['id']}.png")) >= 128
    valid = gt != IGNORE
    G, P = (gt == HAIR) & valid, pr & valid
    keep = keep_mask(valid)
    gb, pb = em._inner_boundary(G) & keep, em._inner_boundary(P) & keep
    dg, dp = em._dist_to(gb), em._dist_to(pb)
    near_face = cv2.dilate((gt == 1).astype(np.uint8), K).astype(bool)
    miss = gb & (dp > TOL)          # 놓친 정답 윤곽
    false = pb & (dg > TOL)         # 틀린 예측 윤곽
    r = {"id": it["id"], "source": it["row"]["source"], "tags": it["row"]["tags"],
         "gb": int(gb.sum()), "pb": int(pb.sum()), "gb_face": int((gb & near_face).sum())}
    for name, sel, dist in (("miss", miss, dp), ("false", false, dg)):
        for side, s in (("face", near_face), ("bg", ~near_face)):
            for lo, hi in BINS:
                n = int((sel & s & (dist > lo) & (dist <= hi)).sum())
                r[f"{name}_{side}_{lo}"] = n
                tot[f"{name}_{side}_{lo}"] += n
    f, bp, br = em.f_score(gt, pr, labels="hairseg", return_parts=True)
    r.update({"f": f, "bp": bp, "br": br, "j": em.j_score(gt, pr, labels="hairseg")})
    tot["gb"] += r["gb"]
    tot["pb"] += r["pb"]
    tot["gb_face"] += r["gb_face"]
    per.append(r)

# 요약
S = {"n": len(per), "정답 윤곽 픽셀": tot["gb"], "그중 얼굴쪽 비율": tot["gb_face"] / tot["gb"], "예측 윤곽 픽셀": tot["pb"]}
for name, base in (("miss", "gb"), ("false", "pb")):
    for side in ("face", "bg"):
        for lo, hi in BINS:
            S[f"{name}_{side}_{lo}-{int(min(hi, 999))}px (전체 {base} 대비)"] = tot[f"{name}_{side}_{lo}"] / tot[base]
S["재현율(픽셀 합산)"] = 1 - sum(tot[k] for k in tot if k.startswith("miss_")) / tot["gb"]
S["정밀도(픽셀 합산)"] = 1 - sum(tot[k] for k in tot if k.startswith("false_")) / tot["pb"]
S["사진 평균 Pb(정밀도)"] = float(np.mean([r["bp"] for r in per]))
S["사진 평균 Rb(재현율)"] = float(np.mean([r["br"] for r in per]))

groups = {"전체": lambda r: True, "LaPa": lambda r: r["source"] == "lapa", "CelebA 쉬움": lambda r: r["source"] != "lapa" and not r["tags"]}
for t in ("side_face", "receding_bald", "eyeglasses", "bangs", "beard"):
    groups[f"CelebA {t}"] = (lambda t: lambda r: t in r["tags"].split(";"))(t)
G_ = {}
for g, sel in groups.items():
    v = [r for r in per if sel(r)]
    G_[g] = {"n": len(v), "J": float(np.mean([r["j"] for r in v])), "F": float(np.mean([r["f"] for r in v])),
             "Pb": float(np.mean([r["bp"] for r in v])), "Rb": float(np.mean([r["br"] for r in v]))}
S["묶음별"] = G_
worst = sorted(per, key=lambda r: r["f"])[:8]
S["F 최저 8장"] = [(r["id"], round(r["f"], 3), round(r["j"], 3), r["tags"]) for r in worst]
(out / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
(out / "per_image.json").write_text(json.dumps(per))

tiles = []
for r in worst:
    it = next(x for x in items("val") if x["id"] == r["id"])
    img, gt = read_image(it["image"]), read_mask(it["mask"])
    pr = np.asarray(Image.open(Path(a.pred) / f"{r['id']}.png")) >= 128
    v = gt != IGNORE
    t = cv2.resize(contour_preview(img, (gt == HAIR) & v, pr & v), (256, 256), interpolation=cv2.INTER_AREA)
    cv2.putText(t, f"{r['id'][:22]} F{r['f']:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    tiles.append(t)
grid = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, 8, 4)], 0)
Image.fromarray(grid).save(out / "worst8.png")
print(json.dumps(S, ensure_ascii=False, indent=1))
