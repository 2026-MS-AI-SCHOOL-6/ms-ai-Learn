"""저장된 예측 마스크를 사진 위에 겹쳐 보기.

  python vis.py <실행폴더> [--worst 6] [--median 3] [--best 3] [--ids id1,id2]

사진마다 3칸:  원본 | 정답 경계(초록)·예측 경계(빨강) | 오차 지도 (놓친 머리카락=파랑, 잘못 칠한 곳=빨강, 무시 영역=회색)
결과: <실행폴더>/vis/<id>.png 와 한눈에 보는 sheet.png
"""
import argparse
import csv
import os

import cv2
import numpy as np

from common import HAIR, IGNORE, ROOT, rows


def edge(m):
    m = m.astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0


def panel(img, gt, pred, title):
    ign = gt == IGNORE
    g = gt == HAIR
    a = img.copy()
    b = img.copy()
    b[edge(g)] = (0, 220, 0)
    b[edge(pred)] = (255, 40, 40)
    c = (img * 0.45).astype(np.uint8)
    c[g & pred & ~ign] = (200, 200, 200)
    c[g & ~pred & ~ign] = (40, 110, 255)
    c[~g & pred & ~ign] = (255, 50, 50)
    c[ign] = (90, 90, 90)
    row = np.concatenate([a, b, c], 1)
    bar = np.full((34, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
    return np.concatenate([bar, row], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--worst", type=int, default=6)
    ap.add_argument("--median", type=int, default=3)
    ap.add_argument("--best", type=int, default=3)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    per = sorted(csv.DictReader(open(f"{a.run_dir}/per_image.csv", encoding="utf-8")), key=lambda r: float(r["jf"]))
    ds = per[0]["dataset"]
    split = ds.split("-")[-1]
    info = {r["id"]: r for r in rows(split)}
    if a.ids:
        pick = [(r, "지정") for r in per if r["id"] in a.ids.split(",")]
    else:
        m = len(per) // 2
        pick = [(r, "worst") for r in per[:a.worst]] + [(r, "median") for r in per[m - a.median // 2: m - a.median // 2 + a.median]] \
            + [(r, "best") for r in per[len(per) - a.best:]]
    out = f"{a.run_dir}/vis"
    os.makedirs(out, exist_ok=True)
    sheet = []
    for r, kind in pick:
        meta = info[r["id"]]
        img = cv2.cvtColor(cv2.imread(f"{ROOT}/{meta['image']}"), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(f"{ROOT}/{meta['mask']}", cv2.IMREAD_UNCHANGED)
        pred = cv2.imread(f"{a.run_dir}/masks/{ds}/{r['id']}.png", cv2.IMREAD_UNCHANGED) > 127
        tags = meta.get("tags", "") or "-"
        t = f"[{kind}] {r['id']}  J&F {float(r['jf']):.3f}  J {float(r['j']):.3f}  F {float(r['f']):.3f}  tags:{tags}"
        p = panel(img, gt, pred, t)
        cv2.imwrite(f"{out}/{kind}_{r['id']}.png", cv2.cvtColor(p, cv2.COLOR_RGB2BGR))
        sheet.append(cv2.resize(p, (p.shape[1] // 2, p.shape[0] // 2), interpolation=cv2.INTER_AREA))
        print(t)
    cv2.imwrite(f"{out}/sheet.png", cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR))
    print("저장:", out)


if __name__ == "__main__":
    main()
