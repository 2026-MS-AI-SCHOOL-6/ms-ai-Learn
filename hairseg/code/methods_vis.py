"""val 사진에서 6개 방법의 예측 경계를 나란히 비교 (저장된 val 예측 마스크만 사용, test는 쓰지 않음).

  python methods_vis.py [--out ~/outputs/vis/methods]

사진 고르기 (val 1,000장)
  하위 6장: B2 단독 J&F가 가장 낮은 6장
  어려운 경우 6장: manifest tags가 있는 사진(300장) 중 하위 6장을 뺀 나머지에서
    - 태그 종류(bangs, side_face, receding_bald, beard, eyeglasses)마다 B2 단독 J&F가 가장 낮은 1장 (5장)
    - 방법 간 J&F 차이(최고 − 최저)가 가장 큰 1장
한 장 = [원본 | B2 | +TTA | +GF | +TTA+GF | +PSP fast | +PSP full], 정답 경계 초록 · 예측 경계 빨강
확대: B2 단독 경계 오차가 가장 몰린 곳 중심 160×160을 3배로 키워 같은 위치를 모든 방법에 적용
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

from common import HAIR, IGNORE, ROOT, rows

METHODS = [("b2", "B2"), ("b2_tta", "+TTA"), ("b2_gf", "+GF"), ("b2_tta_gf", "+TTA+GF"),
           ("b2_tta_psp_fast", "+PSP fast"), ("b2_tta_psp_full", "+PSP full")]
TAGS = ["bangs", "side_face", "receding_bald", "beard", "eyeglasses"]
GREEN, RED = (0, 210, 0), (255, 30, 30)
CROP, ZOOM = 160, 3


def edge(m, k=3):
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((k, k), np.uint8)) > 0


def draw(img, gt_hair, pred):
    a = img.copy()
    a[edge(gt_hair)] = GREEN
    a[edge(pred)] = RED          # 겹치면 빨강이 위
    return a


def header(w, text, h=30, size=0.55):
    bar = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(bar, text, (6, h - 10), cv2.FONT_HERSHEY_SIMPLEX, size, (20, 20, 20), 1, cv2.LINE_AA)
    return bar


def crop_center(gt, pred):
    """정답·B2 예측이 다른 픽셀(무시 영역 제외)이 CROP 창 안에 가장 많이 모인 곳"""
    err = ((gt == HAIR) != pred) & (gt != IGNORE)
    if not err.any():
        err = edge(gt == HAIR)
    dens = cv2.boxFilter(err.astype(np.float32), -1, (CROP, CROP), normalize=False)
    h, w = gt.shape
    half = CROP // 2
    dens[:half], dens[h - half:], dens[:, :half], dens[:, w - half:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(dens), dens.shape)
    return y - half, x - half


def zoom(x, y0, x0, nearest):
    c = x[y0:y0 + CROP, x0:x0 + CROP]
    return cv2.resize(c.astype(np.uint8), (CROP * ZOOM, CROP * ZOOM),
                      interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/outputs/vis/methods"))
    a = ap.parse_args()
    dec = json.load(open(os.path.expanduser("~/outputs/eval/decisions.json"), encoding="utf-8"))
    runs = {m: dec["val"][m]["run_dir"] for m, _ in METHODS}
    for m, d in runs.items():
        assert "/eval/val/" in d and os.path.basename(d).startswith("val_"), d      # val만
    score = {m: {r["id"]: r for r in csv.DictReader(open(f"{d}/per_image.csv", encoding="utf-8"))} for m, d in runs.items()}
    info = {r["id"]: r for r in rows("val")}
    assert set(score["b2"]) == set(info)

    b2 = sorted(info, key=lambda i: float(score["b2"][i]["jf"]))
    pick = [(i, "worst") for i in b2[:6]]
    used = {i for i, _ in pick}
    hard = [i for i in b2 if info[i]["tags"] and i not in used]
    for t in TAGS:
        i = next(i for i in hard if t in info[i]["tags"].split(";") and i not in used)
        pick.append((i, f"hard-{t}"))
        used.add(i)
    spread = lambda i: max(float(score[m][i]["jf"]) for m, _ in METHODS) - min(float(score[m][i]["jf"]) for m, _ in METHODS)
    i = max((i for i in hard if i not in used), key=spread)
    pick.append((i, "hard-spread"))

    for sub in ("full", "zoom"):
        os.makedirs(f"{a.out}/{sub}", exist_ok=True)
    index, sheets = [], {"full": [], "zoom": []}
    for n, (i, kind) in enumerate(pick, 1):
        meta = info[i]
        img = cv2.cvtColor(cv2.imread(f"{ROOT}/{meta['image']}"), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(f"{ROOT}/{meta['mask']}", cv2.IMREAD_UNCHANGED)
        g = gt == HAIR
        preds = {m: cv2.imread(f"{runs[m]}/masks/hairseg-val/{i}.png", cv2.IMREAD_UNCHANGED) > 127 for m, _ in METHODS}
        y0, x0 = crop_center(gt, preds["b2"])
        title = f"{n:02d} [{kind}] {i}  tags:{meta['tags'] or '-'}"

        full_cols = [np.concatenate([header(img.shape[1], "Original"), img], 0)]
        zimg = zoom(img, y0, x0, False)
        zg = zoom(g, y0, x0, True) > 0
        box = img.copy()
        cv2.rectangle(box, (x0, y0), (x0 + CROP, y0 + CROP), (255, 220, 0), 3)
        full_cols[0] = np.concatenate([header(img.shape[1], "Original (yellow = zoom)"), box], 0)
        zoom_cols = [np.concatenate([header(zimg.shape[1], "Original"), zimg], 0)]
        rec = {"no": n, "kind": kind, "id": i, "tags": meta["tags"], "zoom_y0x0": [int(y0), int(x0)]}
        for m, lab in METHODS:
            jf = float(score[m][i]["jf"])
            rec[m] = round(jf, 4)
            t = f"{lab}  J&F {jf:.3f}"
            full_cols.append(np.concatenate([header(img.shape[1], t), draw(img, g, preds[m])], 0))
            zp = zoom(preds[m], y0, x0, True) > 0
            zoom_cols.append(np.concatenate([header(zimg.shape[1], t), draw(zimg, zg, zp)], 0))
        for sub, cols in (("full", full_cols), ("zoom", zoom_cols)):
            sep = np.full((cols[0].shape[0], 6, 3), 255, np.uint8)
            row = cols[0]
            for c in cols[1:]:
                row = np.concatenate([row, sep, c], 1)
            row = np.concatenate([header(row.shape[1], title, 36, 0.7), row], 0)
            cv2.imwrite(f"{a.out}/{sub}/{n:02d}_{kind}_{i}.png", cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
            sheets[sub].append(row)
        index.append(rec)
        print(title, {lab: rec[m] for m, lab in METHODS})
    with open(f"{a.out}/index.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    for sub, rs in sheets.items():           # 6장씩 모아 보기 (하위 / 어려운 경우)
        for k, part in (("worst", rs[:6]), ("hard", rs[6:])):
            s = np.concatenate(part, 0)
            s = cv2.resize(s, (s.shape[1] // 2, s.shape[0] // 2), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{a.out}/sheet_{sub}_{k}.png", cv2.cvtColor(s, cv2.COLOR_RGB2BGR))
    print("저장:", a.out)


if __name__ == "__main__":
    main()
