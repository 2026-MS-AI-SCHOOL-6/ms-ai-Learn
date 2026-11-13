"""val 오류 분석 (B2 단독, 저장된 val 예측 마스크 + B2 인코더 특징). test는 쓰지 않는다.

  python analysis.py [--k 6 7 8] [--out ~/outputs/analysis]

1) 오류 종류: 틀린 픽셀을 정답 경계에서 3px 안(경계 오차)과 밖(덩어리 오차)으로 나누고,
   밖은 다시 놓침(정답 머리카락인데 예측 아님)·잘못 잡음(예측 머리카락인데 정답 아님)으로 나눈다.
2) 군집: B2 인코더 S4 특징(16×16×512)을 사진마다 평균 → 512차원 → 표준화 → PCA 50 → k-means.
   k는 후보 중 silhouette가 가장 높은 값. 군집별 J&F·J·F·출처·태그·오류 종류 표 + 대표 사진 8장.
3) 하위 20장: 예측 경계(빨강)·정답 경계(초록) + 오류 지도.
"""
import argparse
import collections
import csv
import json
import os

import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from common import HAIR, IGNORE, ROOT, load_model, rows, to_tensor

B2_CKPT = os.path.expanduser("~/outputs/b2/best.pt")
TAGS = ["bangs", "side_face", "receding_bald", "beard", "eyeglasses"]
GREEN, RED, BLUE, GRAY = (0, 210, 0), (255, 30, 30), (40, 90, 255), (150, 150, 150)
TOL = 3


def edge(m, k=3):
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((k, k), np.uint8)) > 0


def error_parts(gt, pred):
    """픽셀 수: 경계 오차(정답 경계 ±3px 안), 덩어리 놓침, 덩어리 잘못 잡음 (무시 영역 제외)"""
    valid = gt != IGNORE
    g = gt == HAIR
    err = (g != pred) & valid
    dist = cv2.distanceTransform((~edge(g)).astype(np.uint8), cv2.DIST_L2, 3)
    near = dist <= TOL
    return {"err_px": int(err.sum()), "edge_err": int((err & near).sum()),
            "miss_blob": int((err & ~near & g).sum()), "false_blob": int((err & ~near & ~g).sum()),
            "hair_px": int(g.sum())}


def overlay(img, gt, pred):
    g = gt == HAIR
    a = img.copy()
    a[edge(g)] = GREEN
    a[edge(pred)] = RED
    e = (img * 0.35 + 165).astype(np.uint8)
    e[(g & ~pred) & (gt != IGNORE)] = BLUE
    e[(~g & pred) & (gt != IGNORE)] = RED
    e[gt == IGNORE] = GRAY
    return np.concatenate([a, np.full((a.shape[0], 4, 3), 255, np.uint8), e], 1)


def label(img, text, h=26):
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (5, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], 0)


def grid(tiles, cols):
    h, w = tiles[0].shape[:2]
    blank = np.full_like(tiles[0], 255)
    tiles = tiles + [blank] * (-len(tiles) % cols)
    return np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0)


@torch.no_grad()
def s4_features(model, info):
    feats = []
    for r in info:
        img = cv2.cvtColor(cv2.imread(f"{ROOT}/{r['image']}"), cv2.COLOR_BGR2RGB)
        with torch.autocast("cuda", dtype=torch.float16):
            hs = model.segformer(to_tensor(img)[None].cuda(), output_hidden_states=True).hidden_states
        feats.append(hs[-1].float().mean((2, 3))[0].cpu().numpy())
    return np.stack(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[6, 7, 8])
    ap.add_argument("--out", default=os.path.expanduser("~/outputs/analysis"))
    a = ap.parse_args()
    os.makedirs(f"{a.out}/clusters", exist_ok=True)
    dec = json.load(open(os.path.expanduser("~/outputs/eval/decisions.json"), encoding="utf-8"))
    run = dec["val"]["b2"]["run_dir"]
    assert "/eval/val/" in run, run                                              # val만
    score = {r["id"]: r for r in csv.DictReader(open(f"{run}/per_image.csv", encoding="utf-8"))}
    info = rows("val")
    assert len(info) == 1000 and set(score) == {r["id"] for r in info}

    # 1) 사진별 기록 + 오류 종류
    rec, imgs = [], {}
    for r in info:
        gt = cv2.imread(f"{ROOT}/{r['mask']}", cv2.IMREAD_UNCHANGED)
        pred = cv2.imread(f"{run}/masks/hairseg-val/{r['id']}.png", cv2.IMREAD_UNCHANGED) > 127
        s = score[r["id"]]
        rec.append({"id": r["id"], "source": r["source"], "tags": r["tags"], "male": r["male"],
                    "jf": float(s["jf"]), "j": float(s["j"]), "f": float(s["f"]), **error_parts(gt, pred)})
    tot = {k: sum(x[k] for x in rec) for k in ("err_px", "edge_err", "miss_blob", "false_blob")}
    worst100 = sorted(rec, key=lambda x: x["jf"])[:100]
    tot100 = {k: sum(x[k] for x in worst100) for k in tot}

    # 2) 군집
    model = load_model(B2_CKPT)
    X = PCA(50, random_state=42).fit_transform(StandardScaler().fit_transform(s4_features(model, info)))
    sil = {}
    labs = {}
    for k in a.k:
        km = KMeans(k, n_init=10, random_state=42).fit(X)
        labs[k], sil[k] = km, float(silhouette_score(X, km.labels_))
    k = max(sil, key=sil.get)
    km = labs[k]
    for x, c in zip(rec, km.labels_):
        x["cluster"] = int(c)
    dist = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)

    table = []
    for c in range(k):
        mem = [x for x in rec if x["cluster"] == c]
        tg = collections.Counter(t for x in mem for t in x["tags"].split(";") if t)
        e = {kk: sum(x[kk] for x in mem) for kk in tot}
        table.append({"cluster": c, "n": len(mem), "jf": np.mean([x["jf"] for x in mem]),
                      "j": np.mean([x["j"] for x in mem]), "f": np.mean([x["f"] for x in mem]),
                      "celeba": np.mean([x["source"] == "celebamask-hq" for x in mem]),
                      "male": np.mean([x["male"] == "1" for x in mem]),
                      "hard": np.mean([bool(x["tags"]) for x in mem]),
                      "tags": ", ".join(f"{t} {n}" for t, n in tg.most_common(3)),
                      "edge_share": e["edge_err"] / max(1, e["err_px"]),
                      "miss_share": e["miss_blob"] / max(1, e["err_px"]),
                      "false_share": e["false_blob"] / max(1, e["err_px"]),
                      # 이 군집을 전부 전체 중앙값까지 올리면 전체 평균이 얼마나 오르나
                      "gain_if_median": sum(max(0, np.median([y["jf"] for y in rec]) - x["jf"]) for x in mem) / len(rec)})
        idx = [i for i, x in enumerate(rec) if x["cluster"] == c]
        near = sorted(idx, key=lambda i: dist[i])[:8]                           # 중심에 가까운 대표 8장
        tiles = []
        for i in near:
            r = info[i]
            img = cv2.cvtColor(cv2.imread(f"{ROOT}/{r['image']}"), cv2.COLOR_BGR2RGB)
            tiles.append(label(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA), f"{rec[i]['jf']:.3f}"))
        sh = grid(tiles, 8)
        sh = np.concatenate([label(np.full((0, sh.shape[1], 3), 255, np.uint8),
                                   f"cluster {c}  n={len(mem)}  J&F {table[-1]['jf']:.3f}  F {table[-1]['f']:.3f}", 32), sh], 0)
        cv2.imwrite(f"{a.out}/clusters/cluster_{c}.png", cv2.cvtColor(sh, cv2.COLOR_RGB2BGR))
    table.sort(key=lambda t: t["jf"])

    # 3) 하위 20장
    tiles = []
    for n, x in enumerate(sorted(rec, key=lambda x: x["jf"])[:20], 1):
        r = next(r for r in info if r["id"] == x["id"])
        img = cv2.cvtColor(cv2.imread(f"{ROOT}/{r['image']}"), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(f"{ROOT}/{r['mask']}", cv2.IMREAD_UNCHANGED)
        pred = cv2.imread(f"{run}/masks/hairseg-val/{x['id']}.png", cv2.IMREAD_UNCHANGED) > 127
        o = cv2.resize(overlay(img, gt, pred), (516, 256), interpolation=cv2.INTER_AREA)
        tiles.append(label(o, f"{n:02d} {x['id']} J&F {x['jf']:.3f} c{x['cluster']} {x['tags'] or '-'}"))
    cv2.imwrite(f"{a.out}/worst20.png", cv2.cvtColor(grid(tiles, 4), cv2.COLOR_RGB2BGR))

    with open(f"{a.out}/per_image.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)
    out = {"run": run, "k": k, "silhouette": sil, "errors_all": tot, "errors_worst100": tot100, "clusters": table}
    json.dump(out, open(f"{a.out}/summary.json", "w"), indent=1, default=float)

    sh = lambda d: f"경계 {d['edge_err']/d['err_px']:.0%} · 덩어리 놓침 {d['miss_blob']/d['err_px']:.0%} · 덩어리 잘못 잡음 {d['false_blob']/d['err_px']:.0%}"
    print("오류 픽셀 (val 전체):", sh(tot))
    print("오류 픽셀 (하위 100장):", sh(tot100))
    print("k 후보 silhouette:", {kk: round(v, 3) for kk, v in sil.items()}, "→ k =", k)
    print("군집 | 장수 | J&F | J | F | CelebA | 남성 | 어려움 | 경계/놓침/잘못 | 중앙값까지 올리면 | 태그")
    for t in table:
        print(f"c{t['cluster']} | {t['n']} | {t['jf']:.3f} | {t['j']:.3f} | {t['f']:.3f} | {t['celeba']:.0%} | {t['male']:.0%} | "
              f"{t['hard']:.0%} | {t['edge_share']:.0%}/{t['miss_share']:.0%}/{t['false_share']:.0%} | +{t['gain_if_median']:.4f} | {t['tags']}")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
