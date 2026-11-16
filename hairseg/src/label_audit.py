"""라벨 천장 점검 (val, CPU, 학습·GPU 없음). 2026-11-12 사용자 지시 0번.

사용 모델: step 6000 + TTA + 임계값 0.4 (캐시 prob_cache/lora_6000의 p·pf 평균 ≥ 0.4)

1) 겹친 이미지: 출처(celebamask-hq / lapa)별로 J&F가 가장 낮은 N장씩 → outputs/label_audit/<출처>_<순위>_<id>.jpg
   패널 3개 (각 512×512)
     [사진]  원본
     [정답]  정답 라벨 색칠: 머리카락 노랑 · 얼굴 파랑 · 무시(255) 회색 빗금 없이 진회색. 정답 머리 경계는 흰 선
     [비교]  초록 = 맞음(둘 다 머리), 빨강 = 넘침(예측만 머리), 파랑 = 놓침(정답만 머리). 흰 선 = 정답 경계
   위에 J&F·J·F, 경계 정밀도(Pb)·재현율(Rb)
2) 라벨 경계 품질 지표 (val 1,000장 전부, 출처별 평균). 정답이 맞는지 직접 알 방법은 없어서 사진과의 관계로 간접 측정한다
   - 꼭짓점 밀도: 정답 머리 윤곽을 1px 오차로 다각형 근사했을 때 윤곽 100px당 꼭짓점 수.
                  손으로 찍은 거친 다각형 라벨이면 직선 구간이 길어 낮게 나온다
   - 직선 비율:   위 근사에서 길이 ≥ 15px인 직선 변이 윤곽에서 차지하는 비율
   - 경계-에지 정렬: 사진 밝기 기울기(Sobel)를 정답 경계 위에서 잰 평균 ÷ 경계에서 3~6px 떨어진 띠에서 잰 평균.
                  1보다 클수록 정답 경계가 실제 사진 가장자리에 붙어 있다
   - 모델 F, 경계 정밀도·재현율 (같은 출처끼리 비교용)
   무시 영역·사진 테두리에서 4px 안의 윤곽은 채점과 같이 뺀다.

  python label_audit.py [--n 20]
결과: outputs/label_audit/*.jpg, outputs/label_audit/summary.json, 표 출력
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

WS = Path("/home/azureuser/workspace")
DATA = Path("/mnt/hairseg-v1-10k")
CACHE = WS / "outputs" / "prob_cache" / "lora_6000"
OUT = WS / "outputs" / "label_audit"
sys.path.insert(0, str(WS))
sys.path.insert(0, str(WS / "hairseg_tools"))
import eval_methods as em  # noqa: E402
from eval_val import val_rows  # noqa: E402

THR = 0.4
TOL = 3


def source(i):
    return "lapa" if i.startswith("lapa") else "celebamask-hq" if i.startswith("celebamask") else i.split("_")[0]


def pred_mask(i):
    z = np.load(CACHE / f"{i}.npz")
    return (z["p"].astype(np.float32) + z["pf"].astype(np.float32)) / 510 >= THR


def keep_zone(valid):
    """채점과 같은 규칙: 무시 영역·사진 테두리에서 tol+1 px 안의 윤곽은 뺀다"""
    h, w = valid.shape
    yy, xx = np.ogrid[:h, :w]
    d = np.minimum(np.minimum(yy + 1, h - yy), np.minimum(xx + 1, w - xx)).astype(np.float32)
    if not valid.all():
        d = np.minimum(d, cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE))
    return d > TOL + 1


def label_quality(img, G, valid):
    """정답 윤곽의 꼭짓점 밀도, 직선 비율, 경계-에지 정렬"""
    keep = keep_zone(valid)
    cs, _ = cv2.findContours(G.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    L = V = S = 0.0
    for c in cs:
        pts = c[:, 0, :]
        ok = keep[pts[:, 1], pts[:, 0]]
        if ok.sum() < 20:
            continue
        ap = cv2.approxPolyDP(c, 1.0, True)[:, 0, :]
        seg = np.linalg.norm(np.roll(ap, -1, 0) - ap, axis=1)
        mid = ((np.roll(ap, -1, 0) + ap) / 2).astype(int).clip(0, 511)
        inz = keep[mid[:, 1], mid[:, 0]]                         # 채점 구역 안의 변만
        L += seg[inz].sum()
        V += inz.sum()
        S += seg[inz & (seg >= 15)].sum()
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gm = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    gb = em._inner_boundary(G) & keep
    if not gb.any() or L == 0:
        return None
    d = em._dist_to(gb)
    band = (d >= 3) & (d <= 6) & keep
    return {"vert_per100": 100 * V / L, "straight": S / L, "edge_align": float(gm[gb].mean() / max(gm[band].mean(), 1e-6))}


def panel(img, gt, G, P):
    a = img.astype(np.float32)
    lab = a.copy()
    for m, c in ((gt == 2, (255, 220, 0)), (gt == 1, (60, 120, 255)), (gt == 255, (60, 60, 60))):
        lab[m] = 0.45 * lab[m] + 0.55 * np.array(c)
    cmp_ = a * 0.5
    for m, c in ((G & P, (40, 200, 40)), (P & ~G, (255, 40, 40)), (G & ~P, (40, 90, 255))):
        cmp_[m] = 0.35 * a[m] + 0.65 * np.array(c)
    edge = em._inner_boundary(G)
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    lab[edge] = cmp_[edge] = 255
    return np.concatenate([a, lab, cmp_], 1).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="출처별 낮은 순 장수")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = val_rows()
    per = []
    for r in rows:
        gt = np.asarray(Image.open(DATA / r["mask"]))
        G, valid = em.label_to_hair(gt, "hairseg")
        P = pred_mask(r["id"]) & valid
        jf, j, f = em.jf_score(gt, P, labels="hairseg", return_parts=True)
        _, pb, rb = em.f_score(gt, P, labels="hairseg", return_parts=True)
        img = np.asarray(Image.open(DATA / r["image"]).convert("RGB"))
        q = label_quality(img, G, valid)
        per.append({"id": r["id"], "src": source(r["id"]), "jf": jf, "j": j, "f": f, "pb": pb, "rb": rb, **(q or {})})

    jf_all = np.mean([p["jf"] for p in per])
    print(f"확인: 6000+TTA@{THR} 전체 J&F {jf_all:.4f} (postproc 표 0.8496과 같아야 함)")

    keys = ["jf", "j", "f", "pb", "rb", "vert_per100", "straight", "edge_align"]
    summ = {}
    print("\n| 출처 | 장수 | J&F | J | F | 경계 정밀도 | 경계 재현율 | 꼭짓점/100px | 직선 비율 | 경계-에지 정렬 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in sorted({p["src"] for p in per}):
        g = [p for p in per if p["src"] == s]
        m = {k: float(np.mean([p[k] for p in g if k in p])) for k in keys}
        nq = sum("edge_align" in p for p in g)
        summ[s] = {"n": len(g), "n_quality": nq, **m}
        print(f"| {s} | {len(g)} | " + " | ".join(f"{m[k]:.3f}" for k in keys) + " |")

    picked = []
    for s in sorted(summ):
        g = sorted([p for p in per if p["src"] == s], key=lambda p: p["jf"])[: a.n]
        for k, p in enumerate(g, 1):
            r = next(x for x in rows if x["id"] == p["id"])
            gt = np.asarray(Image.open(DATA / r["mask"]))
            G, valid = em.label_to_hair(gt, "hairseg")
            P = pred_mask(p["id"]) & valid
            im = panel(np.asarray(Image.open(DATA / r["image"]).convert("RGB")), gt, G, P)
            im = cv2.copyMakeBorder(im, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            cv2.putText(im, f"{p['id']}  J&F {p['jf']:.3f} J {p['j']:.3f} F {p['f']:.3f} Pb {p['pb']:.2f} Rb {p['rb']:.2f}"
                        "   | photo | GT: hair yellow, face blue, ignore gray | green ok, red over, blue miss",
                        (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            fp = OUT / f"{s}_{k:02d}_{p['id']}.jpg"
            Image.fromarray(im).save(fp, quality=90)
            picked.append({**p, "file": str(fp)})
        lo = [p["jf"] for p in g]
        print(f"{s}: 낮은 {len(g)}장 J&F {min(lo):.3f}~{max(lo):.3f} 저장")

    json.dump({"model": f"6000+TTA@{THR}", "jf_all": float(jf_all), "by_source": summ, "picked": picked},
              open(OUT / "summary.json", "w"), ensure_ascii=False, indent=1)
    print("저장:", OUT / "summary.json")


if __name__ == "__main__":
    main()
