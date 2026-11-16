"""임계값 조정 + 저장본 앙상블 (val, 학습 없음, 캐시만 사용). 2026-11-12 사용자 지시 A.

캐시(outputs/prob_cache/*/<id>.npz, uint8 확률 p·반전 pf)를 섞어 확률 지도를 만들고 임계값을 바꿔 채점한다.
  변형
    6000          step 6000 원본
    6000+TTA      step 6000 원본·반전 평균                     (현재 최선, 0.5에서 0.8341)
    ens3          step 3000·5000·6000 원본 평균                  (저장본 앙상블)
    ens46_TTA     step 4000·6000 원본·반전 4장 평균              (저장본 앙상블 + TTA)
    ens_all       step 3000·5000 원본 + 4000·6000 원본·반전 6장 평균
  임계값 0.30~0.70 (0.05 간격). 0.5가 지금까지 쓴 값.

1) 빠른 훑기: em.jf_score(labels="hairseg")를 사진마다 직접 불러 변형×임계값 표를 만든다 (PNG 안 씀)
   - 확인: 6000·6000+TTA의 0.5 점수가 공식 표(0.8321·0.8341)와 같아야 한다. 다르면 멈춘다.
   - 선택 편향 추정: 사진을 반으로 나눠 한쪽에서 고른 임계값을 다른 쪽에서 채점 (양방향 평균)
2) 공식 채점: 변형마다 가장 좋은 임계값을 PNG로 저장 → em.evaluate_folder → em.compare(기준: 6000+TTA@0.5)

  python postproc_val.py [--limit N] [--workers 4]
결과: outputs/val_table_postproc.json, outputs/postproc/scores.npz, pred_masks/pp_*
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

WS = Path("/home/azureuser/workspace")
DATA = Path("/mnt/hairseg-v1-10k")
CACHE = WS / "outputs" / "prob_cache"
OUT = WS / "outputs"
sys.path.insert(0, str(WS))
sys.path.insert(0, str(WS / "hairseg_tools"))
import eval_methods as em  # noqa: E402
from eval_val import val_rows  # noqa: E402

THRS = [round(0.30 + 0.05 * k, 2) for k in range(9)]           # 0.30 … 0.70
SRC = {"s3000": "lora_s3000", "s5000": "lora_s5000", "s4000": "lora_1600", "s6000": "lora_6000"}
OFFICIAL = {"6000": 0.83210079112215, "6000+TTA": 0.8341076893641814}   # val_table_6000.json 원값 (임계값 0.5)


def load_maps(i):
    z = {k: np.load(CACHE / d / f"{i}.npz") for k, d in SRC.items()}
    f = lambda k, a="p": z[k][a].astype(np.float32) / 255
    p3, p5, p4, q4, p6, q6 = f("s3000"), f("s5000"), f("s4000"), f("s4000", "pf"), f("s6000"), f("s6000", "pf")
    return {
        "6000": p6,
        "6000+TTA": (p6 + q6) / 2,
        "ens3": (p3 + p5 + p6) / 3,
        "ens46_TTA": (p4 + q4 + p6 + q6) / 4,
        "ens_all": (p3 + p5 + p4 + q4 + p6 + q6) / 6,
    }


VARIANTS = ["6000", "6000+TTA", "ens3", "ens46_TTA", "ens_all"]


def score_one(row):
    gt = np.asarray(Image.open(DATA / row["mask"]))
    maps = load_maps(row["id"])
    out = np.zeros((len(VARIANTS), len(THRS), 3), np.float32)  # (J&F, J, F)
    for a, v in enumerate(VARIANTS):
        for b, t in enumerate(THRS):
            out[a, b] = em.jf_score(gt, maps[v] >= t, labels="hairseg", return_parts=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rows = val_rows()[: a.limit] if a.limit else val_rows()
    for k, d in SRC.items():                                     # 캐시 빠짐 확인
        miss = [r["id"] for r in rows if not (CACHE / d / f"{r['id']}.npz").exists()]
        if miss:
            raise SystemExit(f"캐시 {d}에 {len(miss)}장 없음 (예: {miss[:3]})")

    t0 = time.perf_counter()
    with Pool(a.workers) as pool:
        S = np.stack(pool.map(score_one, rows, chunksize=8))    # (N, V, T, 3)
    print(f"훑기 {len(rows)}장 · {time.perf_counter() - t0:.0f}초", flush=True)
    (OUT / "postproc").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "postproc" / "scores.npz", S=S, ids=[r["id"] for r in rows],
                        variants=VARIANTS, thrs=THRS)

    M = S.mean(0)                                                # (V, T, 3)
    t5 = THRS.index(0.5)
    if not a.limit:
        for v, ref in OFFICIAL.items():
            got = M[VARIANTS.index(v), t5, 0]
            if abs(got - ref) > 1e-5:
                raise SystemExit(f"확인 실패: {v}@0.5 = {got:.5f}, 공식 {ref} — 채점 방식이 공식과 다름. 멈춤")
        print("확인: 6000·6000+TTA의 0.5 점수가 공식 표와 같음")

    print("\nJ&F (행: 변형, 열: 임계값)")
    print("| 변형 | " + " | ".join(f"{t:.2f}" for t in THRS) + " |")
    print("|---|" + "---|" * len(THRS))
    for vi, v in enumerate(VARIANTS):
        print(f"| {v} | " + " | ".join(f"{M[vi, ti, 0]:.4f}" for ti in range(len(THRS))) + " |")

    # 선택 편향 추정: 짝수 번째에서 고르고 홀수 번째에서 채점, 반대도
    idx = np.arange(len(rows))
    halves = [(idx % 2 == 0, idx % 2 == 1), (idx % 2 == 1, idx % 2 == 0)]
    summary = []
    for vi, v in enumerate(VARIANTS):
        best = int(M[vi, :, 0].argmax())
        held = [S[te][:, vi, int(S[tr][:, vi, :, 0].mean(0).argmax()), 0].mean() for tr, te in halves]
        summary.append({"variant": v, "best_thr": THRS[best], "jf": float(M[vi, best, 0]), "j": float(M[vi, best, 1]),
                        "f": float(M[vi, best, 2]), "jf_at_0.5": float(M[vi, t5, 0]), "jf_heldout": float(np.mean(held))})
    print("\n| 변형 | 최적 임계값 | J | F | J&F | 0.5일 때 | 반 나눠 고른 추정 |\n|---|---|---|---|---|---|---|")
    for s in summary:
        print(f"| {s['variant']} | {s['best_thr']:.2f} | {s['j']:.4f} | {s['f']:.4f} | {s['jf']:.4f} | "
              f"{s['jf_at_0.5']:.4f} | {s['jf_heldout']:.4f} |")
    if a.limit:
        print("(--limit: 공식 채점 건너뜀)")
        return

    # 공식 채점: 변형별 최적 임계값 (+ 앙상블은 0.5도) → PNG → evaluate_folder → compare
    base = {r["name"]: r["run_dir"] for r in json.load(open(OUT / "val_table_6000.json"))}["lora_6000+TTA"]
    todo = [(s["variant"], s["best_thr"]) for s in summary if s["best_thr"] != 0.5]
    todo += [(v, 0.5) for v in ("ens3", "ens46_TTA", "ens_all")]
    results = []
    for v, t in todo:
        name = f"pp_{v}_t{t:.2f}"
        md = OUT / "pred_masks" / name
        md.mkdir(parents=True, exist_ok=True)
        for r in rows:
            Image.fromarray(np.where(load_maps(r["id"])[v] >= t, 255, 0).astype(np.uint8)).save(md / f"{r['id']}.png")
        res = em.evaluate_folder(str(md), data=em.hairseg("val"), name=name, out_dir=str(OUT / "eval_runs"), verbose=False)
        results.append(res)
        print(f"\n공식 {name}: J&F {res['jf']:.4f} J {res['j']:.4f} F {res['f']:.4f}", flush=True)
        em.compare(res["run_dir"], base)
    json.dump({"sweep": {v: {f"{t:.2f}": M[vi, ti].tolist() for ti, t in enumerate(THRS)} for vi, v in enumerate(VARIANTS)},
               "summary": summary,
               "official": [{k: r[k] for k in ("name", "j", "f", "jf", "n", "run_dir")} for r in results],
               "baseline": "lora_6000+TTA @0.5 = 0.8341"},
              open(OUT / "val_table_postproc.json", "w"), ensure_ascii=False, indent=1)
    print("\n저장:", OUT / "val_table_postproc.json")


if __name__ == "__main__":
    main()
