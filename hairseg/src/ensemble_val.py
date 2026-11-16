"""여러 모델의 TTA 확률 지도를 섞어 val로 비율·임계값을 고르는 채점. 2026-11-12 사용자 지시 1·3단계 공용.

모델 확률 지도 = 캐시(prob_cache/<dir>/<id>.npz)의 (p + pf) / 2   ← 모든 모델 TTA 포함
  sam3     → lora_6000   (step 6000)
  sapiens2 → sapiens2
  unetpp   → unetpp      (3단계에서 만들 캐시)
조합마다
  - 섞는 비율: 모델 가중치 합 1, 0.1 간격 격자 (2개: 11가지, 3개: 66가지). 단독은 가중치 1 하나
  - 임계값: 섞은 확률 지도에 0.30~0.70 (0.05 간격)
  - 고르기: val 전체 최고 (비율, 임계값). 반 나눠 고른 추정 = 짝수 번째로 고르고 홀수 번째로 채점, 반대도, 평균
  - 공식: 고른 조합을 PNG로 → em.evaluate_folder → em.compare(기준: pp_6000+TTA_t0.40 = 0.8496)
  - --also_t05: 단독 모델은 임계값 0.5 결과도 공식 채점

  python ensemble_val.py --models sam3 sapiens2 --combos sapiens2 sam3+sapiens2 --also_t05 sapiens2 \
                         --table ../outputs/val_table_sapiens.json --tag sap
결과: --table JSON, outputs/ensemble/<tag>_scores.npz, pred_masks/ens_<tag>_*
"""
import argparse
import itertools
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

DIRS = {"sam3": "lora_6000", "sapiens2": "sapiens2", "unetpp": "unetpp",
        "unetpp_ms": "unetpp_ms", "unetpp3": "unetpp3", "unetpp3_ms": "unetpp3_ms"}   # --dir_map으로 바꿀 수 있음
THRS = [round(0.30 + 0.05 * k, 2) for k in range(9)]
BASELINE = ("pp_6000+TTA_t0.40", 0.8496)
SAM3_CHECK = 0.8495610356330872                                  # sam3 단독 @0.40 원값 (val_table_postproc.json). 캐시·방식 확인


def weight_grid(n, step=0.1):
    k = round(1 / step)
    return [tuple(c / k for c in comb) for comb in itertools.product(range(k + 1), repeat=n) if sum(comb) == k]


def tta(name, i):
    z = np.load(CACHE / DIRS[name] / f"{i}.npz")
    return (z["p"].astype(np.float32) + z["pf"].astype(np.float32)) / 510


G = {}                                                           # 작업 프로세스 공유: 조합·가중치


def score_one(row):
    gt = np.asarray(Image.open(DATA / row["mask"]))
    maps = {m: tta(m, row["id"]) for m in G["models"]}
    out = []
    for combo, ws in G["plan"]:
        res = np.zeros((len(ws), len(THRS), 3), np.float32)
        for wi, w in enumerate(ws):
            pm = sum(wk * maps[m] for wk, m in zip(w, combo))
            for ti, t in enumerate(THRS):
                res[wi, ti] = em.jf_score(gt, pm >= t, labels="hairseg", return_parts=True)
        out.append(res)
    return out


def init(models, plan):
    G["models"], G["plan"] = models, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--dir_map", nargs="*", default=[], help='모델 이름=캐시 폴더 (예: unetpp=unetpp_ms). 2단계에서 고른 TTA 버전 지정용')
    ap.add_argument("--combos", nargs="+", required=True, help="예: sapiens2  sam3+sapiens2  sam3+sapiens2+unetpp")
    ap.add_argument("--also_t05", nargs="*", default=[], help="임계값 0.5도 공식 채점할 단독 모델")
    ap.add_argument("--table", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--step3", type=float, help="모델 3개 조합만 다른 비율 간격 (예: 0.2 → 21가지). 없으면 --step")
    ap.add_argument("--near", help='한 조합만 중심 비율 근처를 --step 간격으로: "sam3+sapiens2+unetpp=0.6,0.2,0.2"')
    ap.add_argument("--near_radius", type=float, default=0.1, help="--near에서 각 모델 비율이 중심에서 벗어날 수 있는 최대 폭")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--thr_max", type=float, default=0.70, help="임계값 위쪽 끝 (0.30부터 0.05 간격). 3단계는 0.85")
    a = ap.parse_args()
    global THRS                                                  # 작업 프로세스는 fork로 이 값을 물려받음
    THRS = [round(0.30 + 0.05 * k, 2) for k in range(round((a.thr_max - 0.30) / 0.05) + 1)]
    print("임계값:", THRS[0], "~", THRS[-1], f"({len(THRS)}개)", flush=True)
    for kv in a.dir_map:                                         # 작업 프로세스는 fork로 바뀐 DIRS를 물려받음
        k, v = kv.split("=")
        DIRS[k] = v
    bad = [m for m in a.models if m not in DIRS]
    if bad:
        raise SystemExit(f"모르는 모델 이름 {bad} (DIRS 또는 --dir_map에 없음)")
    print("캐시:", {m: DIRS[m] for m in a.models}, flush=True)
    rows = val_rows()[: a.limit] if a.limit else val_rows()
    for m in a.models:
        miss = [r["id"] for r in rows if not (CACHE / DIRS[m] / f"{r['id']}.npz").exists()]
        if miss:
            raise SystemExit(f"{m} 캐시({DIRS[m]})에 {len(miss)}장 없음")
    plan = []
    for c in a.combos:
        combo = tuple(c.split("+"))
        if any(m not in a.models for m in combo):
            raise SystemExit(f"조합 {c}의 모델이 --models에 없음")
        st = a.step3 if (len(combo) >= 3 and a.step3) else a.step
        ws = weight_grid(len(combo), st) if len(combo) > 1 else [(1.0,)]
        if a.near and a.near.split("=")[0] == c:                 # 이 조합은 중심 비율 근처만 (각 모델 ±near_radius, a.step 간격)
            center = [float(v) for v in a.near.split("=")[1].split(",")]
            if len(center) != len(combo) or abs(sum(center) - 1) > 1e-6:
                raise SystemExit(f"--near 비율 {center}이 조합 {c}와 안 맞음 (개수·합 1)")
            ws = [w for w in weight_grid(len(combo), a.step)
                  if max(abs(x - y) for x, y in zip(w, center)) <= a.near_radius + 1e-9]
        plan.append((combo, ws))
    if "sam3" in a.models and not any(c == ("sam3",) for c, _ in plan):
        plan.insert(0, (("sam3",), [(1.0,)]))                    # 확인용으로 SAM3 단독은 항상 넣음
    print("조합:", ", ".join(f"{'+'.join(c)}({len(w)}비율)" for c, w in plan), flush=True)

    t0 = time.perf_counter()
    with Pool(a.workers, initializer=init, initargs=(a.models, plan)) as pool:
        per = pool.map(score_one, rows, chunksize=8)
    print(f"훑기 {len(rows)}장 · {time.perf_counter() - t0:.0f}초", flush=True)
    S = [np.stack([p[k] for p in per]) for k in range(len(plan))]  # 조합별 (N, W, T, 3)
    (OUT / "ensemble").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "ensemble" / f"{a.tag}_scores.npz", ids=[r["id"] for r in rows], thrs=THRS,
                        **{"+".join(c): s for (c, _), s in zip(plan, S)},
                        **{"w_" + "+".join(c): np.array(w) for c, w in plan})

    if not a.limit and "sam3" in a.models:
        k = [c for c, _ in plan].index(("sam3",))
        got = S[k][:, 0, THRS.index(0.4), 0].mean()
        if abs(got - SAM3_CHECK) > 1e-5:
            raise SystemExit(f"확인 실패: sam3@0.40 = {got:.5f} ≠ {SAM3_CHECK}. 멈춤")
        print(f"확인: sam3 단독@0.40 = {got:.4f} (기준과 같음)")

    idx = np.arange(len(rows))
    halves = ((idx % 2 == 0, idx % 2 == 1), (idx % 2 == 1, idx % 2 == 0))
    summary = []
    for (combo, ws), s in zip(plan, S):
        M = s.mean(0)                                            # (W, T, 3)
        wi, ti = np.unravel_index(M[:, :, 0].argmax(), M[:, :, 0].shape)
        held = []
        for tr, te in halves:
            m2 = s[tr].mean(0)[:, :, 0]
            a2, b2 = np.unravel_index(m2.argmax(), m2.shape)
            held.append(s[te][:, a2, b2, 0].mean())
        summary.append({"combo": "+".join(combo), "weights": dict(zip(combo, map(float, ws[wi]))), "thr": THRS[ti],
                        "jf": float(M[wi, ti, 0]), "j": float(M[wi, ti, 1]), "f": float(M[wi, ti, 2]),
                        "jf_heldout": float(np.mean(held)),
                        "jf_t05": float(M[wi, THRS.index(0.5), 0]) if len(combo) == 1 else None})
    print("\n| 조합 | 비율 | 임계값 | J | F | J&F | 반 나눠 고른 추정 | 단독@0.5 |\n|---|---|---|---|---|---|---|---|")
    for s in summary:
        w = " ".join(f"{m} {v:.1f}" for m, v in s["weights"].items())
        t05 = f"{s['jf_t05']:.4f}" if s["jf_t05"] is not None else "–"
        print(f"| {s['combo']} | {w} | {s['thr']:.2f} | {s['j']:.4f} | {s['f']:.4f} | {s['jf']:.4f} | {s['jf_heldout']:.4f} | {t05} |")
    if a.limit:
        print("(--limit: 공식 채점 건너뜀)")
        return

    base_dir = {r["name"]: r["run_dir"] for r in json.load(open(OUT / "val_table_postproc.json"))["official"]}[BASELINE[0]]
    todo = [(s["combo"], s["weights"], s["thr"]) for s in summary if s["combo"] != "sam3"]
    todo += [(m, {m: 1.0}, 0.5) for m in a.also_t05 if not any(t[0] == m and t[2] == 0.5 for t in todo)]
    official = []
    for combo, w, t in todo:
        name = f"ens_{a.tag}_{combo}_" + "_".join(f"{v:.1f}" for v in w.values()) + f"_t{t:.2f}"
        md = OUT / "pred_masks" / name
        md.mkdir(parents=True, exist_ok=True)
        for r in rows:
            pm = sum(v * tta(m, r["id"]) for m, v in w.items())
            Image.fromarray(np.where(pm >= t, 255, 0).astype(np.uint8)).save(md / f"{r['id']}.png")
        res = em.evaluate_folder(str(md), data=em.hairseg("val"), name=name, out_dir=str(OUT / "eval_runs"), verbose=False)
        print(f"\n공식 {name}: J&F {res['jf']:.4f} J {res['j']:.4f} F {res['f']:.4f}", flush=True)
        em.compare(res["run_dir"], base_dir)
        official.append({"combo": combo, "weights": w, "thr": t, **{k: res[k] for k in ("name", "j", "f", "jf", "n", "run_dir")}})
    json.dump({"baseline": {"name": BASELINE[0], "jf": BASELINE[1]}, "thrs": THRS, "summary": summary, "official": official},
              open(a.table, "w"), ensure_ascii=False, indent=1)
    print("\n저장:", a.table)


if __name__ == "__main__":
    main()
