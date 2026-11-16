"""3단계 후처리: val 최고 조합에서 모델을 하나씩 뺐을 때 점수가 얼마나 떨어지는지 (val, test 미사용).
뺀 조합의 점수는 같은 표에서 그 조합끼리 비율·임계값을 다시 고른 값(같은 15조합 탐색 결과). 같은 사진끼리 em.compare도 함.
결과를 outputs/val_table_ensemble4.json의 "ablation" 키로 덧붙인다(이 표는 3단계가 새로 만든 파일)."""
import json
import sys
from pathlib import Path

WS = Path("/home/azureuser/workspace")
O = WS / "outputs"
sys.path.insert(0, str(WS))
import eval_methods as em  # noqa: E402

P = O / "val_table_ensemble4.json"
t = json.load(open(P))
S = {s["combo"]: s for s in t["summary"]}
R = {r["combo"]: r for r in t["official"] if abs(r["thr"] - S[r["combo"]]["thr"]) < 1e-9}
best = max(S.values(), key=lambda s: s["jf"])
models = best["combo"].split("+")
print(f"val 최고: {best['combo']} {best['weights']} @{best['thr']:.2f} = {best['jf']:.4f} (반 나눠 {best['jf_heldout']:.4f})")
abl = []
if len(models) > 1:
    for m in models:
        rest = [x for x in models if x != m]
        key = next(c for c in S if sorted(c.split("+")) == sorted(rest))
        s = S[key]
        print(f"\n− {m} → {key} {s['weights']} @{s['thr']:.2f} = {s['jf']:.4f} (차이 {s['jf'] - best['jf']:+.4f})")
        if best["combo"] in R and key in R:
            em.compare(R[best["combo"]]["run_dir"], R[key]["run_dir"])
        abl.append({"removed": m, "combo": key, "weights": s["weights"], "thr": s["thr"], "jf": s["jf"], "drop": s["jf"] - best["jf"]})
t["ablation"] = {"best": {k: best[k] for k in ("combo", "weights", "thr", "jf", "j", "f", "jf_heldout")}, "rows": abl}
json.dump(t, open(P, "w"), ensure_ascii=False, indent=1)
print("\n모델 빼기 요약:", "; ".join(f"−{a['removed']} {a['drop']:+.4f}" for a in abl) or "단독 모델이 최고라 뺄 모델 없음")
