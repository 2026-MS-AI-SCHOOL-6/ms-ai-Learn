"""2단계 선택: 모델마다 '반전만 TTA' vs '멀티스케일(0.9·1.0·1.1)+반전 TTA' 중 val J&F(각자 최적 임계값)가 높은 쪽.
같은 사진끼리 em.compare도 출력. 결과: outputs/ms_choice.json  {"unetpp": "<캐시 폴더>", "unetpp3": "<캐시 폴더>"}"""
import json
import sys
from pathlib import Path

WS = Path("/home/azureuser/workspace")
O = WS / "outputs"
sys.path.insert(0, str(WS))
import eval_methods as em  # noqa: E402

t = json.load(open(O / "val_table_ms.json"))
S = {s["combo"]: s for s in t["summary"]}
R = {}
for r in t["official"]:                                         # 최적 임계값으로 공식 채점한 것만 (0.5 추가분 제외)
    if abs(r["thr"] - S[r["combo"]]["thr"]) < 1e-9:
        R[r["combo"]] = r
choice, lines = {}, []
for base in ("unetpp", "unetpp3"):
    ms = base + "_ms"
    a, b = S[ms], S[base]
    print(f"\n{base}: 반전만 {b['jf']:.4f}@{b['thr']:.2f} (반 나눠 {b['jf_heldout']:.4f}) vs 멀티스케일 {a['jf']:.4f}@{a['thr']:.2f} (반 나눠 {a['jf_heldout']:.4f})")
    em.compare(R[ms]["run_dir"], R[base]["run_dir"])
    pick = ms if a["jf"] > b["jf"] else base
    choice[base] = pick
    lines.append(f"{base} → {pick} (반전만 {b['jf']:.4f}, 멀티스케일 {a['jf']:.4f})")
json.dump(choice, open(O / "ms_choice.json", "w"), indent=1)
print("\n선택:", "; ".join(lines))
