#!/usr/bin/env python
"""Write SUMMARY.md and experiments_summary.csv/json from the saved artifacts (no computation)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from common import EXP_DIR, UPP_VAL_JF, DL_VAL_JF, now, write_json

E = EXP_DIR


def jl(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


state = jl(E / "run_state.json") or {}
s1 = jl(E / "stage1" / "summary.json")
s1_rows = list(csv.DictReader(open(E / "stage1" / "results.csv"))) if (E / "stage1" / "results.csv").exists() else []
exps = []
for d in sorted((E / "stage2").glob("*")) if (E / "stage2").exists() else []:
    cfg = jl(d / "config.json") or {}
    summ = jl(d / "summary.json") or jl(d / "status.json") or {}
    ep = list(csv.DictReader(open(d / "epochs.csv"))) if (d / "epochs.csv").exists() else []
    best = max(ep, key=lambda r: float(r["val_jf"])) if ep else None
    exps.append({"name": d.name, "loss": cfg.get("config", {}).get("loss", {}), "lr": cfg.get("config", {}).get("optimizer", {}).get("learning_rate"),
                 "epochs_planned": cfg.get("config", {}).get("experiment", {}).get("epochs"), "epochs_run": len(ep),
                 "stop_reason": summ.get("stop_reason", summ.get("state")), "best_epoch_any": int(best["epoch"]) if best else None,
                 "best_val_j": float(best["val_j"]) if best else None, "best_val_f": float(best["val_f"]) if best else None,
                 "best_val_jf": float(best["val_jf"]) if best else None, "improved_over_upp": bool(summ.get("improved_over_start")),
                 "train_hours": sum(float(r["train_seconds"]) for r in ep) / 3600, "val_hours": sum(float(r["val_seconds"]) for r in ep) / 3600,
                 "peak_train_gib": max((float(r["train_peak_reserved_gib"]) for r in ep), default=None),
                 "checkpoint": summ.get("best_checkpoint"), "epochs": ep})
cand = jl(E / "final" / "candidates.json") or []
decision = jl(E / "final" / "decision.json")
final = jl(E / "final" / "final_results.json")
ana = jl(E / "final" / "test_analysis.json")
backup = jl(E / "backup_info.json")

L = []
w = L.append
w("# HairSeg 야간 자동 실험 요약 (2026-11-11)\n")
w(f"작성: {now()} · 위치: `{E}`\n")
w("모든 선택은 Validation 1,000장으로만 했고, Test 1,000장은 최종 선택한 파이프라인에 한 번만 사용했습니다. "
  "평가는 공식 `eval_methods.py` (jf3-v1, 경계 ±3px), 전처리·분할은 기존과 동일합니다.\n")
w("## 1. 실행 기록\n")
w("| 단계 | 상태 | 시작 | 종료 | 분 | 비고 |\n|---|---|---|---|---:|---|")
for s in state.get("steps", []):
    w(f"| {s['name']} | {s['status']} | {s.get('start','')[11:19]} | {s.get('end','')[11:19]} | {s.get('minutes',0):.1f} | {s.get('note','')} |")
w(f"\n총 경과: {state.get('elapsed_hours', 0):.2f}시간 (한도 8시간). 종료 사유: {state.get('end_reason', '-')}\n")

w("## 2. 1단계: 추가 학습 없는 개선 (Validation)\n")
if s1:
    w(f"기준 U-Net++ Validation J&F {UPP_VAL_JF:.4f}, DeepLabV3+ {DL_VAL_JF:.4f}.\n")
    w("| 단계 | 설정 | J | F | J&F | Δ vs U-Net++ | GPU ms/장 | 후처리 ms/장 | forward 수 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|")
    top = {}
    for r in s1_rows:
        if r["step"] not in top or float(r["jf"]) > float(top[r["step"]]["jf"]):
            top[r["step"]] = r
    show = [r for r in s1_rows if r["config"] in ("upp", "dl", "upp+flipTTA")] + [top[k] for k in ("tta/ensemble", "threshold", "postprocess") if k in top]
    seen = set()
    for r in show:
        if r["config"] in seen:
            continue
        seen.add(r["config"])
        w(f"| {r['step']} | `{r['config']}` | {float(r['j']):.4f} | {float(r['f']):.4f} | {float(r['jf']):.4f} | {float(r['jf'])-UPP_VAL_JF:+.4f} | {r['gpu_inference_ms_per_img']} | {r['postprocess_ms_per_img']} | {r['forward_passes']} |")
    w(f"\n선택: **`{s1['selected']['label']}`** — 공식 evaluate() Validation J {s1['official_val']['j']:.4f} · F {s1['official_val']['f']:.4f} · J&F {s1['official_val']['jf']:.4f} "
      f"(U-Net++ 대비 {s1['gain_over_upp']:+.4f}). 각 단계는 Validation J&F가 {0.0003}이상 오를 때만 채택. 전체 {s1['n_configs']}개 설정, 전체 표: `stage1/results.csv`.\n")
else:
    w("1단계 결과 없음 (실행 기록 참고).\n")

w("## 3. 2단계: U-Net++ Fine-tuning (Validation)\n")
if exps:
    w("| 실험 | Loss | α | lr | Epoch(실행/계획) | 최고 Epoch | Val J | Val F | Val J&F | Δ vs U-Net++ | 학습+검증 시간 | 종료 사유 |\n|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for x in exps:
        lo = x["loss"]
        w(f"| {x['name']} | {lo.get('name','')} | {lo.get('boundary_alpha','')} | {x['lr']} | {x['epochs_run']}/{x['epochs_planned']} | {x['best_epoch_any']} | "
          f"{(x['best_val_j'] or 0):.4f} | {(x['best_val_f'] or 0):.4f} | {(x['best_val_jf'] or 0):.4f} | {((x['best_val_jf'] or 0)-UPP_VAL_JF):+.4f} | "
          f"{(x['train_hours']+x['val_hours'])*60:.0f}분 | {x['stop_reason']} |")
    w("\n모든 실험은 기존 `runs/unetplusplus_full_20261111/checkpoints/best.pt`(Epoch 28)에서 시작, BN 통계 고정, batch 4, fp16, seed 2026, 증강은 기존 결정론적 계획의 Epoch 31~. "
      "best.pt는 시작 모델의 Validation J&F를 넘을 때만 저장.\n")
    for x in exps:
        w(f"<details><summary>{x['name']} epoch log</summary>\n\n| epoch | lr | train loss | val J | val F | val J&F |\n|---:|---:|---:|---:|---:|---:|")
        for r in x["epochs"]:
            w(f"| {r['epoch']} | {float(r['lr']):.2e} | {float(r['train_loss']):.4f} | {float(r['val_j']):.4f} | {float(r['val_f']):.4f} | {float(r['val_jf']):.4f} |")
        w("\n</details>\n")
else:
    w("2단계 실험 결과 없음.\n")

w("## 4. 최종 선택 (Validation 기준)\n")
if cand:
    w("| 후보 | 설정 | Validation J&F |\n|---|---|---:|")
    for c in cand:
        w(f"| {c['source']} | `{c['label']}` | {c['val_jf']:.4f} |")
if decision and decision.get("selected"):
    w(f"\n선택: **{decision['selected']['source']} · `{decision['selected']['label']}`** (Validation J&F {decision['selected']['val_jf']:.4f})\n")
if decision and decision.get("test_run") is False:
    w(f"\n**Test 평가 생략**: {decision['reason']}\n")

w("## 5. 최종 Test 결과 (1회 평가)\n")
if final and ana:
    t = final["test"]
    w(f"| 모델 | J | F | J&F |\n|---|---:|---:|---:|")
    for name, lab in (("deeplabv3plus", "DeepLabV3+ (기존)"), ("unetplusplus", "U-Net++ (기존)")):
        r = ana["versus"][name]["reference"]
        w(f"| {lab} | {r['j']:.4f} | {r['f']:.4f} | {r['jf']:.4f} |")
    w(f"| **선택 파이프라인** | **{t['j']:.4f}** | **{t['f']:.4f}** | **{t['jf']:.4f}** |\n")
    for name, lab in (("unetplusplus", "U-Net++"), ("deeplabv3plus", "DeepLabV3+")):
        v = ana["versus"][name]
        w(f"- {lab} 대비: " + ", ".join(f"{k.upper() if k!='jf' else 'J&F'} {v[f'delta_{k}']['mean']:+.4f} (95% CI {v[f'delta_{k}']['ci95'][0]:+.4f}~{v[f'delta_{k}']['ci95'][1]:+.4f})" for k in ("j", "f", "jf"))
          + f"; 이미지 {v['delta_jf']['better']}장 개선 / {v['delta_jf']['worse']}장 악화")
    w(f"\n목표 J&F 0.9: **{'달성' if ana['target_0_9']['reached'] else '미달'}** (격차 {ana['target_0_9']['gap']:+.4f}; J&F ≥ 0.9 이미지 비율 {ana['target_0_9']['share_images_ge_0_9']*100:.1f}%)\n")
    w("신뢰구간은 같은 1,000장 이미지 쌍 bootstrap(10,000회)으로, 학습 seed의 무작위성은 반영하지 않습니다.\n")
    w("그룹별 J&F 변화 (U-Net++ 대비):\n")
    w("| 그룹 | N | Δ J&F |\n|---|---:|---:|")
    for g, v in ana["versus"]["unetplusplus"]["delta_jf_by_group"].items():
        w(f"| {g} | {v['n']} | {v['mean']:+.4f} |")
    w("\n개선·악화 사례 이미지: `final/cases/` (빨강=과검출, 노랑=미검출, 흰색=정답 일치). 이미지별 비교: `final/per_image_comparison.csv`.\n")
else:
    w("최종 Test 결과 없음.\n")

w("## 6. 실패·중단 실험\n")
fails = [s for s in state.get("steps", []) if s["status"] not in ("ok", "skipped_by_design")]
fails += [{"name": x["name"], "status": x["stop_reason"], "note": "Validation 개선 없음" if not x["improved_over_upp"] else ""} for x in exps if x["stop_reason"] in ("early_stopping", "time_budget") or not x["improved_over_upp"]]
w("\n".join(f"- {f['name']}: {f['status']} {f.get('note','')}" for f in fails) or "- 없음")
w("\n## 7. 파일 위치\n")
w(f"- 실험 폴더: `{E}` (code/, stage1/, stage2/<실험>/{{config.json, epochs.csv, events.jsonl, checkpoints/best.pt, validation/}}, final/, logs/)")
if backup:
    w(f"- 백업 폴더: `{backup['backup_dir']}`\n- 압축 파일: `{backup['archive']}` ({backup['archive_bytes']:,} bytes, SHA256 `{backup['archive_sha256']}`)")
w("\n## 8. 다음 단계 제안\n")
w("- seed 3개 이상 반복으로 Fine-tuning 효과가 학습 무작위성보다 큰지 확인\n- 경계 중심 손실 외에 더 큰 인코더(ResNet50/ConvNeXt)·고해상도 입력 실험\n"
  "- 실패 사례(모자·어두운 배경·손) 보강 데이터, 주석 경계 품질 점검\n- 최종 파이프라인의 추론 비용(forward 수)과 정확도 트레이드오프 정리\n")
(E / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")

rows = [{"name": x["name"], **{k: x[k] for k in ("lr", "epochs_run", "best_epoch_any", "best_val_j", "best_val_f", "best_val_jf", "stop_reason", "train_hours", "val_hours", "peak_train_gib", "checkpoint")},
         "alpha": x["loss"].get("boundary_alpha"), "radius": x["loss"].get("boundary_radius_px")} for x in exps]
if rows:
    with (E / "experiments_summary.csv").open("w", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
write_json(E / "experiments_summary.json", {"stage1": s1, "stage2": rows, "candidates": cand, "decision": decision, "final": final, "test_analysis": ana})
print("SUMMARY.md written")
