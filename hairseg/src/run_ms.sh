#!/usr/bin/env bash
# 2단계: 멀티스케일 TTA (이진 U-Net++ step 19000, 3클래스 U-Net++ best) → 반전만 vs 멀티스케일 비교·선택
# 사용: nohup setsid bash run_ms.sh > ../outputs/ms_run.log 2>&1 &
# 실패하면 멈추고 progress.md에 에러 요약. 자동 재시작 없음.
set -u
cd /home/azureuser/workspace/hairseg_tools || exit 9
PY=/anaconda/envs/ML/bin/python
O=/home/azureuser/workspace/outputs
log() { echo "| $(TZ=Asia/Seoul date +%H:%M) | $1 | $2 |" >> "$O/progress.md"; }
fail() { log "실패" "$1. 에러 요약: $(grep -viE 'warn' "$2" | grep -E 'Error|error|Traceback|멈춤' | tail -3 | tr '\n|' '  ' | cut -c1-300) — 다음 단계로 넘어가지 않고 멈춤"; exit 1; }

[ -f "$O/unetpp3/best.pt" ] || { log "실패" "2단계: 3클래스 best.pt가 없음 (1단계 미완료) — 멈춤"; exit 1; }
log "시작" "2단계 멀티스케일 TTA (0.9·1.0·1.1배 + 반전): 이진 U-Net++ step 19000, 3클래스 U-Net++ best (ms.log)"
$PY ms_tta.py --model bin --ckpt "$O/unetpp/best.pt"  --name unetpp_ms  >  "$O/ms.log" 2>&1 || fail "이진 U-Net++ 멀티스케일 추론" "$O/ms.log"
$PY ms_tta.py --model tri --ckpt "$O/unetpp3/best.pt" --name unetpp3_ms >> "$O/ms.log" 2>&1 || fail "3클래스 U-Net++ 멀티스케일 추론" "$O/ms.log"
$PY ensemble_val.py --models unetpp unetpp_ms unetpp3 unetpp3_ms --combos unetpp unetpp_ms unetpp3 unetpp3_ms \
    --also_t05 unetpp unetpp_ms unetpp3 unetpp3_ms --thr_max 0.85 --table "$O/val_table_ms.json" --tag ms >> "$O/ms.log" 2>&1 \
    || fail "멀티스케일 비교 채점" "$O/ms.log"
$PY choose_ms.py >> "$O/ms.log" 2>&1 || fail "멀티스케일 선택" "$O/ms.log"
log "완료" "2단계: $(grep -E '^선택:' "$O/ms.log" | tail -1) → outputs/ms_choice.json, val_table_ms.json"
