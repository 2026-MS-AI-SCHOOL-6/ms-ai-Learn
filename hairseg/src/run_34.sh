#!/usr/bin/env bash
# 3단계(앙상블 재채점, val) → 4단계(최종 선택 기록 → test 1회 채점). 사용자가 3·4단계를 한 번에 승인한 뒤 띄운다.
# 사용: nohup setsid bash run_34.sh > ../outputs/run34.log 2>&1 &
# 실패하면 멈추고 progress.md에 에러 요약. 자동 재시작 없음. 3단계가 실패하면 4단계(test)는 시작하지 않는다.
set -u
cd /home/azureuser/workspace/hairseg_tools || exit 9
PY=/anaconda/envs/ML/bin/python
O=/home/azureuser/workspace/outputs
log() { echo "| $(TZ=Asia/Seoul date +%H:%M) | $1 | $2 |" >> "$O/progress.md"; }
fail() { log "실패" "$1. 에러 요약: $(grep -viE 'warn' "$2" | grep -E 'Error|error|Traceback|멈춤' | tail -3 | tr '\n|' '  ' | cut -c1-300) — 다음 단계로 넘어가지 않고 멈춤"; exit 1; }

[ -f "$O/ms_choice.json" ] || { log "실패" "3단계: ms_choice.json 없음 (2단계 미완료) — 멈춤"; exit 1; }
[ -f "$O/val_table_ensemble4.json" ] && { log "실패" "3단계: val_table_ensemble4.json이 이미 있음 — 덮어쓰지 않고 멈춤"; exit 1; }
MAP=$($PY -c "import json;c=json.load(open('$O/ms_choice.json'));print(f\"unetpp={c['unetpp']} unetpp3={c['unetpp3']}\")")
log "시작" "3단계 앙상블 재채점(val): sam3·sapiens2·unetpp·unetpp3 15조합, 2개 0.1·3·4개 0.2 간격, 임계값 0.30~0.85 (U-Net++ 캐시: ${MAP}) (ensemble4.log)"
$PY ensemble_val.py --models sam3 sapiens2 unetpp unetpp3 --dir_map $MAP \
  --combos sam3 sapiens2 unetpp unetpp3 \
           sam3+sapiens2 sam3+unetpp sam3+unetpp3 sapiens2+unetpp sapiens2+unetpp3 unetpp+unetpp3 \
           sam3+sapiens2+unetpp sam3+sapiens2+unetpp3 sam3+unetpp+unetpp3 sapiens2+unetpp+unetpp3 \
           sam3+sapiens2+unetpp+unetpp3 \
  --step 0.1 --step3 0.2 --thr_max 0.85 --table "$O/val_table_ensemble4.json" --tag e4 > "$O/ensemble4.log" 2>&1 \
  || fail "3단계 앙상블 재채점" "$O/ensemble4.log"
$PY e4_post.py >> "$O/ensemble4.log" 2>&1 || fail "3단계 모델 빼기 비교" "$O/ensemble4.log"
log "완료" "3단계 → val_table_ensemble4.json. $(grep -E '^val 최고:' "$O/ensemble4.log" | tail -1). $(grep -E '^모델 빼기 요약:' "$O/ensemble4.log" | tail -1)"

$PY final_test.py select > "$O/final_test.log" 2>&1 || fail "4단계 최종 선택" "$O/final_test.log"
log "시작" "4단계 test 1,000장 1회 채점 (최종 조합 + 비교용 4개) (final_test.log)"
$PY final_test.py run >> "$O/final_test.log" 2>&1 || fail "4단계 test 채점" "$O/final_test.log"
log "끝" "마지막 실험 1~4단계 모두 완료"
