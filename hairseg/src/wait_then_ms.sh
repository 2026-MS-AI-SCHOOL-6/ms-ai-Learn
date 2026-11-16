#!/usr/bin/env bash
# 사용자 선택 (a): 1단계(run_unetpp3.sh)가 끝나길 기다렸다가, 정상 종료일 때만 2단계(run_ms.sh)를 띄운다.
# 정상 종료 = prob_cache/unetpp3에 val 1,000장 + meta.json. 아니면 2단계를 시작하지 않고 기록만 남긴다.
set -u
O=/home/azureuser/workspace/outputs
log() { echo "| $(TZ=Asia/Seoul date +%H:%M) | $1 | $2 |" >> "$O/progress.md"; }
PID=${1:?학습 PID}
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
N=$(ls "$O/prob_cache/unetpp3" 2>/dev/null | grep -c '\.npz$')
if [ "$N" = 1000 ] && [ -f "$O/prob_cache/unetpp3/meta.json" ]; then
  cd /home/azureuser/workspace/hairseg_tools && bash run_ms.sh > "$O/ms_run.log" 2>&1
else
  log "중단" "1단계가 정상 종료되지 않음 (3클래스 확률 지도 ${N}/1000장) → 2단계 시작 안 함, 사용자 확인 대기"
fi
