#!/usr/bin/env bash
# run2 감시: 16:00 KST 중간 채점(학습과 동시) → 학습 종료 후 최종 채점. 2026-11-11 사용자 지시
#  - 중간 채점만 죽으면(학습 생존): 학습은 그대로 두고 중간 채점을 학습 종료 뒤로 미룸
#  - 학습이 죽으면: 재시작하지 않고 기록만 남기고 멈춤 (사용자 확인 대기)
# 사용: nohup setsid bash watch_eval.sh <학습 PID> &
set -u
PID=$1
WS=/home/azureuser/workspace; O=$WS/outputs; T=$WS/hairseg_tools
PY=/anaconda/envs/ML/bin/python
LOG=$O/watch_eval.log
STOP16=$(TZ=Asia/Seoul date -d "2026-11-11 16:00" +%s)

log() { local m="$(TZ=Asia/Seoul date +%H:%M) $*"; echo "$m" >> "$LOG"; echo "| $(TZ=Asia/Seoul date +%H:%M) | watch | $* |" >> "$O/progress.md"; }
alive() { kill -0 "$PID" 2>/dev/null; }
train_ok() { grep -q "Training complete" "$O/train.log"; }
last_step() { grep '"loss"' "$O/step_log.jsonl" | tail -1 | sed -E 's/.*"step": ([0-9]+).*/\1/'; }

run_eval() {  # tag ckpt table
  local tag=$1 ckpt=$2 table=$3
  cd "$T" || return 9
  $PY eval_val.py infer --name "lora_$tag" --lora "$ckpt" --flip > "$O/eval_$tag.log" 2>&1 || return $?
  $PY eval_val.py score --runs zeroshot "lora_$tag" --table "$table" >> "$O/eval_$tag.log" 2>&1 || return $?
  return 0
}

log "감시 시작 (학습 PID $PID)"
deferred=0

# 1) 16:00 KST까지 대기 (그 전에 학습이 끝나면 건너뜀)
while alive && [ "$(date +%s)" -lt "$STOP16" ]; do sleep 30; done
if alive; then
  cp "$O/lora_latest.pt" "$O/lora_at_1600.pt"
  log "16:00 중간 채점 시작: lora_at_1600.pt = 최근 저장본 (학습 step $(last_step) 시점, 저장은 200 단위)"
  if run_eval 1600 "$O/lora_at_1600.pt" "$O/val_table_1600.json"; then
    log "중간 표 완료 → val_table_1600.json (학습 step $(last_step))"
  elif alive; then
    log "중간 채점 실패 (eval_1600.log 참고, OOM 여부 확인). 학습은 살아 있음 → 중간 채점을 학습 종료 뒤로 미룸"
    deferred=1
    rm -rf "$O/prob_cache/lora_1600"      # 중간에 끊긴 캐시 파일이 깨졌을 수 있어 처음부터 다시
  else
    log "**학습 프로세스가 중간 채점 도중 종료됨** (train.log 확인). 재시작하지 않고 멈춤 — 사용자 확인 대기"
    exit 1
  fi
fi

# 2) 학습 종료 대기
while alive; do sleep 30; done
if ! train_ok; then
  log "**학습이 정상 완료되지 않고 종료됨** (마지막 step $(last_step), train.log 확인). 재시작하지 않고 멈춤 — 사용자 확인 대기"
  exit 1
fi
log "학습 정상 완료 (마지막 step $(last_step))"

if [ "$deferred" = 1 ]; then
  log "미뤘던 중간 채점 시작 (lora_at_1600.pt)"
  if run_eval 1600 "$O/lora_at_1600.pt" "$O/val_table_1600.json"; then log "중간 표 완료 → val_table_1600.json"; else log "**미뤘던 중간 채점도 실패** (eval_1600.log)"; fi
fi

cp "$O/lora_latest.pt" "$O/lora_final.pt"
log "최종 채점 시작: lora_final.pt (step $(last_step))"
if run_eval final "$O/lora_final.pt" "$O/val_table_final.json"; then
  (cd "$T" && $PY eval_val.py overlay --run lora_final --n 5 >> "$O/eval_final.log" 2>&1)
  log "최종 표 완료 → val_table_final.json, 겹침 이미지 5장 저장"
else
  log "**최종 채점 실패** (eval_final.log)"
  exit 1
fi
log "감시 종료"
