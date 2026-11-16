#!/usr/bin/env bash
# 1단계 본 학습: U-Net++ 3클래스 학습 → best.pt로 val 확률 지도. nohup setsid로 띄워 VS Code가 끊겨도 계속 돈다.
# 사용: nohup setsid bash run_unetpp3.sh > ../outputs/unetpp3_run.log 2>&1 &
# 실패하면 멈추고 progress.md에 에러 요약을 남긴다. 자동 재시작 없음.
set -u
cd /home/azureuser/workspace/hairseg_tools || exit 9
PY=/anaconda/envs/ML/bin/python
O=/home/azureuser/workspace/outputs
log() { echo "| $(TZ=Asia/Seoul date +%H:%M) | $1 | $2 |" >> "$O/progress.md"; }
fail() { log "실패" "$1. 에러 요약: $(grep -viE 'warn' "$2" | grep -E 'Error|error|Traceback|멈춤' | tail -3 | tr '\n|' '  ' | cut -c1-300) — 다음 단계로 넘어가지 않고 멈춤"; exit 1; }

log "시작" "1단계 U-Net++ 3클래스 본 학습 (20에폭, 배치 8, 500스텝마다 저장·val 채점) → outputs/unetpp3 (unetpp3_train.log)"
$PY unetpp3_train.py train --epochs 20 --bs 8 --save_every 500 > "$O/unetpp3_train.log" 2>&1 || fail "U-Net++ 3클래스 학습" "$O/unetpp3_train.log"
BEST=$(grep -E "^끝:" "$O/unetpp3_train.log" | tail -1)
STEP=$($PY -c "import torch;print(torch.load('$O/unetpp3/best.pt',map_location='cpu',weights_only=False)['step'])")
log "완료" "U-Net++ 3클래스 학습 끝: ${BEST} (best = step ${STEP}, 임계값 0.5·TTA 없음)"
$PY unetpp3_train.py infer --ckpt "$O/unetpp3/best.pt" > "$O/unetpp3_infer.log" 2>&1 || fail "U-Net++ 3클래스 val 확률 지도 생성" "$O/unetpp3_infer.log"
log "완료" "U-Net++ 3클래스 val 확률 지도(원본+반전) → prob_cache/unetpp3 (step ${STEP})"
