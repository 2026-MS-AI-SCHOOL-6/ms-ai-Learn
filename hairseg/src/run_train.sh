#!/usr/bin/env bash
# 본 학습: hairseg_light.yaml (200스텝마다 저장, 16:00 KST 자동 종료). 세션이 끊겨도 계속되도록 nohup + setsid
# 사용: bash run_train.sh [RANK=16]
set -euo pipefail
RANK=${1:-16}
REPO=/home/azureuser/workspace/SAM3_LoRA
OUT=/home/azureuser/workspace/outputs
CFG=configs/hairseg_light.yaml
cd "$REPO"
if [ "$RANK" != 16 ]; then
  /anaconda/envs/ML/bin/python - <<EOF
import yaml
c = yaml.safe_load(open("configs/hairseg_light.yaml"))
c["lora"].update(rank=$RANK, alpha=2 * $RANK)
yaml.safe_dump(c, open("configs/hairseg_light_rank$RANK.yaml", "w"), allow_unicode=True, sort_keys=False)
EOF
  CFG=configs/hairseg_light_rank$RANK.yaml
fi
nohup setsid /anaconda/envs/ML/bin/python train_sam3_lora_native.py --config "$CFG" --device 0 > "$OUT/train.log" 2>&1 < /dev/null &
echo "PID $! · config $CFG · log $OUT/train.log"
