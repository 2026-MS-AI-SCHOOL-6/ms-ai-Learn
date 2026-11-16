#!/usr/bin/env bash
# 스모크 테스트: hairseg_light.yaml + (10스텝마다 저장, 지금+MIN분에 자동 종료). 출력은 outputs/smoke[_rank8]
# 사용: bash run_smoke.sh [MIN=4] [RANK=16]
set -euo pipefail
MIN=${1:-4}; RANK=${2:-16}
REPO=/home/azureuser/workspace/SAM3_LoRA
OUT=/home/azureuser/workspace/outputs/smoke$([ "$RANK" = 16 ] || echo "_rank$RANK")
source /anaconda/etc/profile.d/conda.sh && conda activate ML
STOP=$(TZ=Asia/Seoul date -d "+$MIN min" +%Y-%m-%dT%H:%M:%S+09:00)
python - "$REPO/configs/hairseg_light.yaml" "$REPO/configs/smoke.yaml" "$OUT" "$STOP" "$RANK" <<'EOF'
import sys, yaml
src, dst, out, stop, rank = sys.argv[1:]
c = yaml.safe_load(open(src))
c["training"].update(save_every_steps=10, stop_at=stop, logging_steps=5)
c["lora"].update(rank=int(rank), alpha=2 * int(rank))
c["output"]["output_dir"] = out
yaml.safe_dump(c, open(dst, "w"), allow_unicode=True, sort_keys=False)
print("smoke config:", dst, "stop_at", stop, "rank", rank, "out", out)
EOF
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$REPO"
python train_sam3_lora_native.py --config configs/smoke.yaml --device 0 2>&1 | tee "$OUT/train.log"
echo "exit ${PIPESTATUS[0]}" | tee -a "$OUT/train.log"
