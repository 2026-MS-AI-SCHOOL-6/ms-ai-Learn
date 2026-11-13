#!/bin/bash
# Runs experiment A then B sequentially. B starts only if A finished normally (no OOM/NaN/env mismatch).
cd "$(dirname "$0")/.."
PY=/anaconda/envs/ML/bin/python
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv > logs/gpu_preflight.txt
date -u +%FT%TZ > logs/run_ab.started
$PY code/finetune_stable.py --name A_cedice_lr3.4e-6 --loss ce_dice --check-start > logs/A_cedice_lr3.4e-6.log 2>&1
rcA=$?
echo "A exit $rcA" >> logs/run_ab.log
if [ $rcA -ne 0 ]; then echo "B not started because A failed" >> logs/run_ab.log; exit 1; fi
$PY code/finetune_stable.py --name B_boundary_a4_r3_lr3.4e-6 --loss boundary --alpha 4 --radius 3 > logs/B_boundary_a4_r3_lr3.4e-6.log 2>&1
echo "B exit $?" >> logs/run_ab.log
date -u +%FT%TZ > logs/run_ab.finished
