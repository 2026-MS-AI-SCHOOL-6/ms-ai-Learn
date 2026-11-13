#!/usr/bin/env bash
# F1-HR 재학습 (2026-11-12). 끊기면 이 스크립트를 그대로 다시 실행 → resume.pt가 있으면 이어 학습, 끝난 단계는 건너뜀
set -euo pipefail
cd /home/azureuser/workspace/hairseg
source /anaconda/etc/profile.d/conda.sh && conda activate ML
N=sapiens_f1hr_r2
R=../runs
LOG=$R/$N.out
ARGS="--name $N --size 1024,768 --bs 8 --steps 5000 --warmup 200 --val-every 1000"
if ! grep -q '"event": "done"' $R/$N/log.jsonl 2>/dev/null; then
  if [ -f $R/$N/resume.pt ]; then python train_sapiens_head.py $ARGS --resume >> $LOG 2>&1
  else python train_sapiens_head.py $ARGS >> $LOG 2>&1; fi
fi
[ -f $R/${N}_best_tta/.done ] || { rm -rf $R/${N}_best_tta; python infer_sapiens.py --name ${N}_best_tta --head-ckpt $R/$N/best.pt --tta >> $LOG 2>&1 && touch $R/${N}_best_tta/.done; }
python analyze_errors.py --pred $R/${N}_best_tta/masks --out $R/analysis_${N}_tta >> $LOG 2>&1
echo F1HR_R2_DONE > $R/f1hr_r2_done.flag
