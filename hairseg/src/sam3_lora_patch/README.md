# SAM3_LoRA 수정 내용

원본: https://github.com/Sompote/SAM3_LoRA commit `b0050de`. 저장소 전체 대신 우리가 바꾼 부분만 둔다.

| 파일 | 내용 |
|---|---|
| `sam3_lora.diff` | `train_sam3_lora_native.py`, `lora_layers.py` 수정분 (`git diff`) |
| `configs/hairseg_light.yaml` | 본 학습 설정 (rank 16, alpha 32, 배치 1, fp16, 200스텝마다 저장, 시드 42) |
| `configs/smoke.yaml` | 짧은 점검 실행 설정 |

`train_sam3_lora_native.py`에 추가한 것:
- 원래 코드가 읽지 않던 `mixed_precision`(fp16 autocast + GradScaler), `max_grad_norm` 클리핑
- `save_every_steps`마다 LoRA 가중치 저장, `stop_at` 시각 자동 종료, `max_steps`(점검용)

적용:

```bash
git clone https://github.com/Sompote/SAM3_LoRA && cd SAM3_LoRA
git checkout b0050de
git apply /path/to/sam3_lora.diff
cp /path/to/configs/*.yaml configs/
python train_sam3_lora_native.py --config configs/hairseg_light.yaml   # pip install -e . 없이 저장소 폴더 안에서
```

설정 안의 `data_dir`, `output_dir`는 실험한 VM의 경로라 바꿔서 쓴다.
