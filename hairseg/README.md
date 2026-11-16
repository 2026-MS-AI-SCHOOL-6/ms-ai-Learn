# hairseg — 얼굴 사진 머리카락 분할

얼굴 사진에서 머리카락 영역과 경계를 픽셀 단위로 분할한 실험 기록이다(2026-11-11 ~ 11-13).
SAM3+LoRA 미세조정, U-Net++(이진·3클래스) 학습, Sapiens2 제로샷, 정제기, 앙상블을 시험했다.
**모델 가중치와 데이터는 저장소에 없다.** 코드, 설정, 학습 기록, 점수, 보고서만 있다.

## 최종 결과

**최종 모델**: SAM3+LoRA(step 6000)+TTA 0.6 + U-Net++ 3클래스(step 19000)+멀티스케일 TTA 0.4, 임계값 0.45

| 세트 | J (영역 IoU) | F (경계 ±3px F1) | J&F |
|---|---|---|---|
| val 1,000장 (선택에 사용) | 0.9250 | 0.8004 | 0.8627 |
| **test 1,000장 (선택 고정 후 1회만 채점)** | 0.9271 | 0.8149 | **0.8710** |

test 비교 (같은 test 사진, 선택에 쓰지 않음):

| 방법 | test J&F |
|---|---|
| SAM3 제로샷 | 0.7775 |
| SAM3+LoRA(step 6000)+TTA | 0.8579 |
| U-Net++ 이진 + 멀티스케일 TTA | 0.8630 |
| U-Net++ 3클래스 + 멀티스케일 TTA | 0.8637 |
| **최종 앙상블** | **0.8710** |

- 주요 실험 10개 표: [reports/key_experiments_table.md](reports/key_experiments_table.md)
- 전체 실험 표(J, F, J&F, 앙상블 여부, 장당 시간): [reports/all_experiments_table.md](reports/all_experiments_table.md)
- 자세한 보고서: [reports/interim_report.md](reports/interim_report.md)

![전체 점수](reports/assets/figA_all_scores.png)

## 데이터와 채점

- 데이터: hairseg-v1-10k (train 8,000 / val 1,000 / test 1,000, 512×512, 인물 단위 분할). 출처 CelebAMask-HQ 70% · LaPa 30%
- 라벨: 0 배경 · 1 얼굴 · 2 머리카락 · 255 무시(사진 밖 회색 여백)
- 채점: `src/eval_methods.py` (팀 공용). J&F = (J + F) / 2를 사진마다 내서 평균. 두 방법 비교는 같은 사진끼리 부트스트랩(`em.compare`)
- **데이터, 정답 마스크, 예측 마스크, 얼굴이 나오는 그림은 올리지 않았다.** CelebAMask-HQ 이용 약관이 데이터셋과 파생 데이터의 배포를 막고 있고, 실제 인물 사진이기 때문이다

## 실험 환경

| 항목 | 값 |
|---|---|
| GPU | NVIDIA Tesla T4 16GB 1장 (bf16 미지원 → fp16 AMP 사용) |
| CPU / 메모리 | 4코어 / 약 27GB |
| OS | Linux (Azure VM) |
| Python | 3.12.16 (conda 환경 `ML`) |
| 주요 라이브러리 | PyTorch 2.10.0 (CUDA 12.8), timm 1.0.31, segmentation_models_pytorch 0.6.0, transformers 5.22.2 (Sapiens2 모델 사용에 필요), OpenCV, pycocotools |
| SAM3 코드 | [Sompote/SAM3_LoRA](https://github.com/Sompote/SAM3_LoRA) commit `b0050de`를 설치 없이(`pip install -e .` 없이) 저장소 폴더 안에서 실행. 수정 내용은 `src/sam3_lora_patch/` |
| 시드 | 42 (학습·샘플링) |

- 장당 추론 시간(예: 최종 모델 약 1.2초)과 학습 시간(U-Net++ 20에폭 약 3시간)은 모두 이 T4 기준이다

## 폴더 구조

```
hairseg/
├── README.md
├── src/                         # 실험에 쓴 코드 그대로 (수정 없음)
│   ├── eval_methods.py          # 팀 채점 코드
│   ├── to_coco.py               # 마스크 → COCO 형식 변환 (SAM3 학습용)
│   ├── diag_mem.py              # SAM3+LoRA 첫 스텝 메모리 부족(OOM) 원인 진단
│   ├── eval_val.py              # SAM3(+LoRA) 추론·채점, 다른 스크립트가 split_rows를 가져다 씀
│   ├── postproc_val.py          # 임계값·저장본 앙상블
│   ├── label_audit.py           # 라벨 품질 점검
│   ├── refiner.py               # 정제기 학습·평가
│   ├── sapiens_infer.py         # Sapiens2 제로샷 추론
│   ├── unetpp_train.py          # U-Net++ 이진 학습·추론
│   ├── unetpp3_train.py         # U-Net++ 3클래스 학습·추론
│   ├── ms_tta.py, choose_ms.py  # 멀티스케일 TTA
│   ├── ensemble_val.py, e4_post.py  # 앙상블 탐색, 모델 빼기 비교
│   ├── final_test.py            # 최종 선택 고정 → test 1회 채점
│   ├── run_*.sh, wait_then_ms.sh, watch_eval.sh  # 백그라운드 실행 묶음
│   └── sam3_lora_patch/         # Sompote/SAM3_LoRA 수정 내용 (diff + 설정)
├── experiments/                 # 모델별 학습 기록과 점수 (json / jsonl)
│   ├── 01_sam3_lora/            # step_log.jsonl(학습 손실), 저장본·임계값별 val 표
│   ├── 02_refiner/
│   ├── 03_sapiens2/
│   ├── 04_unetpp_binary/        # log.jsonl: 500스텝마다 손실·val J&F
│   ├── 05_unetpp_3class/
│   ├── 06_ensemble_and_test/    # 앙상블 표, final_choice.json(test 전 고정), test_table_final.json
│   └── 07_label_audit/
└── reports/                     # 보고서·용어집·진행 기록(progress.md)·종합표
    ├── assets/                  # 그래프 (사진 없음)
    └── scripts/                 # 그래프 만드는 코드
```

## 실행 순서 (재현할 때)

스크립트 안의 경로는 실험한 VM 기준 절대 경로다(`/home/azureuser/workspace`, 데이터 `/mnt/hairseg-v1-10k`). 다른 곳에서 돌리려면 각 파일 위쪽의 경로 상수를 바꾼다.

1. 환경: 위 "실험 환경" 표의 버전을 맞춘다
2. SAM3+LoRA
   - `Sompote/SAM3_LoRA`를 commit `b0050de`로 받고 `src/sam3_lora_patch/`를 적용 ([설명](src/sam3_lora_patch/README.md))
   - `python src/to_coco.py` → `python train_sam3_lora_native.py --config configs/hairseg_light.yaml` (저장소 폴더 안에서, 설치 없이)
   - `python src/eval_val.py infer --name lora_6000 --lora <outputs>/lora_step6000.pt --flip` → `score`
3. U-Net++: `python src/unetpp_train.py train` / `python src/unetpp3_train.py train` (각 20에폭, 약 3시간) → `infer`
4. Sapiens2: `python src/sapiens_infer.py`
5. 멀티스케일 TTA: `bash src/run_ms.sh`
6. 앙상블과 최종 test: `bash src/run_34.sh` (val 15조합 탐색 → 최종 선택 기록 → test 1회 채점)

## 주요 설정

| 모델 | 설정 |
|---|---|
| SAM3+LoRA | rank 16, alpha 32, dropout 0.1, q/k/v/out_proj (DETR 인코더·디코더, 마스크 디코더). 이미지 인코더 고정. LoRA 파라미터 101만 개. lr 1e-4 고정, 배치 1, fp16, 1에폭(8,000스텝), 200스텝마다 저장 → step 6000 선택 |
| U-Net++ 이진 / 3클래스 | ResNet-34 ImageNet 인코더. BCE+dice / CE+3클래스 dice(255 무시). AdamW 3e-4, warmup 300 + cosine, 배치 8, 20에폭, 시드 42 → step 19000 선택 |
| Sapiens2-0.4B | 제로샷. 768로 키워 1024×768로 채워 넣고, 29클래스 중 Hair(4번) 확률 사용 |
| 앙상블 | 확률 지도를 픽셀마다 가중 평균 → 임계값. 비율·임계값은 val에서 선택, val을 반으로 나눈 추정으로 과적합 확인 |
