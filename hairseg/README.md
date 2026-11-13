# hairseg — 얼굴 사진 머리카락 분할

얼굴 사진에서 머리카락 영역과 경계를 픽셀 단위로 분리하는 모델을 만든 실험입니다.
SegFormer-B2를 미세조정해 **test J&F 0.864 (SAM3 제로샷 0.777 대비 +0.087), 장당 31 ms**를 얻었습니다.

## 과제와 평가

- **데이터**: 팀 데이터셋 hairseg-v1-10k (CelebAMask-HQ·LaPa 기반, 512×512)
  공식 분할 train 8,000 / val 1,000 / test 1,000을 그대로 사용
- **라벨**: 0 배경 · 1 얼굴 · 2 머리카락 · 255 무시(사진 밖 채움 영역, 손실·점수에서 제외)
- **지표**: J&F = (J + F) / 2
  - J: 머리카락 영역 IoU
  - F: 경계 F1 (정답 경계 ±3 px 안에 들어온 비율)
- **실험 원칙**
  - 채택 여부는 val로만 결정하고, test는 판정을 파일로 고정한 뒤 마지막에 한 번만 채점
  - 채택 규칙: 앞 단계 대비 val J&F +0.01 이상 & 같은 사진끼리 비교한 차이가 통계적으로 유의 & 장당 500 ms 이하 (T4 GPU)

## 실험 요약

### 1일차 (11/11): 기준 모델 + 후처리

| 구성 | val J&F | test J&F | 장당 시간 | 채택 |
|---|---|---|---|---|
| SAM3 (기준선, 제로샷) | – | 0.777 | – | – |
| **SegFormer-B2 단독** | **0.856** | **0.864** | **31 ms** | **O (최종)** |
| B2 + TTA (좌우 뒤집기 × 3 스케일) | 0.859 | 0.867 | 121 ms | X |
| B2 + Guided Filter | 0.855 | 0.863 | 31 ms | X |
| B2 + TTA + Guided Filter | 0.858 | 0.866 | 123 ms | X |
| B2 + TTA + CascadePSP (fast) | 0.843 | 0.853 | 1,638 ms | X |
| B2 + TTA + CascadePSP (full) | 0.831 | 0.841 | 1,984 ms | X |

- 학습: AdamW (인코더 6e-5 / 디코더 6e-4), 30 epoch, warmup 1 epoch + 선형 감소, 손실 = CE + 0.5 × Dice(머리카락), 혼합 정밀도
- 후처리는 모두 +0.01 기준에 못 미쳤습니다.
- CascadePSP는 사진의 명암 경계에 더 붙지만, 정답 라벨이 머리 윤곽을 매끈하게 그려 F에서 점수를 잃었습니다 ([boundary_alignment.md](results/eval/boundary_alignment.md)).

### 2일차 (11/12): 모델 자체 개선 시도

| 실험 | 바꾼 것 | val J&F (B2 대비) | test J&F | 결과 |
|---|---|---|---|---|
| A. 경계 가중 CE | 경계 ±3 px 띠의 CE 가중치 5배 | 0.859 (+0.003, 유의) | 0.866 | 탈락 (+0.01 미달) |
| B3 백본 | SegFormer-B2 → B3 | 0.857 (+0.001, 차이 없음) | 0.863 | 탈락 (44 ms) |
| 증강 강화 | 회전·색·블러·JPEG·가림 추가 | 0.854 (−0.002) | 0.862 | 탈락 |
| 앙상블 B2+A+B3 | 세 모델 확률 평균 | 0.862 (+0.006, 유의) | 0.869 | 탈락 (98 ms) |

- **진단**: val 점수는 epoch 20 근처에서 평탄해집니다. 학습 사진 J&F는 0.894인데 val은 0.856으로, 학습과 val 사이 간격(일반화 간격)이 한계의 원인으로 보입니다 ([learning_curves.png](results/analysis/learning_curves.png)).
- 증강 강화로 이 간격은 0.037에서 0.016으로 줄었지만 val 점수는 오르지 않았습니다.
- **결론**: 최종 모델은 B2 단독입니다. 더 올리려면 모델이나 후처리보다 데이터를 늘리는 쪽이 필요합니다.

## 폴더 구조

```
hairseg/
├── code/
└── results/
```

### code/

| 파일 | 설명 |
|---|---|
| `train.py` | SegFormer 학습. `--arch b2/b3`, `--bw`·`--band`(경계 가중 CE), `--aug strong`(증강 강화) 옵션 |
| `common.py` | 공통 모듈: 데이터 로더, 증강, 모델 생성, 추론(TTA), Guided Filter 직접 구현 |
| `evaluate.py` | val/test 평가. val에서 Guided Filter 파라미터 탐색과 채택 판정 → `decisions.json`, test 채점 → `results.md` |
| `eval_methods.py` | 팀 공용 채점 모듈 (J&F 계산, 두 실행의 사진별 비교 `--compare`) |
| `analysis.py` | val 오류 분석: 경계 오차와 덩어리 오차 분리, 인코더 특징 k-means 군집, 하위 20장 |
| `vis.py` | 예측 마스크를 사진 위에 겹쳐 보기 (정답 경계 초록 / 예측 경계 빨강 / 오차 지도) |
| `methods_vis.py` | 후처리 6개 방법의 경계를 같은 사진에서 나란히 비교 |
| `train_b2_baseline.py`, `common_b2_baseline.py` | 2일차 수정 전 기준 B2 학습 코드 사본 (재현용) |
| `test.py` | GPU·CUDA·VRAM 환경 확인 |

### results/

| 경로 | 내용 |
|---|---|
| `train_logs/{b2,b2_bw,b3,b2_aug}/` | 실험별 학습 설정(`config.json`), step·epoch 로그(`log.jsonl`), 콘솔 출력(`train.out`) |
| `eval/results.md` | **1일차 최종 결과 표** |
| `eval/decisions.json` | val 채택 판정과 Guided Filter 파라미터 (test 전에 고정) |
| `eval/test_results.json` | 1일차 test 점수 |
| `eval/boundary_alignment.md` | 예측 경계가 사진 명암 경계에 얼마나 붙는지 분석 |
| `eval/{val,test}/<구성>_<시각>/` | 구성별 `summary.json`(평균 점수), `per_image.csv`(사진별 점수), `run_meta.json` |
| `eval/hairseg-flow.html` | 1일차 실험 흐름도 (브라우저로 열기) |
| `eval_bw/`, `eval_b3/` | 실험 A·B3의 val 점수와 B2 대비 비교(`compare_*.json`) |
| `eval_1112/decisions_1112.json`, `test_results_1112.json` | 2일차 val 판정과 test 점수 |
| `eval_1112/aug_result.json`, `mae.json` | 증강 강화 결과, 학습과 val의 MAE 간격 |
| `eval_1112/hairseg-day2.html` | 2일차 결과 페이지 (`build_day2.py`·`day2.tpl.html`·`make_svg.py`로 생성) |
| `analysis/` | 오류 분석 결과(`summary.json`, `per_image.csv`, `train_fit.json`), 학습곡선 그림 |
| `env_before.txt`, `env_after.txt` | 패키지 설치 전후 `pip freeze` |

## 포함하지 않은 것

- **모델 가중치**: 용량 때문에 제외 (B2 110 MB, B3 189 MB)
- **데이터셋과 예측 마스크**
- **얼굴이 담긴 시각화 그림**: CelebAMask-HQ는 비상업 연구용이라 재배포가 제한되어 제외

코드 안의 경로(`/home/azureuser/...`, `/mnt/hairseg-v1-10k`)는 실험한 Azure VM 기준입니다. 다른 환경에서 실행하려면 이 경로를 바꿔야 합니다.

## 환경

Azure ML 컴퓨트 인스턴스 (NVIDIA T4 16 GB), Python 3.12, PyTorch, Hugging Face Transformers (`nvidia/segformer-b2-finetuned-ade-512-512`)
