# HairSeg 야간 자동 실험 요약 (2026-11-11)

작성: 2026-11-11T16:57:10.298596+00:00 · 위치: `/home/azureuser/workspace/hairseg_project/experiments/overnight_20261111`

모든 선택은 Validation 1,000장으로만 했고, Test 1,000장은 최종 선택한 파이프라인에 한 번만 사용했습니다. 평가는 공식 `eval_methods.py` (jf3-v1, 경계 ±3px), 전처리·분할은 기존과 동일합니다.

## 1. 실행 기록

| 단계 | 상태 | 시작 | 종료 | 분 | 비고 |
|---|---|---|---|---:|---|
| stage1 | ok | 13:48:50 | 14:04:37 | 15.8 |  |
| ft01_bw_a4_r3_lr3e-5 | ok | 14:04:37 | 14:38:40 | 34.0 | alpha=4.0 r=3 lr=3e-05 epochs<=10 patience=4 |
| ft02_cedice_lr3e-5 | ok | 14:38:40 | 15:12:27 | 33.8 | alpha=0.0 r=3 lr=3e-05 epochs<=8 patience=4 |
| ft03_bw_a10_r3_lr3e-5 | ok | 15:12:27 | 15:46:32 | 34.1 | alpha=10.0 r=3 lr=3e-05 epochs<=10 patience=4 |
| ft04_bw_a4_r3_lr6e-5 | ok | 15:46:32 | 16:20:33 | 34.0 | alpha=4.0 r=3 lr=6e-05 epochs<=10 patience=4 |
| ft05_bw_a4_r5_lr3e-05 | ok | 16:20:33 | 16:54:42 | 34.2 | alpha=4.0 r=5 lr=3e-05 epochs<=10 patience=4 |
| final | ok | 16:54:42 | 16:57:00 | 2.3 |  |
| report | ok | 16:57:00 | 16:57:03 | 0.0 |  |
| backup | ok | 16:57:03 | 16:57:07 | 0.0 |  |
| report_after_backup | running | 16:57:07 |  | 0.0 |  |

총 경과: 3.14시간 (한도 8시간). 종료 사유: completed plan

## 2. 1단계: 추가 학습 없는 개선 (Validation)

기준 U-Net++ Validation J&F 0.8489, DeepLabV3+ 0.8409.

| 단계 | 설정 | J | F | J&F | Δ vs U-Net++ | GPU ms/장 | 후처리 ms/장 | forward 수 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | `upp` | 0.9168 | 0.7810 | 0.8489 | -0.0000 | 16.28 | 0.0 | 1 |
| baseline | `dl` | 0.9143 | 0.7674 | 0.8409 | -0.0080 | 8.54 | 0.0 | 1 |
| tta/ensemble | `upp+flipTTA` | 0.9186 | 0.7854 | 0.8520 | +0.0031 | 32.51 | 0.0 | 2 |
| tta/ensemble | `uppx0.7+dlx0.3+flipTTA` | 0.9197 | 0.7868 | 0.8533 | +0.0044 | 48.75 | 0.0 | 4 |
| threshold | `uppx0.7+dlx0.3+flipTTA+thr0.55` | 0.9201 | 0.7881 | 0.8541 | +0.0053 | 48.75 | 0.0 | 4 |
| postprocess | `uppx0.7+dlx0.3+flipTTA+thr0.55+fill<200` | 0.9202 | 0.7886 | 0.8544 | +0.0055 | 48.75 | 0.78 | 4 |

선택: **`uppx0.7+dlx0.3+flipTTA+thr0.55`** — 공식 evaluate() Validation J 0.9201 · F 0.7881 · J&F 0.8541 (U-Net++ 대비 +0.0053). 각 단계는 Validation J&F가 0.0003이상 오를 때만 채택. 전체 33개 설정, 전체 표: `stage1/results.csv`.

## 3. 2단계: U-Net++ Fine-tuning (Validation)

| 실험 | Loss | α | lr | Epoch(실행/계획) | 최고 Epoch | Val J | Val F | Val J&F | Δ vs U-Net++ | 학습+검증 시간 | 종료 사유 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| ft01_bw_a4_r3_lr3e-5 | boundary_weighted_ce_dice | 4.0 | 3e-05 | 4/10 | 2 | 0.9145 | 0.7799 | 0.8472 | -0.0017 | 34분 | early_stopping |
| ft02_cedice_lr3e-5 | ce_dice | 0.0 | 3e-05 | 4/8 | 2 | 0.9157 | 0.7811 | 0.8484 | -0.0004 | 33분 | early_stopping |
| ft03_bw_a10_r3_lr3e-5 | boundary_weighted_ce_dice | 10.0 | 3e-05 | 4/10 | 4 | 0.9141 | 0.7773 | 0.8457 | -0.0031 | 34분 | early_stopping |
| ft04_bw_a4_r3_lr6e-5 | boundary_weighted_ce_dice | 4.0 | 6e-05 | 4/10 | 2 | 0.9116 | 0.7724 | 0.8420 | -0.0069 | 34분 | early_stopping |
| ft05_bw_a4_r5_lr3e-05 | boundary_weighted_ce_dice | 4.0 | 3e-05 | 4/10 | 2 | 0.9149 | 0.7809 | 0.8479 | -0.0009 | 34분 | early_stopping |

모든 실험은 기존 `runs/unetplusplus_full_20261111/checkpoints/best.pt`(Epoch 28)에서 시작, BN 통계 고정, batch 4, fp16, seed 2026, 증강은 기존 결정론적 계획의 Epoch 31~. best.pt는 시작 모델의 Validation J&F를 넘을 때만 저장.

<details><summary>ft01_bw_a4_r3_lr3e-5 epoch log</summary>

| epoch | lr | train loss | val J | val F | val J&F |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.00e-05 | 0.1591 | 0.9148 | 0.7753 | 0.8451 |
| 2 | 2.93e-05 | 0.1582 | 0.9145 | 0.7799 | 0.8472 |
| 3 | 2.72e-05 | 0.1562 | 0.9100 | 0.7679 | 0.8389 |
| 4 | 2.39e-05 | 0.1541 | 0.9139 | 0.7775 | 0.8457 |

</details>

<details><summary>ft02_cedice_lr3e-5 epoch log</summary>

| epoch | lr | train loss | val J | val F | val J&F |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.00e-05 | 0.0797 | 0.9145 | 0.7739 | 0.8442 |
| 2 | 2.89e-05 | 0.0792 | 0.9157 | 0.7811 | 0.8484 |
| 3 | 2.57e-05 | 0.0775 | 0.9121 | 0.7693 | 0.8407 |
| 4 | 2.09e-05 | 0.0761 | 0.9150 | 0.7782 | 0.8466 |

</details>

<details><summary>ft03_bw_a10_r3_lr3e-5 epoch log</summary>

| epoch | lr | train loss | val J | val F | val J&F |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.00e-05 | 0.2320 | 0.9139 | 0.7722 | 0.8430 |
| 2 | 2.93e-05 | 0.2300 | 0.9141 | 0.7760 | 0.8451 |
| 3 | 2.72e-05 | 0.2273 | 0.9090 | 0.7617 | 0.8353 |
| 4 | 2.39e-05 | 0.2245 | 0.9141 | 0.7773 | 0.8457 |

</details>

<details><summary>ft04_bw_a4_r3_lr6e-5 epoch log</summary>

| epoch | lr | train loss | val J | val F | val J&F |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.00e-05 | 0.1684 | 0.9089 | 0.7605 | 0.8347 |
| 2 | 5.86e-05 | 0.1686 | 0.9116 | 0.7724 | 0.8420 |
| 3 | 5.44e-05 | 0.1654 | 0.9071 | 0.7575 | 0.8323 |
| 4 | 4.79e-05 | 0.1618 | 0.9106 | 0.7694 | 0.8400 |

</details>

<details><summary>ft05_bw_a4_r5_lr3e-05 epoch log</summary>

| epoch | lr | train loss | val J | val F | val J&F |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.00e-05 | 0.1604 | 0.9151 | 0.7760 | 0.8456 |
| 2 | 2.93e-05 | 0.1594 | 0.9149 | 0.7809 | 0.8479 |
| 3 | 2.72e-05 | 0.1571 | 0.9107 | 0.7685 | 0.8396 |
| 4 | 2.39e-05 | 0.1548 | 0.9147 | 0.7793 | 0.8470 |

</details>

## 4. 최종 선택 (Validation 기준)

| 후보 | 설정 | Validation J&F |
|---|---|---:|
| stage1 | `uppx0.7+dlx0.3+flipTTA+thr0.55` | 0.8541 |

선택: **stage1 · `uppx0.7+dlx0.3+flipTTA+thr0.55`** (Validation J&F 0.8541)

## 5. 최종 Test 결과 (1회 평가)

| 모델 | J | F | J&F |
|---|---:|---:|---:|
| DeepLabV3+ (기존) | 0.9152 | 0.7826 | 0.8489 |
| U-Net++ (기존) | 0.9174 | 0.7946 | 0.8560 |
| **선택 파이프라인** | **0.9212** | **0.8026** | **0.8619** |

- U-Net++ 대비: J +0.0038 (95% CI +0.0025~+0.0053), F +0.0080 (95% CI +0.0060~+0.0099), J&F +0.0059 (95% CI +0.0044~+0.0074); 이미지 630장 개선 / 370장 악화
- DeepLabV3+ 대비: J +0.0060 (95% CI +0.0048~+0.0072), F +0.0200 (95% CI +0.0176~+0.0224), J&F +0.0130 (95% CI +0.0114~+0.0146); 이미지 749장 개선 / 251장 악화

목표 J&F 0.9: **미달** (격차 +0.0381; J&F ≥ 0.9 이미지 비율 39.2%)

신뢰구간은 같은 1,000장 이미지 쌍 bootstrap(10,000회)으로, 학습 seed의 무작위성은 반영하지 않습니다.

그룹별 J&F 변화 (U-Net++ 대비):

| 그룹 | N | Δ J&F |
|---|---:|---:|
| celebamask-hq | 700 | +0.0044 |
| hard | 300 | +0.0041 |
| lapa | 300 | +0.0094 |
| normal | 700 | +0.0067 |
| tag:bangs | 94 | +0.0045 |
| tag:beard | 62 | +0.0039 |
| tag:eyeglasses | 51 | +0.0020 |
| tag:receding_bald | 108 | +0.0034 |
| tag:side_face | 82 | +0.0048 |

개선·악화 사례 이미지: `final/cases/` (빨강=과검출, 노랑=미검출, 흰색=정답 일치). 이미지별 비교: `final/per_image_comparison.csv`.

## 6. 실패·중단 실험

- report_after_backup: running 
- ft01_bw_a4_r3_lr3e-5: early_stopping Validation 개선 없음
- ft02_cedice_lr3e-5: early_stopping Validation 개선 없음
- ft03_bw_a10_r3_lr3e-5: early_stopping Validation 개선 없음
- ft04_bw_a4_r3_lr6e-5: early_stopping Validation 개선 없음
- ft05_bw_a4_r5_lr3e-05: early_stopping Validation 개선 없음

## 7. 파일 위치

- 실험 폴더: `/home/azureuser/workspace/hairseg_project/experiments/overnight_20261111` (code/, stage1/, stage2/<실험>/{config.json, epochs.csv, events.jsonl, checkpoints/best.pt, validation/}, final/, logs/)
- 백업 폴더: `/home/azureuser/hairseg_overnight_backup_20261111`
- 압축 파일: `/home/azureuser/hairseg_overnight_backup_20261111.tar.gz` (4,404,739 bytes, SHA256 `e04862e7885e2a16013b71b869be37739828c70d4b895449a231b6b4c748e33e`)

## 8. 다음 단계 제안

- seed 3개 이상 반복으로 Fine-tuning 효과가 학습 무작위성보다 큰지 확인
- 경계 중심 손실 외에 더 큰 인코더(ResNet50/ConvNeXt)·고해상도 입력 실험
- 실패 사례(모자·어두운 배경·손) 보강 데이터, 주석 경계 품질 점검
- 최종 파이프라인의 추론 비용(forward 수)과 정확도 트레이드오프 정리
