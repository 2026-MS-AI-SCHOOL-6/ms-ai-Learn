# HairSeg 최종 백업 (2026-11-12, Azure ML Compute Instance "eojin")

Hair Segmentation 프로젝트의 최고 모델 2개, 앙상블+TTA 추론 코드, 재현용 소스·환경, 학습/평가 기록, 보고서를 담은 백업입니다. 학습 데이터셋(`/mnt/hairseg-v1-10k`), swapfile, 캐시, 중복 체크포인트는 포함하지 않았습니다.

## 1. 모델과 성능 (공식 `eval_methods.py` jf3-v1, 경계 ±3 px, 각 1,000장)
| 모드 | 구성 | Val J&F | Test J&F | T4 지연(ms/장) |
|---|---|---:|---:|---:|
| `ensemble` (최고) | U-Net++×0.7 + DeepLabV3+×0.3 softmax 평균, 좌우 반전 TTA, p(hair) > 0.55 | 0.8541 | **0.8619** | 53.2 |
| `upp` | U-Net++ ResNet34, argmax | 0.8489 | 0.8560 | 16.9 |
| `dl` | DeepLabV3+ ResNet34, argmax | 0.8409 | 0.8489 | 9.8 |

목표 0.90에는 미달입니다(보고서 참고). 파이프라인 선택은 Validation만으로 했고 Test는 1회 평가했습니다.

## 2. 체크포인트
| 파일 | 원본 경로 (eojin) | Epoch | SHA-256 |
|---|---|---:|---|
| `checkpoints/unetplusplus_resnet34_best.pt` | `~/workspace/hairseg_project/runs/unetplusplus_full_20261111/checkpoints/best.pt` | 28 | `0cce311c26da50cce08e4ef589a0afb7c38755a150b3100b83134bc781933610` |
| `checkpoints/deeplabv3plus_resnet34_best.pt` | `~/workspace/hairseg_project/runs/deeplabv3plus_full_20261111/checkpoints/best.pt` | 30 | `b3f1fbb70210bb48e0413f0f2a7b1c9bef27fe5a19d6c9057cbbe12fe85195c8` |

- 형식: `torch.save` dict — `model`(state_dict), `optimizer`(AdamW 상태), `scheduler`, `amp_scaler`, `epoch`, `config`, `random_state`. 추론에는 `model`과 `config`만 씁니다. 학습 재개도 가능합니다.
- 로드에는 `weights_only=False`가 필요합니다(RNG 상태 포함). **신뢰한 이 파일에만** 사용하세요. 서비스용으로는 `torch.save(ck["model"], ...)`로 가중치만 따로 저장해 `weights_only=True`로 읽는 것을 권장합니다.
- 구조: `segmentation_models_pytorch` 0.6.0, encoder `resnet34`, classes 3 (0 배경 / 1 얼굴 / 2 머리카락), `encoder_weights=None`으로 만든 뒤 state_dict 로드.

## 3. 추론 실행
```bash
cd hairseg_final_backup_20261112
python -m venv .venv && source .venv/bin/activate
pip install -r deploy/requirements-inference.txt      # Mac(Apple Silicon)은 CPU용 torch 휠
python deploy/hairseg_inference.py --images face1.jpg face2.jpg --out masks/ --mode ensemble --device cpu
```
파이썬에서:
```python
from deploy.hairseg_inference import HairSegPipeline, crop_to_head, paste_back   # 또는 sys.path에 deploy/ 추가
pipe = HairSegPipeline("ensemble")          # "upp" 단일 모델이 약 3배 빠름
crop, info = crop_to_head(photo_rgb, head_box)  # head_box = 머리카락+얼굴 영역 (외부 얼굴/머리 검출기 필요)
mask512 = pipe([crop])[0]                   # bool 512x512, True = 머리카락
mask_full = paste_back(mask512, info, photo_rgb.shape[:2])
```
- 이 백업을 만들 때 CPU에서 Test 2장으로 확인했습니다. 저장된 최종 파이프라인 GPU 마스크와 비교해 각각 4 px, 1 px만 달랐습니다(fp32 CPU vs fp16 GPU 수치 차이).
- 설정값: `deploy/pipeline_config.json`. 원래 실험 코드: `code/hairseg_project/`, `results/experiments/overnight_20261111/code/common.py` (`Pipeline` 클래스).

## 4. MIRO 연동 시 필요한 사항 (확인 필요 항목 포함)
1. **입력 규칙**: 모델은 "머리(머리카락+얼굴) 중심, 긴 변 1.2배 정사각형, 회색(128) 패딩, 512 px로 축소"된 얼굴 1개 사진으로만 학습·평가되었습니다. 원본 사진을 그대로 넣으면 성능은 측정된 적이 없습니다. → **얼굴/머리 검출 단계가 별도로 필요**합니다(이 백업에는 검출기 없음). `crop_to_head`/`paste_back`이 크롭·역변환을 제공합니다.
2. **업스케일**: 데이터셋은 확대된 사진(머리가 작은 사진)을 제외했습니다. 머리가 426 px보다 작은 사진은 측정 범위 밖입니다(`info["upscaled"]`로 확인 가능).
3. **지연·비용**: T4 GPU 기준 ensemble 53 ms/장, upp 17 ms/장. CPU 지연은 측정하지 않았습니다. 서비스 지연 한도에 따라 모드를 선택하세요.
4. **알려진 실패 유형**: 모자를 머리카락으로 인식, 배경과 비슷한 색의 머리, 잔머리 누락(ensemble은 가는 가닥 재현율이 더 낮음), 아주 짧은 머리. 자세한 내용은 `reports/hairseg_comprehensive_20261112/REPORT.md` F절.
5. **라이선스**: 학습 데이터(CelebAMask-HQ, LaPa)는 비상업 연구용입니다. 상용 서비스에 이 가중치를 쓸 수 있는지 반드시 확인하세요.
6. **보안**: 체크포인트는 pickle을 포함하므로 신뢰한 경로에서만 로드하세요.

## 5. 폴더 구성
| 폴더 | 내용 |
|---|---|
| `checkpoints/` | 최고 모델 2개 |
| `deploy/` | `hairseg_inference.py`(독립 추론 코드), `pipeline_config.json`, `requirements-inference.txt` |
| `code/hairseg_project/` | 학습·평가·데이터·증강·Loss·모델 생성 소스 전체, `training_config.json`, `vendor/`(smp 0.6.0) |
| `code/eval_methods.py` | 팀 공용 공식 채점 (MODULE 2.0.0, METRIC jf3-v1) — `code/hairseg_project/../eval_methods.py` 경로 관계 유지 |
| `code/vendor/` | `deploy/`용 smp 0.6.0 사본 |
| `results/runs/` | 30 Epoch 학습 로그(config, epochs.csv, events.jsonl, Epoch별 Val 요약·시각화, console log) |
| `results/final_eval/` | Val/Test 평가 summary·provenance·per_image.csv·Test 예측 마스크, SAM3 Zero-shot |
| `results/experiments/overnight_20261111/` | 야간 실험(앙상블/TTA 탐색, Fine-tuning 5회, 최종 선택·Test 1회) 코드·로그·결과 |
| `results/experiments/finetune_stable_20261112/` | 안정적 Fine-tuning 실험 A, 수렴 진단, 데이터 진단 |
| `results/eval_smoke/`, `results/smoke_runs/` | 사전 점검 기록 |
| `reports/hairseg_comprehensive_20261112/` | 종합 기술 보고서 (`index.html`, `REPORT.md`, `NEXT_EXPERIMENTS.md`) |
| `reports/hairseg_report_20261111_original/` | 2026-11-11 첫 보고서 (`index.html`) |
| `environment/` | pip freeze, conda env, Python 버전, GPU·시스템 정보, SAM3 commit |
| `SHA256SUMS` | 모든 파일의 SHA-256 (`shasum -a 256 -c SHA256SUMS`) |
| `EXCLUDED.md` | 제외한 파일과 이유 |

## 6. 학습 환경 (재현)
Azure ML Compute Instance, Tesla T4 16 GB, Ubuntu 22.04, Python 3.12.16, torch 2.10.0+cu128, smp 0.6.0, timm 1.0.31. 데이터: `hairseg-v1-10k`(512×512, Train 8,000 / Val 1,000 / Test 1,000), 이 백업에는 없음 — 2026-11-11 백업 `~/hairseg_backup_20261111/dataset/`(VM)에 있습니다.
학습 명령: `python train.py --model {unetplusplus,deeplabv3plus} --confirm-full-training` (설정 `training_config.json`: 30 Epoch, batch 4, AdamW 1e-4, cosine, CE+Dice, fp16, seed 2026).
