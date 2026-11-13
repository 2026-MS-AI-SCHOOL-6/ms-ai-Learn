# hairseg · SegFormer-B5 머리카락 분할

얼굴 사진(512×512)에서 머리카락 영역을 픽셀 단위로 찾아 마스크로 만드는 모델의 코드입니다.

- 데이터: hairseg-v1-10k (train 8,000 · val 1,000 · test 1,000)
- 라벨: 0 배경 · 1 얼굴 · 2 머리카락 · 255 무시

## 최종 결과 (test 1,000장)

| 모델 | J&F | J | F |
|---|---|---|---|
| SAM3 제로샷 (기준점) | 0.7770 | 0.8670 | 0.6880 |
| SegFormer-B5 (best 에폭) | 0.8668 | 0.9257 | 0.8078 |
| **SegFormer-B5 + 좌우 뒤집기 TTA (최종)** | **0.8686** | **0.9265** | **0.8107** |

- J: 영역 IoU, F: 경계 F1(±3px), J&F = (J+F)/2를 사진마다 계산해 평균
- 학습 설정: 출발 가중치 `nvidia/mit-b5`, 3클래스 CrossEntropy, AdamW lr 6e-5, bs 8, fp16, 20에폭 (Tesla T4 약 4.4시간)
- 설정은 모두 val로 골랐고, test는 마지막 채점에만 썼습니다.

## 전체 흐름

```
[최종 모델]
사진 ─▶ SegFormer-B5 (+좌우 뒤집기 TTA) ─▶ 머리카락 마스크
        train_segformer.py로 학습 · eval_test.py로 채점

[시도했으나 채택 안 함]
SegFormer+TTA 결과 ─▶ make_coarse.py ─▶ 거친 마스크 ─▶ refiner.py ─▶ 경계 보정
```

경계 리파이너는 val에서 +0.0006으로 효과가 거의 없어 최종 모델에는 넣지 않았습니다. 코드는 참고용으로 남겨 두었습니다.

## 파일 설명

### 📄 train_segformer.py · SegFormer 학습 (메인)
- **하는 일:** HuggingFace SegFormer-B5 사전학습 모델(`nvidia/mit-b5`)을 hairseg 데이터로 학습합니다.
- **모델:** 별도 클래스 없이 `SegformerForSemanticSegmentation.from_pretrained`로 생성합니다. 클래스는 0 배경, 1 얼굴, 2 머리카락입니다.
- **손실:** CrossEntropy를 쓰고, 라벨이 255인 픽셀은 무시합니다. `--boundary-lambda`를 주면 머리카락 경계 근처 픽셀에 가중치를 더 줍니다.
- **결과:** 매 에폭이 끝날 때 val 1,000장으로 J&F를 재고, 가장 좋은 에폭을 `runs/<이름>/best.pt`로 저장합니다.
- **주요 옵션:** `--init a|b`(출발 가중치), `--epochs`, `--lr`, `--resume`(저장된 가중치에서 이어서 학습), `--smoke`(20스텝만 돌려 보는 동작 확인용)

```bash
python train_segformer.py --init a --epochs 20 --name main-a-20ep
```

### 📄 eval_test.py · 테스트 채점
- **하는 일:** 학습한 SegFormer를 **test 1,000장**으로 채점합니다. 전체 점수와 함께 어려운 사진(tags 있음)과 일반 사진의 점수를 따로 냅니다.
- **결과:** `runs/test_eval/<이름>/` 아래에 `summary.json`(평균 점수)과 `per_image.csv`(사진별 점수)를 저장합니다.

```bash
python eval_test.py --ckpt runs/main-a-20ep/best.pt --name main-best              # 기본
python eval_test.py --ckpt runs/main-a-20ep/best.pt --tta --name main-best-tta    # + 좌우 뒤집기 TTA (최종 설정)
python eval_test.py --untrained --name baseline                                   # 학습 전 비교용
```

### 📄 make_coarse.py · 거친 마스크 생성 (리파이너 입력용)
- **하는 일:** 학습한 SegFormer(`best.pt`)에 좌우 뒤집기 TTA를 적용해 예측하고, 그 결과를 리파이너 입력으로 저장합니다.
- **결과:**
  - `coarse/<split>/prob/` : 머리카락 확률 이미지
  - `coarse/<split>/hard/` : 머리카락 0/255 마스크

```bash
python make_coarse.py --split train
python make_coarse.py --split val
```

### 📄 refiner.py · 경계 리파이너 모델 정의 + 학습 (미채택)
- **모델 (`Refiner` 클래스):** ResNet-34 인코더를 쓰는 U-Net입니다.
  - 입력: RGB와 거친 머리카락 확률, 합쳐서 4채널
  - 출력: 거친 마스크에 더할 수정량. 학습 전에는 수정량이 0이라 거친 마스크와 결과가 같습니다.
- **적용 범위:** 거친 마스크 경계에서 15px 안쪽만 리파이너 결과로 바꾸고, 나머지는 SegFormer 결과를 그대로 씁니다.
- **학습 데이터:** 경계를 중심으로 160×160 조각을 잘라 씁니다. 입력 마스크는 50%는 정답 마스크에 일부러 흠집을 낸 것이고, 50%는 실제 SegFormer 출력입니다.
- **결과:** `runs/<이름>/best.pt`

```bash
python refiner.py --epochs 20 --name refiner-v1    # make_coarse.py를 먼저 실행해야 함
```

## 실행 전 준비

1. **데이터:** `/mnt/hairseg-v1-10k`에 데이터셋과 `manifest.csv`가 있어야 합니다. 경로는 `train_segformer.py`의 `ROOT`에서 바꿀 수 있습니다.
2. **채점 코드:** 팀 공용 채점 코드 `eval_methods.py`(v2.0.0)를 `hairseg/`의 **상위 폴더**에 두세요. 이 파일은 저장소에 들어 있지 않습니다.
3. **파일 위치:** `eval_test.py`, `make_coarse.py`, `refiner.py`는 `train_segformer.py`를 import해서 데이터 로딩과 설정을 함께 씁니다. 네 파일을 같은 폴더에 두세요.
4. **환경:** `conda activate ML` (PyTorch, transformers, timm, opencv)

## 저장소에 없는 것

- 모델 가중치(`*.pt`): 별도 압축본 `hairseg_segformer-b5_20261112.tar.gz`
- 실험 기록(`runs/`), 진단·탐색 스크립트, 실험 노트
- 거친 마스크 캐시(`coarse*/`): `make_coarse.py`로 다시 만들 수 있습니다.
- 데이터셋 원본: 비상업 연구용이므로 팀 밖으로 반출하지 마세요.
