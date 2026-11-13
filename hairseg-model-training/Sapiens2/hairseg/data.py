"""학습용 Dataset. 증강은 사진·마스크에 같은 변환을 함께 적용한다 (마스크는 nearest, 빈 곳은 255).

증강 (기본값, 50스텝 점검 이후 바꿀 수 있음)
  - 좌우 반전 p=0.5 (우리 3클래스엔 좌/우 구분이 없어 라벨을 바꿀 필요 없음)
  - 크기 0.75~1.25배 · 회전 ±15° · 이동 ±5% (한 번의 affine으로)
  - 색: 밝기·대비·채도 ±20% (사진에만, 위치를 바꾸지 않는 변환)
"""
import random

import cv2
import numpy as np
from torch.utils.data import Dataset

from common import IGNORE, PAD_RGB, check_mask, items, preprocess, read_image, read_mask


def joint_affine(img, m, scale, angle, tx, ty, flip):
    h, w = m.shape
    A = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    A[0, 2] += tx * w
    A[1, 2] += ty * h
    if flip:   # 좌우 반전을 같은 행렬에 합침: x → w-1-x
        F = np.array([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]], np.float64)
        A = (np.vstack([A, [0, 0, 1]]) @ F)[:2]
    img2 = cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=PAD_RGB)
    m2 = cv2.warpAffine(m, A, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
    return img2, m2


def color_jitter(img, rng, s=0.2):
    x = img.astype(np.float32)
    x = x * rng.uniform(1 - s, 1 + s)                                   # 밝기
    mean = x.mean()
    x = (x - mean) * rng.uniform(1 - s, 1 + s) + mean                  # 대비
    gray = x.mean(axis=2, keepdims=True)
    x = (x - gray) * rng.uniform(1 - s, 1 + s) + gray                  # 채도
    return np.clip(x, 0, 255).astype(np.uint8)


class HairSegDataset(Dataset):
    def __init__(self, split, augment=False, seed=0):
        self.items = items(split)
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def load(self, i, rng=None):
        """증강까지 마친 (사진 uint8 RGB, 마스크 uint8, id). 겹쳐 보기 확인에도 이 함수를 그대로 쓴다"""
        it = self.items[i]
        img, m = read_image(it["image"]), read_mask(it["mask"])
        assert img.shape[:2] == m.shape, (it["id"], img.shape, m.shape)
        if self.augment:
            rng = rng or random.Random()
            img, m = joint_affine(img, m, scale=rng.uniform(0.75, 1.25), angle=rng.uniform(-15, 15),
                                  tx=rng.uniform(-0.05, 0.05), ty=rng.uniform(-0.05, 0.05), flip=rng.random() < 0.5)
            img = color_jitter(img, rng)
            check_mask(m, f"{it['id']} 증강 후")
        return img, m, it["id"]

    def __getitem__(self, i):
        img, m, _ = self.load(i)
        return preprocess(img), m.astype(np.int64), i


def worker_init(wid):
    s = (np.random.SeedSequence().entropy + wid) % (2 ** 32)
    random.seed(s)
    np.random.seed(s % (2 ** 32))
