"""hairseg 공통: 데이터·증강·모델·추론(TTA)·Guided Filter.

데이터는 공식 split(train 8k / val 1k / test 1k)을 그대로 쓴다. /mnt·miro-data는 읽기만 한다.
"""
import csv
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/azureuser/workspace")
import eval_methods as em  # noqa: E402  팀 공용 채점

ROOT = "/mnt/hairseg-v1-10k"
OUT = os.path.expanduser("~/outputs")
PRETRAINED = "nvidia/segformer-b2-finetuned-ade-512-512"
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
FILL = tuple(float(x) for x in MEAN)          # 증강 빈 공간(사진) = 평균색 → 정규화하면 0
IGNORE = 255
HAIR = 2


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rows(split):
    with open(f"{ROOT}/manifest.csv", encoding="utf-8") as fh:
        return sorted((r for r in csv.DictReader(fh) if r["split"] == split), key=lambda r: r["id"])


def read_pair(r):
    img = cv2.cvtColor(cv2.imread(f"{ROOT}/{r['image']}", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(f"{ROOT}/{r['mask']}", cv2.IMREAD_UNCHANGED)
    return img, mask


def to_tensor(img):
    """(H,W,3) uint8 RGB → (3,H,W) float, ImageNet 정규화"""
    return torch.from_numpy(((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())


def augment(img, mask, rng):
    """좌우 뒤집기 · 스케일 0.75~1.25 + 회전 ±10°(한 번의 affine) 후 512 크롭 · 약한 밝기·대비.
    마스크는 nearest, 빈 공간은 255(무시)."""
    h, w = mask.shape
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    s = rng.uniform(0.75, 1.25)
    a = rng.uniform(-10, 10)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, s)
    shift = abs(s - 1) * w / 2                     # 키우면 크롭 위치, 줄이면 놓을 위치를 무작위로
    M[0, 2] += rng.uniform(-shift, shift)
    M[1, 2] += rng.uniform(-shift, shift)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (w, h), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
    alpha, beta = rng.uniform(0.9, 1.1), rng.uniform(-15, 15)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return img, mask


class HairDS(torch.utils.data.Dataset):
    def __init__(self, split, train, seed=42):
        self.rows, self.train, self.seed = rows(split), train, seed
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img, mask = read_pair(self.rows[i])
        if self.train:
            rng = random.Random(hash((self.seed, self.epoch, i)))
            img, mask = augment(img, mask, rng)
        return to_tensor(img), torch.from_numpy(mask.astype(np.int64))


def worker_init(_):
    cv2.setNumThreads(0)


def build_model(pretrained=True):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    labels = {0: "background", 1: "face", 2: "hair"}
    kw = dict(num_labels=3, id2label=labels, label2id={v: k for k, v in labels.items()})
    if pretrained:
        return SegformerForSemanticSegmentation.from_pretrained(PRETRAINED, ignore_mismatched_sizes=True, **kw)
    cfg = SegformerConfig.from_pretrained(PRETRAINED, **kw)
    return SegformerForSemanticSegmentation(cfg)


def load_model(ckpt, device="cuda"):
    m = build_model(pretrained=False)
    m.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    return m.to(device).eval()


# ---------------------------------------------------------------- 추론

@torch.no_grad()
def logits_full(model, x, size):
    """x (B,3,h,w) → 원본 크기 size의 로짓 (B,3,H,W), float32. 1/4 해상도 로짓을 bilinear로 키운 뒤 쓴다."""
    with torch.autocast("cuda", dtype=torch.float16):
        lg = model(pixel_values=x).logits
    return F.interpolate(lg.float(), size=size, mode="bilinear", align_corners=False)


@torch.no_grad()
def predict_logits(model, img, tta=False, scales=(0.75, 1.0, 1.25), device="cuda"):
    """img (H,W,3) uint8 RGB → 로짓 (3,H,W) torch(GPU). tta=True면 좌우 뒤집기 × 멀티스케일 로짓 평균."""
    h, w = img.shape[:2]
    x = to_tensor(img)[None].to(device)
    if not tta:
        return logits_full(model, x, (h, w))[0]
    acc = torch.zeros(3, h, w, device=device)
    n = 0
    for s in scales:
        xs = x if s == 1.0 else F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
        xb = torch.cat([xs, xs.flip(-1)])
        lg = logits_full(model, xb, (h, w))
        acc += lg[0] + lg[1].flip(-1)
        n += 2
    return acc / n


def hair_from_logits(lg):
    return (lg.argmax(0) == HAIR).cpu().numpy()


def hair_prob(lg):
    return torch.softmax(lg, 0)[HAIR]


# ---------------------------------------------------------------- Guided Filter (He et al., 2010/2013)

def _box(x, r):
    """(B,C,H,W)에서 (2r+1)² 창 평균. 가장자리는 창 안에 실제로 있는 픽셀 수로 나눈다 (원 논문 구현과 같음)."""
    return F.avg_pool2d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)


def guided_filter(guide, p, r, eps):
    """회색조 안내 영상 guide (H,W) 0~1, 입력 p (H,W) 0~1 → 필터 결과 (H,W).
        a = cov(I,p)/(var(I)+eps), b = mean(p) − a·mean(I), q = mean(a)·I + mean(b)"""
    I, P = guide[None, None], p[None, None]
    mI, mP = _box(I, r), _box(P, r)
    cov = _box(I * P, r) - mI * mP
    var = _box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mP - a * mI
    return (_box(a, r) * I + _box(b, r))[0, 0]


def gray01(img, device="cuda"):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return torch.from_numpy(g).to(device)
