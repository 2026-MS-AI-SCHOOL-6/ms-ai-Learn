"""공용: 데이터 짝짓기·읽기·전처리·저장·겹쳐 보기.

실수 방지 규칙(사용자 지정)을 여기서 강제한다.
  - 짝: manifest의 id로 사진·마스크 경로를 함께 얻고, 파일 이름(확장자 뺀 것)이 id와 같은지 assert
  - 마스크 값: 읽을 때마다 {0,1,2,255} 밖 값이 있으면 멈춤
  - 사진은 언제나 PIL로 RGB로 읽는다 (cv2.imread의 BGR 금지)
  - 학습·추론 전처리는 preprocess() 하나만 쓴다
  - 마스크 저장은 PNG만, 크기 조절은 nearest만
"""
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path("/mnt/hairseg-v1-10k")
SIZE = 512
MASK_VALUES = {0, 1, 2, 255}
IGNORE = 255
HAIR = 2
MEAN = np.array([0.485, 0.456, 0.406], np.float32)     # 공개 BiSeNet 학습과 같은 ImageNet 정규화
STD = np.array([0.229, 0.224, 0.225], np.float32)
PAD_RGB = (124, 116, 104)                                # 데이터셋 회색 패딩 실측값 (= ImageNet 평균색)


def items(split, root=ROOT):
    """manifest 기준 (id, 사진 경로, 마스크 경로, 행) 목록. id 순 정렬. 짝이 맞는지 assert"""
    rows = sorted((r for r in csv.DictReader(open(root / "manifest.csv", encoding="utf-8")) if r["split"] == split), key=lambda r: r["id"])
    assert rows, f"split {split} 없음"
    out = []
    for r in rows:
        img, msk = root / r["image"], root / r["mask"]
        assert img.stem == r["id"] == msk.stem, f"짝 어긋남: {img.name} / {msk.name} / {r['id']}"
        assert img.parent.parent.name == msk.parent.parent.name == split, f"split 폴더 어긋남: {img} {msk}"
        out.append({"id": r["id"], "image": img, "mask": msk, "row": r})
    return out


def read_image(path):
    """(H, W, 3) uint8 RGB"""
    a = np.asarray(Image.open(path).convert("RGB"))
    assert a.ndim == 3 and a.shape[2] == 3 and a.dtype == np.uint8, (path, a.shape, a.dtype)
    return a


def check_mask(m, where=""):
    assert m.ndim == 2 and m.dtype == np.uint8, (where, m.shape, m.dtype)
    bad = set(np.unique(m).tolist()) - MASK_VALUES
    assert not bad, f"{where}: 마스크에 허용되지 않는 값 {sorted(bad)}"
    return m


def read_mask(path):
    """(H, W) uint8, 값 0/1/2/255"""
    return check_mask(np.asarray(Image.open(path)), str(path))


def preprocess(img_rgb):
    """학습·추론 공용: uint8 RGB (H, W, 3) → float tensor (3, H, W), ImageNet 정규화. 크기는 바꾸지 않는다"""
    assert img_rgb.dtype == np.uint8 and img_rgb.ndim == 3 and img_rgb.shape[2] == 3, (img_rgb.shape, img_rgb.dtype)
    x = (img_rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def resize_mask(m, size_wh):
    """마스크 크기 조절은 nearest만"""
    return cv2.resize(m, size_wh, interpolation=cv2.INTER_NEAREST)


def save_mask_png(path, m):
    """마스크 저장은 PNG만 (JPEG 압축으로 경계가 번지는 것을 막음)"""
    path = Path(path)
    assert path.suffix.lower() == ".png", f"마스크는 PNG로만 저장: {path}"
    assert m.dtype in (np.uint8, bool), m.dtype
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(m.astype(np.uint8)).save(path)


# 겹쳐 보기 색: 배경은 칠하지 않음, 얼굴 파랑, 머리카락 빨강, 무시 노랑
COLORS = {1: (40, 90, 255), 2: (255, 40, 40), 255: (255, 220, 0)}


def overlay(img_rgb, m, alpha=0.45, contour_of=HAIR):
    """사진 위에 라벨 색을 반투명으로 겹치고, contour_of 클래스의 윤곽선을 흰색 1px로 그린다"""
    out = img_rgb.astype(np.float32).copy()
    for v, c in COLORS.items():
        sel = m == v
        out[sel] = out[sel] * (1 - alpha) + np.array(c, np.float32) * alpha
    out = out.astype(np.uint8)
    if contour_of is not None:
        cs, _ = cv2.findContours((m == contour_of).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, (255, 255, 255), 1)
    return out


def contour_preview(img_rgb, gt_hair, pred_hair):
    """윤곽선 미리보기: 정답 머리카락 윤곽 초록, 예측 윤곽 빨강"""
    out = img_rgb.copy()
    for mask, col in ((gt_hair, (0, 255, 0)), (pred_hair, (255, 0, 0))):
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, col, 1)
    return out
