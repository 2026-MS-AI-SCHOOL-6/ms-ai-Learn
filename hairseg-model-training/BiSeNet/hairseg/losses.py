"""학습 손실 보조 함수"""
import torch
import torch.nn.functional as F

from common import HAIR, IGNORE


@torch.no_grad()
def boundary_weight(m, r, bw):
    """픽셀 가중치 (B, H, W): 정답 머리카락 경계에서 r px 안 = bw, 나머지 유효 픽셀 = 1, 무시(255) = 0.
    경계 띠 = 팽창(머리카락) − 침식(머리카락). 무시 영역 가장자리는 진짜 머리 경계가 아니므로 띠에서 뺀다 (채점 규칙과 같음)"""
    k = 2 * r + 1
    hair = (m == HAIR).float()[:, None]
    ign = (m == IGNORE).float()[:, None]
    dil = F.max_pool2d(hair, k, 1, r)
    ero = -F.max_pool2d(-hair, k, 1, r)
    near_ign = F.max_pool2d(ign, k, 1, r)
    band = (dil - ero) * (1 - near_ign)
    w = 1 + (bw - 1) * band[:, 0]
    return w * (m != IGNORE).float()
