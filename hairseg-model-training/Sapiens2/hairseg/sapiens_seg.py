"""Sapiens2-seg-0.4B (Meta, Sapiens2 License) zero-shot 머리카락 추출.

백본: ext/sapiens2/sapiens2_backbone.py (공식 standalone 파일, 수정 없음)
헤드: 공식 SegHead와 같은 구조 (ConvTranspose ×4 [+InstanceNorm+SiLU] → 1×1 conv ×2 [+IN+SiLU] → 1×1 conv 29클래스)
전처리: 공식 설정과 같게 RGB, mean [123.675,116.28,103.53], std [58.395,57.12,57.375] (0~255 기준)
클래스 4 = Hair

입력 변환 모드 (우리 사진은 512×512)
  stretch : 비율 무시하고 1024×768로 늘림 (공식 test_pipeline: SegResize keep_ratio=False)
  pad43   : 위아래를 회색으로 덧대 512×683(4:3 세로)로 만든 뒤 1024×768 (비율 유지)
  square  : 1024×1024 (비율 유지, 가로 위치 간격이 학습 때와 다름)
출력 로짓은 변환을 거꾸로 되돌려(패딩 잘라 내기 → 크기 맞춤) 512×512로 만든다.
"""
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, "/home/azureuser/workspace/ext/sapiens2")
from sapiens2_backbone import Sapiens2  # noqa: E402

CKPT = "/home/azureuser/workspace/ext/sapiens2/sapiens2_0.4b_seg.safetensors"
HAIR_CLS = 4
CLASSES = ["Background", "Apparel", "Eyeglass", "Face_Neck", "Hair", "Left_Foot", "Left_Hand", "Left_Lower_Arm", "Left_Lower_Leg",
           "Left_Shoe", "Left_Sock", "Left_Upper_Arm", "Left_Upper_Leg", "Lower_Clothing", "Right_Foot", "Right_Hand", "Right_Lower_Arm",
           "Right_Lower_Leg", "Right_Shoe", "Right_Sock", "Right_Upper_Arm", "Right_Upper_Leg", "Torso", "Upper_Clothing", "Lower_Lip",
           "Upper_Lip", "Lower_Teeth", "Upper_Teeth", "Tongue"]
MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
PAD_RGB = (124, 116, 104)   # 데이터셋 회색 패딩과 같은 색
MODES = ("stretch", "pad43", "square")


class SegHead(nn.Module):
    def __init__(self, in_ch=1024, deconv=(512, 256, 128, 64), conv=(64, 64), n_cls=29):
        super().__init__()
        L = []
        for oc in deconv:
            L += [nn.ConvTranspose2d(in_ch, oc, 4, 2, 1, 0, bias=False), nn.InstanceNorm2d(oc), nn.SiLU(inplace=True)]
            in_ch = oc
        self.deconv_layers = nn.Sequential(*L)
        L = []
        for oc in conv:
            L += [nn.Conv2d(in_ch, oc, 1), nn.InstanceNorm2d(oc), nn.SiLU(inplace=True)]
            in_ch = oc
        self.conv_layers = nn.Sequential(*L)
        self.conv_seg = nn.Conv2d(in_ch, n_cls, 1)

    def forward(self, x):
        return self.conv_seg(self.conv_layers(self.deconv_layers(x)))


class SapiensSeg(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Sapiens2(arch="sapiens2_0.4b", img_size=(1024, 768), patch_size=16, final_norm=True,
                                 use_tokenizer=False, with_cls_token=True, out_type="featmap")
        self.decode_head = SegHead()

    def forward(self, x):
        return self.decode_head(self.backbone(x)[-1])


def load(path=CKPT):
    net = SapiensSeg()
    sd = load_file(path)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    # rope periods 버퍼만 허용 (체크포인트에 있으면 로드됨). 그 외 누락·초과는 오류
    bad_m = [k for k in missing if "rope_embed" not in k]
    assert not bad_m and not unexpected, (bad_m, unexpected)
    return net


def to_input(img_rgb, mode):
    """uint8 (512,512,3) RGB → (1,3,H,W) 정규화 텐서와 되돌리기 정보"""
    h, w = img_rgb.shape[:2]
    x = torch.from_numpy(np.array(img_rgb, copy=True)).permute(2, 0, 1)[None].float()
    pad = (0, 0)
    if mode == "pad43":
        H43 = int(round(w * 4 / 3))
        top = (H43 - h) // 2
        pad = (top, H43 - h - top)
        canvas = torch.tensor(PAD_RGB, dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, H43, w).clone()
        canvas[:, :, top:top + h] = x
        x = canvas
    size = (1024, 1024) if mode == "square" else (1024, 768)
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return (x - MEAN) / STD, pad


def from_logits(logits, pad, out_hw):
    """모델 출력 로짓 → 512×512 로짓 (패딩 영역 잘라 내고 크기 맞춤)"""
    h, w = out_hw
    if pad != (0, 0):
        H43 = h + pad[0] + pad[1]
        logits = F.interpolate(logits, size=(H43, w), mode="bilinear", align_corners=False)
        logits = logits[:, :, pad[0]:pad[0] + h]
    return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


# ---------------------------------------------------------------- F1: 헤드만 학습 (3클래스)
ROWS_3CLS = [0, 3, 4]   # Background → 배경 0, Face_Neck → 얼굴 1, Hair → 머리카락 2
MEAN_NP = np.array([123.675, 116.28, 103.53], np.float32)
STD_NP = np.array([58.395, 57.12, 57.375], np.float32)


def load_3cls(path=CKPT):
    """공식 가중치를 불러온 뒤 헤드 마지막 1×1 conv를 3줄(ROWS_3CLS)로 줄인다"""
    net = load(path)
    old = net.decode_head.conv_seg
    new = nn.Conv2d(old.in_channels, 3, 1)
    with torch.no_grad():
        new.weight.copy_(old.weight[ROWS_3CLS])
        new.bias.copy_(old.bias[ROWS_3CLS])
    net.decode_head.conv_seg = new
    return net


def prep_np(img_rgb, size_hw, mask=None):
    """학습·검증 공용 전처리 (cv2). pad43 방식: 위아래 회색 패딩으로 4:3 세로 → size_hw로 크기 조절.
    마스크를 주면 같은 패딩(255)·nearest 크기 조절. 돌려주는 값: (정규화 float32 (3,H,W), 마스크 또는 None, pad)"""
    import cv2
    h, w = img_rgb.shape[:2]
    H43 = int(round(w * 4 / 3))
    top = (H43 - h) // 2
    pad = (top, H43 - h - top)
    canvas = np.empty((H43, w, 3), np.uint8)
    canvas[:] = PAD_RGB
    canvas[top:top + h] = img_rgb
    x = cv2.resize(canvas, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    x = ((x - MEAN_NP) / STD_NP).transpose(2, 0, 1)
    m = None
    if mask is not None:
        mc = np.full((H43, w), 255, np.uint8)
        mc[top:top + h] = mask
        m = cv2.resize(mc, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(x), m, pad
