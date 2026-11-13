"""Florence-2-large 비전 인코더(DaViT, 고정) + FPN 분할 헤드(학습). 학습·추론이 이 파일 하나를 공유한다.

입력: 512 RGB → 768×768 (Florence 기본 크기, bicubic) → ImageNet 정규화 (Florence 전처리와 같음)
특징: DaViT 4단계 (보폭 4/8/16/32 → 192/96/48/24칸, 채널 256/512/1024/2048)
헤드: 단계마다 1×1로 384채널 (Sapiens 헤드 11.1M과 비슷한 12M) → 위에서 아래로 더하기(FPN) → 3×3 다듬기 → 모두 192칸으로 키워 이어 붙임 → 3×3 → 3클래스
출력: 512×512 로짓 (bilinear). 손실·채점은 원래 512 마스크에서 (마스크는 크기를 바꾸지 않음)
"""
import os

os.environ.setdefault("HF_HOME", "/home/azureuser/workspace/ext/hf")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPO = "florence-community/Florence-2-large"
IN_SIZE = 768
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CHS = (256, 512, 1024, 2048)


def load_encoder():
    from transformers import Florence2ForConditionalGeneration
    m = Florence2ForConditionalGeneration.from_pretrained(REPO, dtype=torch.float32)
    enc = m.model.vision_tower
    del m
    for p in enc.parameters():
        p.requires_grad = False
    return enc.eval()


def encode(enc, x):
    """DaViT 단계별 특징 4개 (Florence 기본 forward는 마지막 단계만 돌려줌)"""
    feats = []
    for conv, block in zip(enc.convs, enc.blocks):
        x = conv(x)
        for layer in block:
            x = layer(x)
        feats.append(x)
    return feats


class FPNHead(nn.Module):
    def __init__(self, chs=CHS, d=384, n_cls=3):
        super().__init__()
        self.lat = nn.ModuleList(nn.Conv2d(c, d, 1) for c in chs)
        self.smooth = nn.ModuleList(nn.Sequential(nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.ReLU(inplace=True)) for _ in chs)
        self.fuse = nn.Sequential(nn.Conv2d(d * len(chs), d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.ReLU(inplace=True))
        self.cls = nn.Conv2d(d, n_cls, 1)

    def forward(self, feats):
        lat = [l(f) for l, f in zip(self.lat, feats)]
        for i in range(len(lat) - 2, -1, -1):
            lat[i] = lat[i] + F.interpolate(lat[i + 1], size=lat[i].shape[2:], mode="bilinear", align_corners=False)
        outs = [s(l) for s, l in zip(self.smooth, lat)]
        size = outs[0].shape[2:]
        outs = [outs[0]] + [F.interpolate(o, size=size, mode="bilinear", align_corners=False) for o in outs[1:]]
        return self.cls(self.fuse(torch.cat(outs, 1)))


def prep(img_u8_batch):
    """(B,512,512,3) uint8 텐서(GPU) → (B,3,768,768) 정규화 float. 학습·추론 공용 전처리 (RGB 그대로)"""
    x = img_u8_batch.permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(IN_SIZE, IN_SIZE), mode="bicubic", align_corners=False).clamp(0, 1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def logits512(enc, head, img_u8_batch, out_hw=(512, 512)):
    """사진 배치 → 512 로짓. 인코더는 기울기 없이 fp16, 헤드는 autocast"""
    x = prep(img_u8_batch)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        feats = encode(enc, x)
    with torch.autocast("cuda", dtype=torch.float16):
        lg = head([f.float() for f in feats])
    return F.interpolate(lg.float(), size=out_hw, mode="bilinear", align_corners=False)


@torch.no_grad()
def predict_hair(enc, head, img, tta=False, hair_id=2):
    """사진 하나 (512,512,3) uint8 numpy → 머리카락 bool 마스크. tta=좌우 반전 확률 평균"""
    t = torch.from_numpy(np.ascontiguousarray(img))[None].cuda()
    p = logits512(enc, head, t, img.shape[:2]).softmax(1)
    if tta:
        p = p + logits512(enc, head, t.flip(2), img.shape[:2]).softmax(1).flip(3)
    return (p.argmax(1)[0] == hair_id).cpu().numpy()
