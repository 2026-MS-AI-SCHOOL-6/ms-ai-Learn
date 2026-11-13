"""BiSeNet (face-parsing.PyTorch, MIT) 구조 복사본.

원본: https://github.com/zllrunning/face-parsing.PyTorch (model.py, resnet.py)
가중치 키 이름을 그대로 맞추려고 구조는 바꾸지 않았다. 바꾼 점:
  - Resnet18이 생성 시 ImageNet 가중치를 인터넷에서 받던 부분 제거 (공개 가중치를 통째로 덮어쓰므로 불필요)
  - 쓰지 않는 SpatialPath·get_params 제거
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# 공개 가중치의 19클래스 (prepropess_data.py의 atts 순서, 0 = 배경)
PUBLIC_CLASSES = ["background", "skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g", "l_ear", "r_ear", "ear_r",
                  "nose", "mouth", "u_lip", "l_lip", "neck", "neck_l", "cloth", "hair", "hat"]
PUBLIC_HAIR = 17
# 2a: 우리 3클래스(0 배경·1 얼굴·2 머리카락)의 출력 줄을 공개 19클래스의 어느 줄에서 가져올지
ROWS_3CLS = [0, 1, 17]   # background, skin, hair


class ConvBNReLU(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=ks, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_chan)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class BiSeNetOutput(nn.Module):
    def __init__(self, in_chan, mid_chan, n_classes):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, mid_chan, ks=3, stride=1, padding=1)
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, bias=False)

    def forward(self, x):
        return self.conv_out(self.conv(x))


class AttentionRefinementModule(nn.Module):
    def __init__(self, in_chan, out_chan):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, out_chan, ks=3, stride=1, padding=1)
        self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size=1, bias=False)
        self.bn_atten = nn.BatchNorm2d(out_chan)

    def forward(self, x):
        feat = self.conv(x)
        atten = torch.sigmoid(self.bn_atten(self.conv_atten(F.avg_pool2d(feat, feat.size()[2:]))))
        return feat * atten


class BasicBlock(nn.Module):
    def __init__(self, in_chan, out_chan, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_chan, out_chan, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_chan)
        self.conv2 = nn.Conv2d(out_chan, out_chan, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_chan)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if in_chan != out_chan or stride != 1:
            self.downsample = nn.Sequential(nn.Conv2d(in_chan, out_chan, 1, stride, bias=False), nn.BatchNorm2d(out_chan))

    def forward(self, x):
        r = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        s = x if self.downsample is None else self.downsample(x)
        return self.relu(s + r)


def _layer(in_chan, out_chan, bnum, stride=1):
    return nn.Sequential(BasicBlock(in_chan, out_chan, stride), *[BasicBlock(out_chan, out_chan, 1) for _ in range(bnum - 1)])


class Resnet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = _layer(64, 64, 2, 1)
        self.layer2 = _layer(64, 128, 2, 2)
        self.layer3 = _layer(128, 256, 2, 2)
        self.layer4 = _layer(256, 512, 2, 2)

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        feat8 = self.layer2(self.layer1(x))
        feat16 = self.layer3(feat8)
        feat32 = self.layer4(feat16)
        return feat8, feat16, feat32


class ContextPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = Resnet18()
        self.arm16 = AttentionRefinementModule(256, 128)
        self.arm32 = AttentionRefinementModule(512, 128)
        self.conv_head32 = ConvBNReLU(128, 128)
        self.conv_head16 = ConvBNReLU(128, 128)
        self.conv_avg = ConvBNReLU(512, 128, ks=1, stride=1, padding=0)

    def forward(self, x):
        feat8, feat16, feat32 = self.resnet(x)
        avg = self.conv_avg(F.avg_pool2d(feat32, feat32.size()[2:]))
        feat32_sum = self.arm32(feat32) + F.interpolate(avg, feat32.size()[2:], mode="nearest")
        feat32_up = self.conv_head32(F.interpolate(feat32_sum, feat16.size()[2:], mode="nearest"))
        feat16_sum = self.arm16(feat16) + feat32_up
        feat16_up = self.conv_head16(F.interpolate(feat16_sum, feat8.size()[2:], mode="nearest"))
        return feat8, feat16_up, feat32_up


class FeatureFusionModule(nn.Module):
    def __init__(self, in_chan, out_chan):
        super().__init__()
        self.convblk = ConvBNReLU(in_chan, out_chan, ks=1, stride=1, padding=0)
        self.conv1 = nn.Conv2d(out_chan, out_chan // 4, 1, bias=False)
        self.conv2 = nn.Conv2d(out_chan // 4, out_chan, 1, bias=False)

    def forward(self, fsp, fcp):
        feat = self.convblk(torch.cat([fsp, fcp], dim=1))
        atten = torch.sigmoid(self.conv2(F.relu(self.conv1(F.avg_pool2d(feat, feat.size()[2:])))))
        return feat * atten + feat


class BiSeNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.cp = ContextPath()
        self.ffm = FeatureFusionModule(256, 256)
        self.conv_out = BiSeNetOutput(256, 256, n_classes)
        self.conv_out16 = BiSeNetOutput(128, 64, n_classes)
        self.conv_out32 = BiSeNetOutput(128, 64, n_classes)

    def forward(self, x, aux=True):
        """aux=False면 주 출력만 (추론). 출력은 입력과 같은 크기의 로짓"""
        H, W = x.size()[2:]
        feat_res8, feat_cp8, feat_cp16 = self.cp(x)
        out = F.interpolate(self.conv_out(self.ffm(feat_res8, feat_cp8)), (H, W), mode="bilinear", align_corners=True)
        if not aux:
            return out
        out16 = F.interpolate(self.conv_out16(feat_cp8), (H, W), mode="bilinear", align_corners=True)
        out32 = F.interpolate(self.conv_out32(feat_cp16), (H, W), mode="bilinear", align_corners=True)
        return out, out16, out32


HEADS = ("conv_out", "conv_out16", "conv_out32")


def load_public(path, n_classes=19, rows=None):
    """공개 가중치를 불러온다. rows를 주면(2a) 세 출력 층의 마지막 1×1 conv에서 그 줄만 골라 n_classes=len(rows)짜리로 만든다"""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if rows is not None:
        n_classes = len(rows)
        for h in HEADS:
            k = f"{h}.conv_out.weight"
            assert sd[k].shape[0] == 19, (k, sd[k].shape)
            sd[k] = sd[k][rows].clone()
    net = BiSeNet(n_classes)
    net.load_state_dict(sd, strict=True)   # 키·모양이 하나라도 다르면 오류
    return net


class BiSeNetHR(nn.Module):
    """H: BiSeNet + 고해상도 정제 헤드. 1/8 융합 특징을 1/4(layer1) → 1/2(stem) → 원본(사진) 특징과 차례로 합쳐 512에서 예측.

    base는 BiSeNet(3) 그대로라 공개 가중치(2a)를 같은 키로 불러온다 (키 앞에 'base.'). 새 층은 무작위 초기화.
    forward(aux=True) → (고해상도 출력, 기존 1/8 주 출력, 보조 16, 보조 32) — 학습 때 넷 다 손실에 쓴다.
    forward(aux=False) → 고해상도 출력만 (추론).
    """

    def __init__(self, n_classes=3):
        super().__init__()
        self.base = BiSeNet(n_classes)
        self.red8 = ConvBNReLU(256, 64, ks=1, stride=1, padding=0)
        self.dec4 = nn.Sequential(ConvBNReLU(64 + 64, 64), ConvBNReLU(64, 64))
        self.dec2 = ConvBNReLU(64 + 64, 32)
        self.dec1 = ConvBNReLU(32 + 3, 16)
        self.head = nn.Conv2d(16, n_classes, kernel_size=1)

    def forward(self, x, aux=True):
        H, W = x.size()[2:]
        r, cp = self.base.cp.resnet, self.base.cp
        s2 = F.relu(r.bn1(r.conv1(x)))                 # 1/2, 64
        f4 = r.layer1(r.maxpool(s2))                   # 1/4, 64
        f8 = r.layer2(f4)                              # 1/8, 128
        f16 = r.layer3(f8)
        f32 = r.layer4(f16)
        # ContextPath.forward와 같은 계산 (resnet을 한 번만 돌리려고 풀어 씀)
        avg = cp.conv_avg(F.avg_pool2d(f32, f32.size()[2:]))
        f32_sum = cp.arm32(f32) + F.interpolate(avg, f32.size()[2:], mode="nearest")
        f32_up = cp.conv_head32(F.interpolate(f32_sum, f16.size()[2:], mode="nearest"))
        f16_up = cp.conv_head16(F.interpolate(cp.arm16(f16) + f32_up, f8.size()[2:], mode="nearest"))
        fuse = self.base.ffm(f8, f16_up)               # 1/8, 256
        d = F.interpolate(self.red8(fuse), f4.size()[2:], mode="bilinear", align_corners=False)
        d = self.dec4(torch.cat([d, f4], 1))
        d = F.interpolate(d, s2.size()[2:], mode="bilinear", align_corners=False)
        d = self.dec2(torch.cat([d, s2], 1))
        d = F.interpolate(d, (H, W), mode="bilinear", align_corners=False)
        out = self.head(self.dec1(torch.cat([d, x], 1)))
        if not aux:
            return out
        up = lambda t: F.interpolate(t, (H, W), mode="bilinear", align_corners=True)
        return out, up(self.base.conv_out(fuse)), up(self.base.conv_out16(f16_up)), up(self.base.conv_out32(f32_up))


def load_public_hr(path):
    net = BiSeNetHR(len(ROWS_3CLS))
    net.base.load_state_dict(load_public(path, rows=ROWS_3CLS).state_dict(), strict=True)
    return net


def build(arch, n_classes=3):
    return {"bisenet": lambda: BiSeNet(n_classes), "hr": lambda: BiSeNetHR(n_classes)}[arch]()
