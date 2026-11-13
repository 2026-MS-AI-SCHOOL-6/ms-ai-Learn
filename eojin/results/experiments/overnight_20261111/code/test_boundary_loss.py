"""Small-sample checks for the boundary-weighted loss (run before any training)."""

import json
import sys

import numpy as np
import torch
from PIL import Image

from common import DATA_ROOT, EXP_DIR, OFFICIAL_EVAL, manifest_rows
from boundary_loss import BoundaryWeightedCEDiceLoss, hair_boundary_band
from losses import CrossEntropyDiceLoss

torch.manual_seed(0)
report = {}

# 1) Geometry on a synthetic square: band width must be 2*r+... around the edge, interior/exterior untouched.
t = torch.zeros(1, 64, 64, dtype=torch.long)
t[0, 20:40, 20:40] = 2
band = hair_boundary_band(t, 3)[0]
row = band[30].nonzero().flatten().tolist()
expected = list(range(17, 23)) + list(range(37, 43))  # 3 px outside .. 3 px inside each edge
assert row == expected, row
assert not band[30, 30] and not band[0, 0]
report["synthetic_band_row30"] = row

# 2) Ignore handling: band next to ignore pixels is removed.
t2 = t.clone()
t2[0, :, 40:] = 255
band2 = hair_boundary_band(t2, 3)[0]
assert not band2[30, 37:40].any() and band2[30, 17:23].all()

# 3) alpha=0 must equal the project's CrossEntropyDiceLoss exactly.
rows = manifest_rows("train")[:8]
masks = torch.from_numpy(np.stack([np.asarray(Image.open(DATA_ROOT / r["mask"])) for r in rows]).astype(np.int64))
logits = torch.randn(8, 3, 512, 512, requires_grad=True)
ref = CrossEntropyDiceLoss().components(logits, masks)
mine = BoundaryWeightedCEDiceLoss(alpha=0.0).components(logits, masks)
for k in ("loss", "ce", "dice"):
    assert torch.allclose(ref[k], mine[k], atol=1e-6), (k, ref[k], mine[k])
report["alpha0_equals_reference"] = {k: float(mine[k]) for k in ("loss", "ce", "dice")}

# 4) alpha>0: finite, gradients finite, boundary pixels get more gradient than interior.
lw = BoundaryWeightedCEDiceLoss(alpha=4.0, radius=3).components(logits, masks)
lw["loss"].backward()
g = logits.grad.abs().sum(1)
b = hair_boundary_band(masks, 3)
interior = (masks == 2) & ~b
assert torch.isfinite(lw["loss"]) and torch.isfinite(logits.grad).all()
report["alpha4"] = {k: float(lw[k]) for k in ("loss", "ce", "dice")}
report["grad_ratio_band_vs_interior"] = float(g[b].mean() / g[interior].mean())
assert report["grad_ratio_band_vs_interior"] > 2.0

# 5) The band covers the pixels the official F score cares about: GT boundary pixels kept by the metric.
cover = []
for m in masks.numpy():
    hair, valid = OFFICIAL_EVAL.label_to_hair(m.astype(np.uint8), "hairseg")
    gb = OFFICIAL_EVAL._inner_boundary(hair)
    bb = hair_boundary_band(torch.from_numpy(m)[None], 3)[0].numpy()
    if gb.any():
        cover.append(float((bb[gb]).mean()))
report["gt_boundary_pixels_inside_band_mean"] = float(np.mean(cover))
report["band_pixel_share"] = float(b.float().mean())

# 6) Same on GPU with fp16 autocast.
if torch.cuda.is_available():
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        lg = BoundaryWeightedCEDiceLoss(alpha=4.0).components(logits.detach().cuda().half(), masks.cuda())
    assert torch.isfinite(lg["loss"])
    report["gpu_fp16_loss"] = float(lg["loss"])

out = EXP_DIR / "checks" / "boundary_loss_check.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("ALL BOUNDARY LOSS CHECKS PASSED")
