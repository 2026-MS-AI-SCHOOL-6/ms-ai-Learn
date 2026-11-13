"""Sapiens2-seg-0.4B zero-shot 추론 + 채점 (배치 1, fp16). 머리카락 = 클래스 4.

  --mode stretch|pad43|square   (sapiens_seg.py 설명)
저장 (runs/<name>/): masks/<id>.png(0/255) · timing.csv · summary.json(전체·출처별·어려운 경우) · eval/(공식 채점) · preview/
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/home/azureuser/workspace")
import eval_methods as em  # noqa: E402

import sapiens_seg as ss  # noqa: E402
from common import HAIR, IGNORE, contour_preview, items, read_image, read_mask, save_mask_png  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--mode", choices=ss.MODES, default="pad43")
ap.add_argument("--split", default="val")
ap.add_argument("--final-test", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--n-preview", type=int, default=12)
ap.add_argument("--head-ckpt", default="", help="F1 학습 헤드(best.pt). 주면 3클래스·머리카락=2·prep_np(학습 크기, pad43)")
ap.add_argument("--tta", action="store_true", help="좌우 반전 TTA (확률 평균)")
ap.add_argument("--size", default="", help="학습 헤드 추론 크기 H,W를 바꿈 (기본: 체크포인트의 학습 크기)")
a = ap.parse_args()
assert a.split in ("val", "test") and (a.split == "val" or a.final_test), "설정 선택은 val만, test는 --final-test로만"

dev = torch.device("cuda")
out = Path("/home/azureuser/workspace/runs") / a.name
out.mkdir(parents=True, exist_ok=False)
(out / "args.json").write_text(json.dumps(vars(a), indent=1))
if a.head_ckpt:
    hck = torch.load(a.head_ckpt, map_location="cpu", weights_only=True)
    net = ss.load_3cls()
    net.decode_head.load_state_dict(hck["head"], strict=True)
    SIZE, HAIR_ID = tuple(hck["size"]), HAIR
    if a.size:
        SIZE = tuple(int(v) for v in a.size.split(","))
    assert a.mode == "pad43", "F1 헤드는 pad43으로 학습함"
else:
    net, SIZE, HAIR_ID = ss.load(), None, ss.HAIR_CLS
net = net.to(dev).eval()


def run(img):
    """사진 하나 → 512×512 로짓. 학습 헤드면 학습과 같은 prep_np, 아니면 zero-shot to_input"""
    if SIZE:
        x, _, pad = ss.prep_np(img, SIZE)
        x = torch.from_numpy(x)[None]
    else:
        x, pad = ss.to_input(img.copy(), a.mode)
    x = x.to(dev)
    with torch.autocast("cuda", dtype=torch.float16):
        lg = net(x).float().softmax(1)
        if a.tta:
            lg = lg + net(x.flip(3)).float().softmax(1).flip(3)
    return ss.from_logits(lg, pad, img.shape[:2])
its = items(a.split)
if a.limit:
    its = its[:a.limit]
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
rows, prev = [], 0
with torch.no_grad():
    for k, it in enumerate(its):
        t0 = time.perf_counter()
        img = read_image(it["image"])
        ev0.record()
        cls = run(img).argmax(1)
        ev1.record()
        hair = (cls[0] == HAIR_ID).cpu().numpy()
        torch.cuda.synchronize()
        e2e = (time.perf_counter() - t0) * 1000
        assert hair.shape == img.shape[:2]
        save_mask_png(out / "masks" / f"{it['id']}.png", np.where(hair, 255, 0).astype(np.uint8))
        rows.append({"id": it["id"], "gpu_ms": ev0.elapsed_time(ev1), "e2e_ms": e2e})
        if prev < a.n_preview:
            gt = read_mask(it["mask"])
            v = gt != IGNORE
            (out / "preview").mkdir(exist_ok=True)
            Image.fromarray(contour_preview(img, (gt == HAIR) & v, hair & v)).save(out / "preview" / f"{it['id']}.png")
            prev += 1
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(its)}", flush=True)
peak = {"vram_alloc_GB": torch.cuda.max_memory_allocated() / 2**30, "vram_reserved_GB": torch.cuda.max_memory_reserved() / 2**30}
with open(out / "timing.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, ["id", "gpu_ms", "e2e_ms"])
    w.writeheader()
    w.writerows(rows)
ds = em.hairseg(a.split)
if a.limit:
    ds["items"] = ds["items"][:a.limit]
res = em.evaluate_folder(str(out / "masks"), data=ds, name=a.name, out_dir=str(out / "eval"))
per = {r["id"]: r for r in res["per_image"]}
meta = {it["id"]: it["row"] for it in its}


def group(sel):
    v = [per[i] for i in per if sel(meta[i])]
    return {"n": len(v), **{k: float(np.mean([r[k] for r in v])) for k in ("jf", "j", "f")}} if v else None


t = rows[a.warmup:]
S = {"name": a.name, "model": "sapiens2-seg-0.4b" + ("+F1head" if a.head_ckpt else ""), "head_ckpt": a.head_ckpt, "tta": a.tta, "mode": a.mode, "size": SIZE, "split": a.split, "n": res["n"],
     "all": {"jf": res["jf"], "j": res["j"], "f": res["f"]},
     "celebamask-hq": group(lambda r: r["source"] == "celebamask-hq"), "lapa": group(lambda r: r["source"] == "lapa"),
     "celeba_hard(tags)": group(lambda r: r["source"] == "celebamask-hq" and r["tags"]),
     "celeba_easy(no tags)": group(lambda r: r["source"] == "celebamask-hq" and not r["tags"]),
     "gpu_ms_mean": float(np.mean([r["gpu_ms"] for r in t])), "e2e_ms_mean": float(np.mean([r["e2e_ms"] for r in t])), **peak,
     "eval_dir": res["run_dir"]}
(out / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
print(json.dumps(S, ensure_ascii=False, indent=1))
