"""Florence-2 인코더 + 학습한 FPN 헤드(best.pt) 추론 + 채점 (배치 1). 저장 형식은 infer_sapiens.py와 같다.
저장 (runs/<name>/): masks/<id>.png(0/255) · timing.csv · summary.json(전체·출처별·어려운 경우) · eval/ · preview/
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

import florence_seg as fs  # noqa: E402
from common import HAIR, IGNORE, contour_preview, items, read_image, read_mask, save_mask_png  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--head-ckpt", required=True)
ap.add_argument("--split", default="val")
ap.add_argument("--final-test", action="store_true")
ap.add_argument("--tta", action="store_true")
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--n-preview", type=int, default=12)
a = ap.parse_args()
assert a.split in ("val", "test") and (a.split == "val" or a.final_test), "설정 선택은 val만, test는 --final-test로만"
out = Path("/home/azureuser/workspace/runs") / a.name
out.mkdir(parents=True, exist_ok=False)
(out / "masks").mkdir()
(out / "args.json").write_text(json.dumps(vars(a), indent=1))
dev = "cuda"
enc = fs.load_encoder().to(dev)
head = fs.FPNHead().to(dev)
ck = torch.load(a.head_ckpt, map_location="cpu", weights_only=True)
head.load_state_dict(ck["head"], strict=True)
head.eval()

its = items(a.split)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
rows, prev = [], 0
for k, it in enumerate(its):
    t0 = time.perf_counter()
    img = read_image(it["image"])
    hair = fs.predict_hair(enc, head, img, tta=a.tta, hair_id=HAIR)
    torch.cuda.synchronize()
    e2e = (time.perf_counter() - t0) * 1000
    assert hair.shape == img.shape[:2]
    save_mask_png(out / "masks" / f"{it['id']}.png", np.where(hair, 255, 0).astype(np.uint8))
    rows.append({"id": it["id"], "e2e_ms": e2e})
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
    w = csv.DictWriter(fh, ["id", "e2e_ms"])
    w.writeheader()
    w.writerows(rows)
res = em.evaluate_folder(str(out / "masks"), data=em.hairseg(a.split), name=a.name, out_dir=str(out / "eval"))
per = {r["id"]: r for r in res["per_image"]}
meta = {it["id"]: it["row"] for it in its}


def group(sel):
    v = [per[i] for i in per if sel(meta[i])]
    return {"n": len(v), **{k: float(np.mean([r[k] for r in v])) for k in ("jf", "j", "f")}} if v else None


S = {"name": a.name, "model": "florence2-large-davit+fpn384", "head_ckpt": a.head_ckpt, "tta": a.tta, "split": a.split, "n": res["n"],
     "all": {"jf": res["jf"], "j": res["j"], "f": res["f"]},
     "celebamask-hq": group(lambda r: r["source"] == "celebamask-hq"), "lapa": group(lambda r: r["source"] == "lapa"),
     "celeba_hard(tags)": group(lambda r: r["source"] == "celebamask-hq" and r["tags"]),
     "celeba_easy(no tags)": group(lambda r: r["source"] == "celebamask-hq" and not r["tags"]),
     "e2e_ms_mean": float(np.mean([r["e2e_ms"] for r in rows[a.warmup:]])), **peak, "eval_dir": res["run_dir"]}
(out / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
print(json.dumps(S, ensure_ascii=False, indent=1))
