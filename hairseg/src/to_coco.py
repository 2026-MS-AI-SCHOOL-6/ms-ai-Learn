"""hairseg-v1-10k → SAM3_LoRA용 COCO (train, valid). 원본은 읽기만 하고, 사진은 심볼릭 링크로 둔다.

사진당 annotation 1개 = 머리카락(값 2) 전체를 합친 마스크(RLE). 255(무시)는 배경으로 들어간다(사용자 결정, 2026-11-11).
사용: python to_coco.py [--src /mnt/hairseg-v1-10k] [--out /home/azureuser/workspace/data_coco]
"""
import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import pycocotools.mask as mu
from PIL import Image

SPLITS = {"train": "train", "val": "valid"}   # manifest split → SAM3_LoRA 폴더 이름


def convert(src: Path, out: Path):
    rows = list(csv.DictReader(open(src / "manifest.csv", encoding="utf-8")))
    for sp, folder in SPLITS.items():
        d = out / folder
        d.mkdir(parents=True, exist_ok=True)
        images, anns = [], []
        for i, r in enumerate(sorted((r for r in rows if r["split"] == sp), key=lambda r: r["id"]), start=1):
            fn = f"{r['id']}.jpg"
            link = d / fn
            if not link.exists():
                os.symlink(src / r["image"], link)
            m = np.asarray(Image.open(src / r["mask"]))
            h, w = m.shape
            hair = np.asfortranarray((m == 2).astype(np.uint8))
            rle = mu.encode(hair)
            rle["counts"] = rle["counts"].decode("ascii")
            images.append({"id": i, "file_name": fn, "width": w, "height": h})
            anns.append({"id": i, "image_id": i, "category_id": 1, "segmentation": rle,
                         "bbox": [float(x) for x in mu.toBbox(rle)], "area": float(mu.area(rle)), "iscrowd": 0})
        coco = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "hair"}]}
        (d / "_annotations.coco.json").write_text(json.dumps(coco))
        print(f"{folder}: 사진 {len(images)}장, annotation {len(anns)}개")
        # 확인: 무작위 3장을 RLE에서 다시 풀어 원래 마스크와 비교
        for a in random.Random(0).sample(anns, 3):
            r = next(x for x in rows if x["split"] == sp and f"{x['id']}.jpg" == images[a["image_id"] - 1]["file_name"])
            gt = np.asarray(Image.open(src / r["mask"])) == 2
            dec = mu.decode({"size": a["segmentation"]["size"], "counts": a["segmentation"]["counts"].encode()}).astype(bool)
            print(f"  RLE 왕복 {r['id']}: {'일치' if np.array_equal(gt, dec) else '불일치!'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/hairseg-v1-10k")
    ap.add_argument("--out", default="/home/azureuser/workspace/data_coco")
    a = ap.parse_args()
    convert(Path(a.src), Path(a.out))
