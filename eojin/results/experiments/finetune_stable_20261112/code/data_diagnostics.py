"""Read-only dataset diagnostics (CPU). Writes only to ../diagnostics/."""
import csv, hashlib, json, random, statistics
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
from PIL import Image

D = Path("/mnt/hairseg-v1-10k")
OUT = Path(__file__).resolve().parent.parent / "diagnostics"
rows = list(csv.DictReader(open(D / "manifest.csv", encoding="utf-8")))
K3 = np.ones((3, 3), np.uint8)
THIN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def analyse(r):
    img = np.asarray(Image.open(D / r["image"]).convert("RGB"))
    gt = np.asarray(Image.open(D / r["mask"]))
    G = (gt == 2).astype(np.uint8); valid = gt != 255
    gb = G.astype(bool) & ~cv2.erode(G, K3, borderType=cv2.BORDER_REPLICATE).astype(bool)
    # boundary pixels away from ignore/border (same spirit as official F)
    dv = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
    keep = dv > 4
    keep[:4] = keep[-4:] = False; keep[:, :4] = keep[:, -4:] = False
    gbk = gb & keep
    # smoothness: outline length vs outline of a 7px-gaussian-smoothed mask (1.0 = already smooth / polygon-like)
    sm = (cv2.GaussianBlur(G.astype(np.float32), (0, 0), 3) > 0.5).astype(np.uint8)
    sb = sm.astype(bool) & ~cv2.erode(sm, K3, borderType=cv2.BORDER_REPLICATE).astype(bool)
    rough = float((gb & keep).sum() / max(1, (sb & keep).sum()))
    # alignment: image gradient on GT boundary vs 3px inside/outside bands
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    dist_b = cv2.distanceTransform((~gb).astype(np.uint8), cv2.DIST_L2, 5)
    ring = (dist_b > 2.5) & (dist_b <= 3.5) & keep
    edge_on = float(grad[gbk].mean()) if gbk.any() else np.nan
    edge_off = float(grad[ring].mean()) if ring.any() else np.nan
    thin = G.astype(bool) & ~cv2.morphologyEx(G, cv2.MORPH_OPEN, THIN).astype(bool)
    n_cc, _, st, _ = cv2.connectedComponentsWithStats(G, connectivity=8)
    holes = cv2.connectedComponentsWithStats((1 - G) * valid.astype(np.uint8), connectivity=4)[0] - 1
    # hair/background contrast (mean luminance difference across the boundary)
    hair_l = float(gray[G.astype(bool) & (dist_b <= 6) & keep].mean()) if gbk.any() else np.nan
    bg_l = float(gray[(~G.astype(bool)) & (gt == 0) & (dist_b <= 6) & keep].mean()) if gbk.any() else np.nan
    return {"id": r["id"], "split": r["split"], "source": r["source"], "hard": bool(r["tags"]),
            "hair_ratio": float(r["hair_ratio"]), "ignore_ratio": float(r["ignore_ratio"]),
            "boundary_px_scored": int(gbk.sum()), "roughness": rough,
            "edge_on_boundary": edge_on, "edge_3px_away": edge_off,
            "edge_ratio": edge_on / edge_off if edge_off and edge_off > 0 else np.nan,
            "thin_share": float(thin.sum() / max(1, G.sum())), "hair_components": int(n_cc - 1),
            "hair_holes": int(holes), "contrast_hair_bg": abs(hair_l - bg_l) if not np.isnan(hair_l + bg_l) else np.nan,
            "jpeg_size": (D / r["image"]).stat().st_size,
            "img_md5": hashlib.md5((D / r["image"]).read_bytes()).hexdigest(),
            "small_md5": hashlib.md5(np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((16, 16))).tobytes()).hexdigest()}


if __name__ == "__main__":
    with Pool(4) as p:
        res = p.map(analyse, rows, chunksize=50)
    keys = list(res[0].keys())
    with open(OUT / "data_per_image.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=keys); w.writeheader(); w.writerows(res)
    summ = {}
    grp = defaultdict(list)
    for r in res:
        grp[(r["split"], r["source"], "hard" if r["hard"] else "normal")].append(r)
    for k, v in sorted(grp.items()):
        summ["/".join(k)] = {"n": len(v), **{m: round(statistics.fmean(x[m] for x in v if x[m] == x[m]), 4) for m in
                                             ("hair_ratio", "ignore_ratio", "roughness", "edge_ratio", "thin_share", "hair_components", "hair_holes", "contrast_hair_bg", "boundary_px_scored")}}
    # leakage checks
    person = defaultdict(set)
    for r in rows: person[r["person"]].add(r["split"])
    md5 = defaultdict(set); small = defaultdict(set)
    for r in res: md5[r["img_md5"]].add(r["split"]); small[r["small_md5"]].add(r["split"])
    leak = {"persons_in_multiple_splits": sum(len(s) > 1 for s in person.values()),
            "identical_image_bytes_across_splits": sum(len(s) > 1 for s in md5.values()),
            "identical_16x16_thumbnails_across_splits": sum(len(s) > 1 for s in small.values()),
            "n_persons": len(person)}
    json.dump({"groups": summ, "leakage": leak}, open(OUT / "data_summary.json", "w"), indent=1)
    print(json.dumps(leak)); [print(k, v) for k, v in summ.items()]
