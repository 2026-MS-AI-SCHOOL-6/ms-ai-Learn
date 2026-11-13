"""Inference-only: U-Net++ best.pt per-image J/F on the same Train-2000 subset (no aug) + Val, by source/hard. No training, no Test."""
import sys, csv, json, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import convergence_probe as cp
import numpy as np, torch
from multiprocessing import Pool
if __name__ == "__main__":
    m = cp.build_model("unetplusplus", encoder_weights=None).cuda().eval()
    m.load_state_dict(torch.load(cp.CKS[("unetplusplus", 28)], map_location="cpu", weights_only=False)["model"])
    mean = cp.IMAGENET_MEAN.unsqueeze(0).cuda(); std = cp.IMAGENET_STD.unsqueeze(0).cuda()
    rows = []
    with Pool(3) as pool:
        for split, ids in cp.SUB.items():
            x, y = cp.load(ids); pr = np.empty(y.shape, bool)
            with torch.inference_mode():
                for s in range(0, len(x), 4):
                    xb = (torch.from_numpy(x[s:s+4]).permute(0,3,1,2).float().cuda()/255 - mean)/std
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        pr[s:s+4] = (m(xb).argmax(1) == 2).cpu().numpy()
            sc = pool.map(cp.score, list(zip(y, pr)), chunksize=50)
            for i, (jf, j, f) in zip(ids, sc):
                r = cp.byid[i]; rows.append({"split": split, "id": i, "source": r["source"], "hard": int(bool(r["tags"])), "jf": jf, "j": j, "f": f})
    out = cp.OUT
    with open(out / "upp_best_per_image_train2000_val.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    g = {}
    for r in rows:
        for k in ("all", f"{r['source']}/{'hard' if r['hard'] else 'normal'}"):
            g.setdefault((r["split"], k), []).append(r)
    res = {f"{s}|{k}": {"n": len(v), **{m_: round(statistics.fmean(x[m_] for x in v), 4) for m_ in ("j", "f", "jf")}, "share_jf_ge_0.9": round(float(np.mean([x["jf"] >= 0.9 for x in v])), 3)} for (s, k), v in sorted(g.items())}
    json.dump(res, open(out / "upp_best_groups_train_vs_val.json", "w"), indent=1)
    for k, v in res.items(): print(k, v)
