"""Inference-only convergence probe (no training, no Test).

For saved checkpoints of the 30-epoch runs (epoch 10/20/best/30), measure on
  * Train: fixed 2,000-image subset (seed 2026), NO augmentation, evaluation preprocessing
  * Val:   all 1,000 images
the CE+Dice loss (same loss as training, batch 4) and official J/F/J&F (argmax==2).
Checkpoints are only read. Writes to ../diagnostics/convergence/.
"""
import csv, json, random, statistics, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image

HERE = Path(__file__).resolve().parent; EXP = HERE.parent; P = EXP.parent.parent
sys.path.insert(0, str(P))
from evaluation import OFFICIAL_EVAL as em  # noqa: E402
from data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from losses import CrossEntropyDiceLoss  # noqa: E402
from models import build_model  # noqa: E402
from multiprocessing import Pool  # noqa: E402

D = Path("/mnt/hairseg-v1-10k"); OUT = EXP / "diagnostics/convergence"; OUT.mkdir(parents=True, exist_ok=True)
man = list(csv.DictReader(open(D / "manifest.csv", encoding="utf-8")))
train_ids = sorted(r["id"] for r in man if r["split"] == "train"); random.Random(2026).shuffle(train_ids)
SUB = {"train2000": sorted(train_ids[:2000]), "val": [r["id"] for r in man if r["split"] == "val"]}
byid = {r["id"]: r for r in man}
CKS = {
    ("unetplusplus", 10): P / "runs/unetplusplus_full_20261111/checkpoints/epoch_0010.pt",
    ("unetplusplus", 20): P / "runs/unetplusplus_full_20261111/checkpoints/epoch_0020.pt",
    ("unetplusplus", 28): P / "runs/unetplusplus_full_20261111/checkpoints/best.pt",
    ("unetplusplus", 30): P / "runs/unetplusplus_full_20261111/checkpoints/last.pt",
    ("deeplabv3plus", 10): P / "runs/deeplabv3plus_full_20261111/checkpoints/epoch_0010.pt",
    ("deeplabv3plus", 20): P / "runs/deeplabv3plus_full_20261111/checkpoints/epoch_0020.pt",
    ("deeplabv3plus", 30): P / "runs/deeplabv3plus_full_20261111/checkpoints/best.pt",
}


def load(ids):
    x = np.stack([np.asarray(Image.open(D / byid[i]["image"]).convert("RGB")) for i in ids])
    y = np.stack([np.asarray(Image.open(D / byid[i]["mask"])) for i in ids])
    return x, y


def score(args):
    g, p = args
    return em.jf_score(g, p, labels="hairseg", return_parts=True)


if __name__ == "__main__":
    data = {k: load(v) for k, v in SUB.items()}
    crit = CrossEntropyDiceLoss(); mean = IMAGENET_MEAN.unsqueeze(0).cuda(); std = IMAGENET_STD.unsqueeze(0).cuda()
    rows = []
    pool = Pool(3)
    for (model_name, ep), path in CKS.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["config"]["model_name"] == model_name and int(ck["epoch"]) == ep, (path, ck["epoch"])
        m = build_model(model_name, encoder_weights=None).cuda().eval(); m.load_state_dict(ck["model"]); del ck
        for split, (x, y) in data.items():
            t = time.time(); losses = []; preds = np.empty(y.shape, bool)
            with torch.inference_mode():
                for s in range(0, len(x), 4):
                    xb = (torch.from_numpy(x[s:s + 4]).permute(0, 3, 1, 2).float().cuda() / 255 - mean) / std
                    yb = torch.from_numpy(y[s:s + 4].astype(np.int64)).cuda()
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        lo = m(xb)
                    losses.append(float(crit(lo.float(), yb)) * len(xb))
                    preds[s:s + 4] = (lo.argmax(1) == 2).cpu().numpy()
            sc = pool.map(score, list(zip(y, preds)), chunksize=50)
            r = {"model": model_name, "epoch": ep, "split": split, "n": len(x), "loss_ce_dice": sum(losses) / len(x),
                 "jf": statistics.fmean(s[0] for s in sc), "j": statistics.fmean(s[1] for s in sc), "f": statistics.fmean(s[2] for s in sc),
                 "seconds": round(time.time() - t, 1)}
            rows.append(r); print(json.dumps(r), flush=True)
        del m; torch.cuda.empty_cache()
    with open(OUT / "convergence_probe.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump({"train_subset_ids_sha": __import__("hashlib").sha256("\n".join(SUB["train2000"]).encode()).hexdigest(),
               "train_subset_composition": {s: sum(byid[i]["source"] == s for i in SUB["train2000"]) for s in ("celebamask-hq", "lapa")},
               "note": "Train measured without augmentation, evaluation preprocessing; loss = CE+Dice (batch 4 Dice), fp16 forward"},
              open(OUT / "probe_meta.json", "w"), indent=1)
