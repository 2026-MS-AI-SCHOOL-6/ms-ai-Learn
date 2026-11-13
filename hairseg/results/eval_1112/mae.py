"""모델별 MAE (머리카락 확률 vs 정답 0/1, 무시 255 제외, 사진별 평균의 평균): 학습 사진 1,000장(증강 없음) vs val 1,000장"""
import json, random, numpy as np, torch, sys
sys.path.insert(0, "/home/azureuser/workspace/hairseg")
from common import load_model, rows, read_pair, predict_logits, HAIR, IGNORE
O = "/home/azureuser/outputs"
tr = rows("train"); random.Random(0).shuffle(tr)
sets = {"train": [read_pair(r) for r in tr[:1000]], "val": [read_pair(r) for r in rows("val")]}
cks = [("B2", "b2/best.pt"), ("A", "b2_bw/best.pt"), ("B3", "b3/best.pt"), ("AUG", "b2_aug/last.pt")]
out = {}
for name, ck in cks:
    m = load_model(f"{O}/{ck}"); ep = torch.load(f"{O}/{ck}", map_location="cpu")["epoch"]
    out[name] = {"ckpt": ck, "epoch": int(ep) + 1}
    for s, data in sets.items():
        v = []
        for img, gt in data:
            p = torch.softmax(predict_logits(m, img), 0)[HAIR].cpu().numpy()
            ok = gt != IGNORE
            v.append(float(np.abs(p[ok] - (gt[ok] == HAIR)).mean()))
        out[name][s] = float(np.mean(v))
    print(name, out[name], flush=True)
    json.dump(out, open(f"{O}/eval_1112/mae.json", "w"), indent=1)
