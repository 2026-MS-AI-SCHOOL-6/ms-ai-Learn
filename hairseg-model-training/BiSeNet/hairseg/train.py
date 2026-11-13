"""BiSeNet 파인튜닝: 공개 19클래스 가중치 → 배경 0·얼굴 1·머리카락 2 (2a: 출력 층은 배경·피부·머리카락 줄에서 출발).

손실: CrossEntropy(ignore_index=255)를 주 출력 + 보조 출력 2개에 각각 걸어 더함 (공개 코드와 같은 3출력 구조)
검증: val에서 argmax == 2 → eval_methods.jf_score (J, ±3px F, J&F). 최고 val J&F 체크포인트를 best.pt로 따로 저장
기록: 스텝별 loss·시간, 최대 VRAM (allocated·reserved 둘 다), 검증 때 예측 겹쳐 보기 PNG
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, "/home/azureuser/workspace")
import eval_methods as em  # noqa: E402

from bisenet import ROWS_3CLS, load_public, load_public_hr  # noqa: E402
from common import HAIR, IGNORE, contour_preview, items, preprocess, read_image, read_mask  # noqa: E402
from data import HairSegDataset, worker_init  # noqa: E402
from losses import boundary_weight  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--arch", default="bisenet", choices=["bisenet", "hr"], help="hr = 고해상도 정제 헤드(H)")
ap.add_argument("--weights", default="/home/azureuser/workspace/ext/weights/bisenet_79999_iter.pth")
ap.add_argument("--steps", type=int, default=10000, help="총 스텝 (20에폭 ≈ 10000 @ 배치 16)")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--val-every", type=int, default=500)
ap.add_argument("--val-limit", type=int, default=0, help="0이면 val 1,000장 전부")
ap.add_argument("--log-every", type=int, default=10)
ap.add_argument("--n-preview", type=int, default=6)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bw", type=float, default=1.0, help="경계 가중치: 정답 머리카락 경계 띠 픽셀의 손실 배수 (1 = 끔)")
ap.add_argument("--br", type=int, default=3, help="경계 띠 반지름 px (채점 허용 오차 3px과 맞춤)")
a = ap.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = torch.device("cuda")
out = Path("/home/azureuser/workspace/runs") / a.name
out.mkdir(parents=True, exist_ok=False)
(out / "args.json").write_text(json.dumps(vars(a), indent=1))
log = open(out / "log.jsonl", "a")


def emit(d):
    log.write(json.dumps(d, ensure_ascii=False) + "\n")
    log.flush()
    print(json.dumps(d, ensure_ascii=False), flush=True)


net = (load_public_hr(a.weights) if a.arch == "hr" else load_public(a.weights, rows=ROWS_3CLS)).to(dev)
train_ds = HairSegDataset("train", augment=True)
dl = DataLoader(train_ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, worker_init_fn=worker_init,
                pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
val_items = items("val")
if a.val_limit:
    val_items = val_items[:a.val_limit]
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / a.warmup if s < a.warmup else 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))
scaler = torch.amp.GradScaler("cuda")


@torch.no_grad()
def validate(step):
    net.eval()
    per, prev_dir = [], out / "preview" / f"step{step:06d}"
    for k, it in enumerate(val_items):
        img, gt = read_image(it["image"]), read_mask(it["mask"])
        x = preprocess(img)[None].to(dev)                       # 학습과 같은 전처리 함수
        with torch.autocast("cuda", dtype=torch.float16):
            logit = net(x, aux=False)
        pred = logit.float().argmax(1)[0].cpu().numpy()
        assert pred.shape == gt.shape
        hair = pred == HAIR
        jf, j, f = em.jf_score(gt, hair, labels="hairseg", return_parts=True)
        per.append({"id": it["id"], "source": it["row"]["source"], "jf": jf, "j": j, "f": f})
        if k < a.n_preview:
            prev_dir.mkdir(parents=True, exist_ok=True)
            from PIL import Image
            valid = gt != IGNORE    # 미리보기에서 무시 영역의 선은 그리지 않음 (표시만, 점수와 무관)
            Image.fromarray(contour_preview(img, (gt == HAIR) & valid, hair & valid)).save(prev_dir / f"{it['id']}.png")
    net.train()
    res = {"step": step, "n": len(per)}
    for key in ("jf", "j", "f"):
        res[key] = float(np.mean([p[key] for p in per]))
    for src in sorted({p["source"] for p in per}):
        res[f"jf_{src}"] = float(np.mean([p["jf"] for p in per if p["source"] == src]))
    return res, per


emit({"event": "start", "params_M": sum(p.numel() for p in net.parameters()) / 1e6, "train": len(train_ds), "val": len(val_items)})
best, step, t0 = -1.0, 0, time.time()
torch.cuda.reset_peak_memory_stats()
net.train()
while step < a.steps:
    for x, m, _ in dl:
        ts = time.time()
        x, m = x.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
        assert set(torch.unique(m).tolist()) <= {0, 1, 2, IGNORE}
        with torch.autocast("cuda", dtype=torch.float16):
            outs = net(x)
        if a.bw != 1.0:   # 주 출력에만 경계 가중 CE, 보조 출력 2개는 일반 CE
            w = boundary_weight(m, a.br, a.bw)
            ce = F.cross_entropy(outs[0].float(), m, ignore_index=IGNORE, reduction="none")
            losses = [(ce * w).sum() / w.sum().clamp_min(1)] + [F.cross_entropy(o.float(), m, ignore_index=IGNORE) for o in outs[1:]]
        else:
            losses = [F.cross_entropy(o.float(), m, ignore_index=IGNORE) for o in outs]
        loss = sum(losses)
        assert torch.isfinite(loss), f"loss가 유한하지 않음 (step {step})"
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        torch.cuda.synchronize()
        step += 1
        if step % a.log_every == 0 or step == 1:
            emit({"step": step, "loss": round(loss.item(), 4), "loss_main": round(losses[0].item(), 4), "lr": opt.param_groups[0]["lr"],
                  "step_s": round(time.time() - ts, 3), "elapsed_min": round((time.time() - t0) / 60, 2),
                  "vram_alloc_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  "vram_reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2)})
        if step % a.val_every == 0 or step == a.steps:
            res, per = validate(step)
            torch.save({"step": step, "arch": a.arch, "model": net.state_dict(), "val": res}, out / "last.pt")
            if res["jf"] > best:
                best = res["jf"]
                torch.save({"step": step, "arch": a.arch, "model": net.state_dict(), "val": res}, out / "best.pt")
                (out / "best_per_image.json").write_text(json.dumps(per))
            emit({"event": "val", **res, "best_jf": best})
        if step >= a.steps:
            break
emit({"event": "done", "steps": step, "best_jf": best, "minutes": round((time.time() - t0) / 60, 2)})
