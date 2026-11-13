"""F1: Sapiens2-seg-0.4B 백본 고정, 헤드만 3클래스(배경 0·얼굴 1·머리카락 2)로 학습.

입력: pad43(위아래 회색 패딩 4:3) → --size (기본 512×384). 학습·검증이 sapiens_seg.prep_np 하나를 공유.
증강: data.HairSegDataset(augment=True)와 같음 (512에서 사진·마스크 함께 변환한 뒤 prep_np)
손실: CE(ignore_index=255), 모델 출력 해상도(--size)에서
검증: 매 --val-every 스텝 val 전체를 512로 되돌려 eval_methods.jf_score. 최고 val J&F는 best.pt(헤드 가중치만)
이어 학습: 매 --ckpt-every 스텝 resume.pt(헤드·옵티마이저·스케줄러·GradScaler·스텝·최고점·RNG·데이터 순서 위치)를 원자적으로 저장.
  끊기면 같은 인자에 --resume 을 붙여 다시 실행 → 끊긴 마지막 resume.pt 스텝부터 이어 간다 (인자가 다르면 멈춤)
  데이터 순서는 (seed, 에폭)으로 정한 순열이라 이어 가도 같은 순서. 증강의 무작위성만 원래부터 재현되지 않는다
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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/home/azureuser/workspace")
import eval_methods as em  # noqa: E402

import sapiens_seg as ss  # noqa: E402
from common import HAIR, IGNORE, contour_preview, items, read_image, read_mask  # noqa: E402
from data import HairSegDataset, worker_init  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--size", default="512,384", help="H,W (4:3 세로)")
ap.add_argument("--steps", type=int, default=2500)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--val-every", type=int, default=500)
ap.add_argument("--val-limit", type=int, default=0)
ap.add_argument("--log-every", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ckpt-every", type=int, default=250, help="resume.pt 저장 간격(스텝). val 시점에도 저장")
ap.add_argument("--resume", action="store_true", help="runs/<name>/resume.pt 에서 이어 학습")
a = ap.parse_args()
SIZE = tuple(int(v) for v in a.size.split(","))
assert SIZE[0] * 3 == SIZE[1] * 4 and SIZE[0] % 16 == 0 and SIZE[1] % 16 == 0, "4:3 세로, 16의 배수"

torch.manual_seed(a.seed)
dev = torch.device("cuda")
out = Path("/home/azureuser/workspace/runs") / a.name
RUN_KEYS = [k for k in vars(a) if k not in ("resume", "workers", "log_every", "ckpt_every")]   # 결과를 바꾸는 인자만 비교
if a.resume:
    assert (out / "resume.pt").is_file(), f"이어 갈 체크포인트가 없습니다: {out / 'resume.pt'}"
    saved = json.loads((out / "args.json").read_text())
    diff = {k: (saved.get(k), getattr(a, k)) for k in RUN_KEYS if saved.get(k) != getattr(a, k)}
    assert not diff, f"처음 실행과 인자가 다릅니다 (저장값, 지금값): {diff}"
else:
    out.mkdir(parents=True, exist_ok=False)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
log = open(out / "log.jsonl", "a")


def emit(d):
    log.write(json.dumps(d, ensure_ascii=False) + "\n")
    log.flush()
    print(json.dumps(d, ensure_ascii=False), flush=True)


class SapDS(Dataset):
    def __init__(self):
        self.base = HairSegDataset("train", augment=True)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, m, _ = self.base.load(i)          # 512에서 사진·마스크 함께 증강
        x, mm, _ = ss.prep_np(img, SIZE, m)
        assert set(np.unique(mm).tolist()) <= {0, 1, 2, IGNORE}
        return torch.from_numpy(x), torch.from_numpy(mm.astype(np.int64))


class EpochSampler(torch.utils.data.Sampler):
    """에폭마다 (seed, 에폭)으로 정한 순열. start 이후 위치부터 내보내 이어 학습 때 같은 순서를 유지"""
    def __init__(self, n, seed):
        self.n, self.seed, self.epoch, self.start = n, seed, 0, 0

    def set_epoch(self, epoch, start=0):
        self.epoch, self.start = epoch, start

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 100003 + self.epoch)
        return iter(torch.randperm(self.n, generator=g)[self.start:].tolist())

    def __len__(self):
        return self.n - self.start


net = ss.load_3cls().to(dev)
for p in net.backbone.parameters():
    p.requires_grad = False
net.backbone.eval()
head = net.decode_head
params = [p for p in head.parameters()]
ds = SapDS()
sampler = EpochSampler(len(ds), a.seed)
dl = DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=a.workers, worker_init_fn=worker_init,
                pin_memory=True, drop_last=True)   # sampler 위치가 에폭마다 바뀌므로 persistent_workers는 쓰지 않음
STEPS_PER_EPOCH = len(ds) // a.bs
val_items = items("val")[:a.val_limit] if a.val_limit else items("val")
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / a.warmup if s < a.warmup else 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))
scaler = torch.amp.GradScaler("cuda")


@torch.no_grad()
def predict_hair(img):
    x, _, pad = ss.prep_np(img, SIZE)
    with torch.autocast("cuda", dtype=torch.float16):
        logits = net(torch.from_numpy(x)[None].to(dev))
    logits = ss.from_logits(logits.float(), pad, img.shape[:2])
    return (logits.argmax(1)[0] == HAIR).cpu().numpy()


@torch.no_grad()
def validate(step):
    head.eval()
    per, pdir = [], out / "preview" / f"step{step:06d}"
    for k, it in enumerate(val_items):
        img, gt = read_image(it["image"]), read_mask(it["mask"])
        hair = predict_hair(img)
        jf, j, f = em.jf_score(gt, hair, labels="hairseg", return_parts=True)
        per.append({"id": it["id"], "source": it["row"]["source"], "jf": jf, "j": j, "f": f})
        if k < 6:
            from PIL import Image
            pdir.mkdir(parents=True, exist_ok=True)
            v = gt != IGNORE
            Image.fromarray(contour_preview(img, (gt == HAIR) & v, hair & v)).save(pdir / f"{it['id']}.png")
    head.train()
    res = {"step": step, "n": len(per), **{k: float(np.mean([p[k] for p in per])) for k in ("jf", "j", "f")}}
    for src in sorted({p["source"] for p in per}):
        res[f"jf_{src}"] = float(np.mean([p["jf"] for p in per if p["source"] == src]))
    return res, per


def save_resume():   # 임시 파일에 쓴 뒤 이름 바꾸기 → 저장 도중 꺼져도 이전 resume.pt는 온전
    st = {"step": step, "best": best, "elapsed_s": prev_elapsed + time.time() - t0, "head": head.state_dict(),
          "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
          "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all()}
    tmp = out / "resume.pt.tmp"
    torch.save(st, tmp)
    tmp.replace(out / "resume.pt")


best, step, prev_elapsed = -1.0, 0, 0.0
if a.resume:
    st = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
    head.load_state_dict(st["head"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    scaler.load_state_dict(st["scaler"])
    torch.set_rng_state(st["rng_torch"])
    torch.cuda.set_rng_state_all(st["rng_cuda"])
    step, best, prev_elapsed = st["step"], st["best"], st["elapsed_s"]
    assert sched.last_epoch == step, (sched.last_epoch, step)
    emit({"event": "resume", "step": step, "best_jf": best, "lr": opt.param_groups[0]["lr"], "elapsed_min": round(prev_elapsed / 60, 2)})
else:
    emit({"event": "start", "head_params_M": sum(p.numel() for p in params) / 1e6, "size": SIZE, "train": len(ds), "val": len(val_items)})
t0 = time.time()
torch.cuda.reset_peak_memory_stats()
head.train()
while step < a.steps:
    sampler.set_epoch(step // STEPS_PER_EPOCH, (step % STEPS_PER_EPOCH) * a.bs)
    for x, m in dl:
        ts = time.time()
        x, m = x.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            feat = net.backbone(x)[-1]
        with torch.autocast("cuda", dtype=torch.float16):
            logits = head(feat.float())
        assert logits.shape[2:] == m.shape[1:], (logits.shape, m.shape)
        loss = F.cross_entropy(logits.float(), m, ignore_index=IGNORE)
        assert torch.isfinite(loss), f"loss가 유한하지 않음 (step {step})"
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        torch.cuda.synchronize()
        step += 1
        if step % a.log_every == 0 or step == 1:
            emit({"step": step, "loss": round(loss.item(), 4), "lr": opt.param_groups[0]["lr"], "step_s": round(time.time() - ts, 3),
                  "elapsed_min": round((prev_elapsed + time.time() - t0) / 60, 2), "vram_alloc_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  "vram_reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2)})
        if step % a.val_every == 0 or step == a.steps:
            res, per = validate(step)
            ck = {"step": step, "arch": "sapiens2-0.4b-head3", "size": SIZE, "head": head.state_dict(), "val": res}
            torch.save(ck, out / "last.pt")
            if res["jf"] > best:
                best = res["jf"]
                torch.save(ck, out / "best.pt")
                (out / "best_per_image.json").write_text(json.dumps(per))
            emit({"event": "val", **res, "best_jf": best})
        if step % a.ckpt_every == 0 or step % a.val_every == 0 or step == a.steps:
            save_resume()
        if step >= a.steps:
            break
emit({"event": "done", "steps": step, "best_jf": best, "minutes": round((prev_elapsed + time.time() - t0) / 60, 2)})
