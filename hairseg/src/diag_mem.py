"""OOM 진단: 1스텝을 메모리 기록과 함께 돌려 (1) 학습 파라미터 위치 (2) vision 출력의 requires_grad
(3) OOM 시점 큰 할당과 그 호출 위치를 보여준다.  사용: python diag_mem.py [config]"""
import os
import pickle
import sys
from collections import Counter, defaultdict

REPO = "/home/azureuser/workspace/SAM3_LoRA"
OUT = "/home/azureuser/workspace/outputs/diag"
os.makedirs(OUT, exist_ok=True)
os.chdir(REPO)
sys.path.insert(0, REPO)
import torch  # noqa: E402
import yaml  # noqa: E402

cfg = sys.argv[1] if len(sys.argv) > 1 else "configs/hairseg_light.yaml"
c = yaml.safe_load(open(cfg))
c["training"].update(max_steps=1, save_every_steps=0, stop_at=None)
c["output"]["output_dir"] = OUT
tmp = os.path.join(OUT, "diag.yaml")
yaml.safe_dump(c, open(tmp, "w"))

import train_sam3_lora_native as T  # noqa: E402

trainer = T.SAM3TrainerNative(tmp, multi_gpu=False)
m = trainer.model
print("\n== 학습 파라미터가 있는 최상위 모듈")
cnt = Counter()
for n, p in m.named_parameters():
    if p.requires_grad:
        cnt[".".join(n.split(".")[:2])] += p.numel()
for k, v in cnt.most_common():
    print(f"  {k:45s} {v:,}")
print(f"  모델 가중치 메모리: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

# vision backbone 출력이 그래프에 들어가는지 forward hook으로 확인
def hook(mod, inp, out):
    def any_grad(o):
        if torch.is_tensor(o):
            return o.requires_grad
        if isinstance(o, dict):
            return any(any_grad(v) for v in o.values())
        if isinstance(o, (list, tuple)):
            return any(any_grad(v) for v in o)
        return False
    print(f"  [hook] {mod.__class__.__name__} 출력 requires_grad={any_grad(out)} · 그 시점 메모리 {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

bb = m.backbone
for name in ("vision_backbone", "language_backbone"):
    if hasattr(bb, name):
        getattr(bb, name).register_forward_hook(hook)
for name in ("transformer", "segmentation_head", "dot_prod_scoring"):
    if hasattr(m, name):
        getattr(m, name).register_forward_hook(hook)

torch.cuda.memory._record_memory_history(max_entries=200000)
try:
    trainer.train()
    print("1스텝 성공")
except torch.OutOfMemoryError as e:
    print("OOM:", str(e)[:120])
snap = torch.cuda.memory._snapshot()
torch.cuda.memory._record_memory_history(enabled=None)
pickle.dump(snap, open(os.path.join(OUT, "snapshot.pickle"), "wb"))
print(f"최대 할당 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

# OOM 시점 살아 있는 블록을 호출 위치(저장소 코드 프레임)별로 합산
print("\n== OOM 시점 살아 있는 메모리, 호출 위치별 상위 15")
agg = defaultdict(int)
for seg in snap["segments"]:
    for b in seg["blocks"]:
        if b["state"] != "active_allocated":
            continue
        frames = b.get("frames") or []
        loc = next((f"{os.path.relpath(f['filename'], REPO)}:{f['line']} {f['name']}" for f in frames
                    if f["filename"].startswith(REPO + "/sam3") or f["filename"].startswith(REPO + "/lora")), "?")
        agg[loc] += b["size"]
for loc, s in sorted(agg.items(), key=lambda x: -x[1])[:15]:
    print(f"  {s / 2**30:6.2f} GiB  {loc}")

# 실패한 할당(3.21GiB)의 호출 스택
print("\n== 가장 큰 단일 alloc 이벤트 상위 5 (OOM 포함)")
evs = [e for e in snap["device_traces"][0] if e["action"] in ("alloc", "oom")]
for e in sorted(evs, key=lambda e: -e.get("size", 0))[:5]:
    fr = [f"{os.path.relpath(f['filename'], REPO)}:{f['line']} {f['name']}" for f in (e.get("frames") or [])
          if f["filename"].startswith(REPO)][:6]
    print(f"  {e['action']} {e.get('size', 0) / 2**30:.2f} GiB")
    for f in fr:
        print("      ", f)
