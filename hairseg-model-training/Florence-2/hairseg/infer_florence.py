"""Florence-2 zero-shot 머리카락 분할 (val 전용). 지시: <REFERRING_EXPRESSION_SEGMENTATION> + "hair" → 다각형 → 512 마스크.

순서: val에서 출처 비율대로 뽑은 --first 장(seed 고정)을 먼저, 이어서 나머지. --first 장이 끝나면 summary_first.json(예비 점수)
이어 하기: masks/<id>.png가 이미 있으면 건너뜀 (같은 명령을 다시 실행)
저장 (runs/<name>/): masks/<id>.png(0/255) · timing.csv · summary_first.json · summary.json(전체·출처별·어려운 경우) · eval/ · preview/
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/home/azureuser/workspace/ext/hf")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from transformers import AutoProcessor, Florence2ForConditionalGeneration  # noqa: E402

sys.path.insert(0, "/home/azureuser/workspace")
import eval_methods as em  # noqa: E402

from common import HAIR, IGNORE, contour_preview, items, read_image, read_mask, save_mask_png  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--repo", default="florence-community/Florence-2-large")
ap.add_argument("--prompt", default="hair")
ap.add_argument("--beams", type=int, default=3)
ap.add_argument("--first", type=int, default=200, help="먼저 처리할 표본 수 (출처 비율 유지)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-preview", type=int, default=12)
ap.add_argument("--bs", type=int, default=8, help="한 번에 생성할 사진 수 (결과에는 영향 없음, 속도만)")
a = ap.parse_args()
TASK = "<REFERRING_EXPRESSION_SEGMENTATION>"
dev = "cuda"
out = Path("/home/azureuser/workspace/runs") / a.name
(out / "masks").mkdir(parents=True, exist_ok=True)
(out / "preview").mkdir(exist_ok=True)
args_p = out / "args.json"
if args_p.exists():
    old = json.loads(args_p.read_text())
    assert all(old[k] == getattr(a, k) for k in ("repo", "prompt", "beams", "first", "seed")), f"이어 하기 인자가 처음과 다름: {old}"
else:
    args_p.write_text(json.dumps(vars(a), indent=1))

its = items("val")
rng = random.Random(a.seed)
by_src = {}
for it in its:
    by_src.setdefault(it["row"]["source"], []).append(it)
first = []
for src, lst in sorted(by_src.items()):
    first += rng.sample(lst, round(a.first * len(lst) / len(its)))
first_ids = {it["id"] for it in first}
order = first + [it for it in its if it["id"] not in first_ids]
assert len(order) == len(its) == len({it["id"] for it in order})

proc = AutoProcessor.from_pretrained(a.repo)
model = Florence2ForConditionalGeneration.from_pretrained(a.repo, dtype=torch.float16).to(dev).eval()


def predict_batch(imgs):
    """사진 여러 장 → [(머리카락 마스크, 다각형 점 수, 생성 토큰 수)]. 지시문이 같아 패딩 없음"""
    inp = proc(text=[TASK + a.prompt] * len(imgs), images=[Image.fromarray(i) for i in imgs], return_tensors="pt").to(dev, torch.float16)
    ids = model.generate(**inp, max_new_tokens=1024, num_beams=a.beams, do_sample=False)
    txts = proc.batch_decode(ids, skip_special_tokens=False)
    pad = proc.tokenizer.pad_token_id
    res = []
    for img, txt, row in zip(imgs, txts, ids):
        H, W = img.shape[:2]
        polys = proc.post_process_generation(txt, task=TASK, image_size=(W, H))[TASK]["polygons"]
        m = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(m)
        npts = 0
        for obj in polys:
            for p in obj:
                if len(p) >= 6:
                    d.polygon(p, fill=1)
                    npts += len(p) // 2
        res.append((np.asarray(m) > 0, npts, int((row != pad).sum())))
    return res


def score(sub, fname):
    rows = []
    for it in sub:
        gt = read_mask(it["mask"])
        pred = np.asarray(Image.open(out / "masks" / f"{it['id']}.png")) > 127
        jf, j, f = em.jf_score(gt, pred, labels="hairseg", return_parts=True)
        rows.append({"id": it["id"], "row": it["row"], "jf": jf, "j": j, "f": f})

    def group(sel):
        v = [r for r in rows if sel(r["row"])]
        return {"n": len(v), **{k: float(np.mean([r[k] for r in v])) for k in ("jf", "j", "f")}} if v else None
    S = {"n": len(rows), "all": group(lambda r: True), "celebamask-hq": group(lambda r: r["source"] == "celebamask-hq"),
         "lapa": group(lambda r: r["source"] == "lapa"),
         "celeba_hard(tags)": group(lambda r: r["source"] == "celebamask-hq" and r["tags"]),
         "celeba_easy(no tags)": group(lambda r: r["source"] == "celebamask-hq" and not r["tags"])}
    (out / fname).write_text(json.dumps(S, ensure_ascii=False, indent=1))
    print(fname, json.dumps(S, ensure_ascii=False), flush=True)


tpath = out / "timing.csv"
new_t = not tpath.exists()
tf = open(tpath, "a", newline="")
tw = csv.DictWriter(tf, ["id", "e2e_ms", "n_points", "n_tokens"])
if new_t:
    tw.writeheader()
nprev = len(list((out / "preview").glob("*.png")))
done = lambda it: (out / "masks" / f"{it['id']}.png").exists()   # noqa: E731
with torch.no_grad():
    for part in (first, order[len(first):]):       # 표본을 먼저 끝내고 예비 점수, 그다음 나머지
        todo = [it for it in part if not done(it)]
        for b in range(0, len(todo), a.bs):
            chunk = todo[b:b + a.bs]
            t0 = time.perf_counter()
            imgs = [read_image(it["image"]) for it in chunk]
            outs = predict_batch(imgs)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000 / len(chunk)     # 배치 시간을 장 수로 나눈 처리량 기준
            for it, img, (hair, npts, ntok) in zip(chunk, imgs, outs):
                assert hair.shape == img.shape[:2]
                save_mask_png(out / "masks" / f"{it['id']}.png", np.where(hair, 255, 0).astype(np.uint8))
                tw.writerow({"id": it["id"], "e2e_ms": round(ms, 1), "n_points": npts, "n_tokens": ntok})
                if nprev < a.n_preview:
                    gt = read_mask(it["mask"])
                    v = gt != IGNORE
                    Image.fromarray(contour_preview(img, (gt == HAIR) & v, hair & v)).save(out / "preview" / f"{it['id']}.png")
                    nprev += 1
            tf.flush()
            n_done = sum(done(it) for it in order)
            print(f"{n_done}/{len(order)} · {ms:.0f} ms/장", flush=True)
        if part is first and not (out / "summary_first.json").exists():
            assert all(done(it) for it in first)
            score(first, "summary_first.json")
tf.close()

res = em.evaluate_folder(str(out / "masks"), data=em.hairseg("val"), name=a.name, out_dir=str(out / "eval"))
per = {r["id"]: r for r in res["per_image"]}
meta = {it["id"]: it["row"] for it in its}


def group(sel):
    v = [per[i] for i in per if sel(meta[i])]
    return {"n": len(v), **{k: float(np.mean([r[k] for r in v])) for k in ("jf", "j", "f")}} if v else None


T = list(csv.DictReader(open(tpath)))
S = {"name": a.name, "model": a.repo, "prompt": a.prompt, "beams": a.beams, "split": "val", "n": res["n"],
     "all": {"jf": res["jf"], "j": res["j"], "f": res["f"]},
     "celebamask-hq": group(lambda r: r["source"] == "celebamask-hq"), "lapa": group(lambda r: r["source"] == "lapa"),
     "celeba_hard(tags)": group(lambda r: r["source"] == "celebamask-hq" and r["tags"]),
     "celeba_easy(no tags)": group(lambda r: r["source"] == "celebamask-hq" and not r["tags"]),
     "e2e_ms_mean": float(np.mean([float(r["e2e_ms"]) for r in T[10:]])),
     "empty_masks": sum(1 for r in T if int(r["n_points"]) == 0), "eval_dir": res["run_dir"]}
(out / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
print(json.dumps(S, ensure_ascii=False, indent=1))
