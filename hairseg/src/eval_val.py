"""SAM3(+LoRA) 머리카락 val 채점 — 팀 eval_methods.py로 채점한다 (2026-11-11 계획).

1) infer: 모델을 val 사진에 돌려 머리카락 확률 지도(원본, 좌우 반전)를 캐시에 저장
   python eval_val.py infer --name zeroshot                         # 제로샷 (LoRA 없음, 반전 생략)
   python eval_val.py infer --name lora --lora OUT/lora_latest.pt --flip
2) score: 캐시에서 변형별 이진 마스크를 만들어 em.evaluate_folder로 채점, 표 출력
   python eval_val.py score --runs zeroshot lora
3) overlay: 겹침 이미지 저장
   python eval_val.py overlay --run lora --n 5

확률 지도 규칙: 프롬프트 "hair", 점수(presence 포함) > 0.5인 인스턴스 마스크 확률의 픽셀별 max. 0.5 이상 = 머리카락.
TTA: 원본과 반전(다시 뒤집음)의 확률 평균. Guided Filter: 흑백 사진을 안내로 r=4, eps=1e-2 적용 후 0.5로 자름.
SAM3_LoRA 저장소 폴더에서 import하므로 저장소의 sam3가 쓰인다 (팀 ~/sam3 아님).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO = Path("/home/azureuser/workspace/SAM3_LoRA")
WS = Path("/home/azureuser/workspace")
DATA = Path("/mnt/hairseg-v1-10k")
CACHE = WS / "outputs" / "prob_cache"
sys.path.insert(0, str(WS))
import eval_methods as em  # noqa: E402


def split_rows(split="val", sample=None, seed=42, allow_test=False):
    """manifest에서 split 행을 id 순으로. sample이면 시드 고정 무작위 sample장 (id 순 유지).
    test는 기본으로 막는다. 최종 조합을 고른 뒤 1회 채점(4단계)에서만 allow_test=True로 연다"""
    if split == "test" and not allow_test:
        raise SystemExit("test는 최종 조합 확정 후 1회만 (allow_test=True로만 열림)")
    rows = sorted([r for r in csv.DictReader(open(DATA / "manifest.csv", encoding="utf-8")) if r["split"] == split],
                  key=lambda r: r["id"])
    if sample:
        pick = np.sort(np.random.default_rng(seed).choice(len(rows), sample, replace=False))
        rows = [rows[i] for i in pick]
    return rows


def val_rows():
    return split_rows("val")


# ---------------------------------------------------------------- 추론

def build_model(lora_path=None, config=None):
    os.chdir(REPO)                       # bpe_path가 상대 경로
    sys.path.insert(0, str(REPO))
    import torch
    import yaml
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(device="cuda", compile=False, load_from_HF=True,
                                   bpe_path="sam3/assets/bpe_simple_vocab_16e6.txt.gz", eval_mode=True)
    if lora_path:
        from lora_layers import LoRAConfig, apply_lora_to_model, load_lora_weights
        c = yaml.safe_load(open(config))["lora"]
        model = apply_lora_to_model(model, LoRAConfig(
            rank=c["rank"], alpha=c["alpha"], dropout=0.0, target_modules=c["target_modules"],
            **{k: c[k] for k in c if k.startswith("apply_to_")}))
        sd = torch.load(lora_path, map_location="cpu")
        unmatched = set(sd) - set(model.state_dict())
        if not sd or unmatched:                              # strict=False라 안 맞으면 조용히 무시되므로 직접 확인
            raise RuntimeError(f"LoRA 키 {len(sd)}개 중 {len(unmatched)}개가 모델과 안 맞음 (예: {sorted(unmatched)[:3]})")
        load_lora_weights(model, lora_path)
        print(f"LoRA 텐서 {len(sd)}개 모두 모델 키와 일치")
    model.to("cuda").eval()
    return Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.5)


def prob_map(proc, pil, prompt="hair"):
    import torch
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        st = proc.set_image(pil)
        st = proc.set_text_prompt(prompt, st)
    m = st["masks_logits"]                                   # (N, 1, H, W) 확률 (sigmoid 적용됨)
    if m.shape[0] == 0:
        return np.zeros((pil.height, pil.width), np.float32)
    return m.float().amax(0)[0].cpu().numpy()


def cmd_infer(a):
    rows = split_rows(a.split, a.sample, a.seed, allow_test=a.allow_test)
    out_chk = CACHE / a.name
    if a.split == "test" and out_chk.exists() and any(out_chk.glob("*.npz")):
        raise SystemExit(f"{out_chk}에 이미 test 확률 지도가 있음 — 덮어쓰지 않고 멈춤")
    rows = rows[: a.limit] if a.limit else rows
    out = CACHE / a.name
    out.mkdir(parents=True, exist_ok=True)
    proc = build_model(a.lora, a.config)
    t0 = time.perf_counter()
    for i, r in enumerate(rows, 1):
        f = out / f"{r['id']}.npz"
        if f.exists():
            continue
        pil = Image.open(DATA / r["image"]).convert("RGB")
        p = prob_map(proc, pil)
        arrs = {"p": (p * 255).round().astype(np.uint8)}
        if a.flip:
            arrs["pf"] = (np.fliplr(prob_map(proc, ImageOps.mirror(pil))) * 255).round().astype(np.uint8)
        np.savez_compressed(f, **arrs)
        if i % 50 == 0 or i == len(rows):
            el = time.perf_counter() - t0
            print(f"  {i}/{len(rows)} · {el / i:.2f}s/장 · 남은 {el / i * (len(rows) - i) / 60:.1f}분", flush=True)
    meta = {"name": a.name, "lora": a.lora, "config": a.config, "flip": a.flip, "n": len(rows),
            "split": a.split, "sample": a.sample, "seed": a.seed, "ids": [r["id"] for r in rows],
            "sec_per_image": (time.perf_counter() - t0) / max(len(rows), 1)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print("저장:", out)


# ---------------------------------------------------------------- 후처리·채점

def guided_filter(I, p, r=4, eps=1e-2):
    """He et al. guided filter (흑백 안내). I, p: float32 0~1"""
    k = (2 * r + 1, 2 * r + 1)
    box = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = box(I), box(p)
    cov = box(I * p) - mI * mp
    var = box(I * I) - mI * mI
    A = cov / (var + eps)
    b = mp - A * mI
    return np.clip(box(A) * I + box(b), 0, 1)


def variant_masks(run, rows):
    """캐시 → {변형 이름: {id: bool 마스크}}"""
    d = CACHE / run
    out = {run: {}}
    has_flip = (d / f"{rows[0]['id']}.npz").exists() and "pf" in np.load(d / f"{rows[0]['id']}.npz").files
    if has_flip:
        out[f"{run}+TTA"], out[f"{run}+GF"] = {}, {}
    for r in rows:
        z = np.load(d / f"{r['id']}.npz")
        p = z["p"].astype(np.float32) / 255
        out[run][r["id"]] = p >= 0.5
        if has_flip:
            out[f"{run}+TTA"][r["id"]] = (p + z["pf"].astype(np.float32) / 255) / 2 >= 0.5
            gray = cv2.cvtColor(np.asarray(Image.open(DATA / r["image"]).convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
            out[f"{run}+GF"][r["id"]] = guided_filter(gray, p) >= 0.5
    return out


def cmd_score(a):
    rows = val_rows()
    results = []
    for run in a.runs:
        for vname, masks in variant_masks(run, rows).items():
            md = WS / "outputs" / "pred_masks" / vname
            md.mkdir(parents=True, exist_ok=True)
            for i, m in masks.items():
                Image.fromarray(np.where(m, 255, 0).astype(np.uint8)).save(md / f"{i}.png")
            res = em.evaluate_folder(str(md), data=em.hairseg("val"), name=vname, out_dir=str(WS / "outputs" / "eval_runs"), verbose=False)
            results.append(res)
            print(f"  {vname:<22} J&F {res['jf']:.4f}  J {res['j']:.4f}  F {res['f']:.4f}  ({res['n']}장)", flush=True)
    print("\n| 방법 | J | F | J&F |\n|---|---|---|---|")
    for r in results:
        print(f"| {r['name']} | {r['j']:.4f} | {r['f']:.4f} | {r['jf']:.4f} |")
    if len(results) > 1:
        print("\n같은 사진끼리 비교 (첫 번째 기준):")
        for r in results[1:]:
            em.compare(r["run_dir"], results[0]["run_dir"])
    Path(a.table).write_text(json.dumps(
        [{k: r[k] for k in ("name", "j", "f", "jf", "n", "run_dir")} for r in results], ensure_ascii=False, indent=1))


def cmd_overlay(a):
    rows = val_rows()
    pick = [rows[i] for i in np.random.default_rng(0).choice(len(rows), a.n, replace=False)]
    md = WS / "outputs" / "pred_masks" / a.run
    for k, r in enumerate(pick, 1):
        img = np.asarray(Image.open(DATA / r["image"]).convert("RGB")).astype(np.float32)
        gt = np.asarray(Image.open(DATA / r["mask"]))
        pr = np.asarray(Image.open(md / f"{r['id']}.png")) > 127
        ov = img.copy()
        ov[pr] = 0.5 * ov[pr] + 0.5 * np.array([255, 60, 60])
        g = (gt == 2).astype(np.uint8)
        edge = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        ov[edge] = [60, 255, 60]                             # 초록 선 = 정답 경계
        jf, j, f = em.jf_score(gt, pr, return_parts=True)
        both = np.concatenate([img, ov], 1).astype(np.uint8)
        cv2.putText(both, f"{r['id']}  J&F {jf:.3f} J {j:.3f} F {f:.3f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        p = WS / "outputs" / f"overlay_{a.prefix}{k}_{r['id']}.jpg"
        Image.fromarray(both).save(p, quality=90)
        print("저장:", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("infer")
    p.add_argument("--name", required=True)
    p.add_argument("--lora")
    p.add_argument("--config", default=str(REPO / "configs" / "hairseg_light.yaml"))
    p.add_argument("--flip", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--split", default="val", choices=["val", "train", "test"])
    p.add_argument("--allow_test", action="store_true", help="test는 최종 조합 확정 후 1회 채점(4단계)에서만")
    p.add_argument("--sample", type=int, help="split에서 시드 고정 무작위로 뽑을 장수")
    p.add_argument("--seed", type=int, default=42)
    p = sp.add_parser("score")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--table", default=str(WS / "outputs" / "val_table.json"), help="표를 저장할 json 경로")
    p = sp.add_parser("overlay")
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--prefix", default="", help="파일 이름 앞부분 (예: 6000_ → overlay_6000_1_id.jpg). 기본은 기존 이름")
    a = ap.parse_args()
    {"infer": cmd_infer, "score": cmd_score, "overlay": cmd_overlay}[a.cmd](a)
