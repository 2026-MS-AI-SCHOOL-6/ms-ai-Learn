"""5~8단계 평가. 채택은 val로만 정하고, test는 판정을 파일로 고정한 뒤 한 번에 채점해 보고만 한다.

  python evaluate.py val  --ckpt ~/outputs/b2/best.pt     # val: GF 파라미터 탐색 + 6개 구성 채점 + 채택 판정 → decisions.json
  python evaluate.py test --ckpt ~/outputs/b2/best.pt     # test: decisions.json이 있어야 실행. 6개 구성 모두 채점 → results.md

구성 (장당 시간 = predict 함수 안: 전처리 → 모델 → 후처리, GPU 동기화 포함, 사진 읽기 제외)
  b2               B2 단독 (로짓 원본 크기로 키운 뒤 argmax)
  b2_tta           + 좌우 뒤집기 × 스케일 0.75·1.0·1.25 로짓 평균 (6회 추론)
  b2_gf            B2 단독 + Guided Filter (TTA 없음)
  b2_tta_gf        B2 + TTA + Guided Filter
  b2_tta_psp_fast / b2_tta_psp_full   + CascadePSP (fast=True / False, L=900)
Guided Filter: 머리카락 확률을 회색조 원본 사진으로 필터한 뒤 0.5 문턱.
  r·eps는 구성마다(TTA 없음 / TTA) val에서 r 4개 × eps 4개 = 16조합을 비교해 J&F 최고값을 고르고 decisions.json에 기록.
채택 규칙: 바로 앞 단계(PARENT) 대비 val J&F +0.01 이상 & em.compare 유의(95% 범위가 0 위) & 장당 500ms 이하
최종 조합: 자기와 앞 단계들이 모두 채택된 구성 중 val J&F 최고
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np
import torch

from common import OUT, em, gray01, guided_filter, hair_from_logits, hair_prob, load_model, predict_logits, read_pair, rows

EVAL = f"{OUT}/eval"
GF_R = (2, 4, 8, 16)
GF_EPS = (1e-4, 1e-3, 1e-2, 1e-1)
LIMIT_SEC = 0.5
MIN_GAIN = 0.01
CONFIGS = ["b2", "b2_tta", "b2_gf", "b2_tta_gf", "b2_tta_psp_fast", "b2_tta_psp_full"]
PARENT = {"b2_tta": "b2", "b2_gf": "b2", "b2_tta_gf": "b2_tta", "b2_tta_psp_fast": "b2_tta", "b2_tta_psp_full": "b2_tta"}
LABEL = {"b2": "B2 단독", "b2_tta": "B2 + TTA", "b2_gf": "B2 + Guided Filter (TTA 없음)", "b2_tta_gf": "B2 + TTA + Guided Filter",
         "b2_tta_psp_fast": "B2 + TTA + CascadePSP (fast)", "b2_tta_psp_full": "B2 + TTA + CascadePSP (full)"}


def make_predict(name, model, gf=None, refiner=None):
    def sync(x):
        torch.cuda.synchronize()
        return x

    tta = "_tta" in name
    if name in ("b2", "b2_tta"):
        return lambda img: sync(hair_from_logits(predict_logits(model, img, tta=tta)))
    if name in ("b2_gf", "b2_tta_gf"):
        r, eps = gf[name]

        def f(img):
            p = hair_prob(predict_logits(model, img, tta=tta))
            return sync((guided_filter(gray01(img), p, r, eps) >= 0.5).cpu().numpy())
        return f
    if name.startswith("b2_tta_psp"):
        fast = name.endswith("fast")

        def f(img):
            m = hair_from_logits(predict_logits(model, img, tta=True))
            out = refiner.refine(img, m.astype(np.uint8) * 255, fast=fast, L=900)
            return sync(out >= 128)
        return f
    raise ValueError(name)


def warmup(pred, n=5):
    img, _ = read_pair(rows("val")[0])
    for _ in range(n):
        pred(img)


LIMIT = None      # 연결 확인용 (--limit). 본 실행은 None = 전체
REUSE = False     # --reuse: 같은 ckpt로 이미 끝난 전체 val 채점 폴더가 있으면 다시 쓴다


def find_done(name, split, ckpt):
    """EVAL/split 아래 같은 구성·같은 ckpt·전체 장수의 완료된 실행 폴더 (가장 최근)"""
    want = len(rows(split))
    for d in sorted(glob.glob(f"{EVAL}/{split}/{split}_{name}_2*"), reverse=True):
        try:
            s = json.load(open(f"{d}/summary.json", encoding="utf-8"))
        except FileNotFoundError:
            continue
        meta = f"{d}/run_meta.json"
        ck = json.load(open(meta))["ckpt"] if os.path.exists(meta) else None
        if s["name"] == f"{split}_{name}" and s["n"] == want and s["n_errors"] == 0 and ck in (ckpt, None):
            return s
    return None


def run(name, split, model, ckpt, gf=None, refiner=None):
    if REUSE and LIMIT is None:
        s = find_done(name, split, ckpt)
        if s:
            print(f"[재사용] {name}: {s['run_dir']} (J&F {s['jf']:.4f}, {s['sec_per_image']*1000:.0f} ms)", flush=True)
            return s
    pred = make_predict(name, model, gf, refiner)
    warmup(pred)
    r = em.evaluate(pred, name=f"{split}_{name}", data=em.hairseg(split), out_dir=f"{EVAL}/{split}", batch_size=1, limit=LIMIT)
    json.dump({"ckpt": ckpt, "gf": (gf or {}).get(name)}, open(f"{r['run_dir']}/run_meta.json", "w"))
    return r


def gf_search(model, tta):
    """val에서 r·eps 16조합 비교. 모델 확률은 한 번만 계산해 두고 필터만 바꿔 가며 채점."""
    cache = []
    for r in rows("val")[:LIMIT]:
        img, gt = read_pair(r)
        p = hair_prob(predict_logits(model, img, tta=tta)).half()
        cache.append((img, gt, p))
    res = []
    for r in GF_R:
        for eps in GF_EPS:
            s = [em.jf_score(gt, (guided_filter(gray01(img), p.float(), r, eps) >= 0.5).cpu().numpy(), labels="hairseg") for img, gt, p in cache]
            res.append({"r": r, "eps": eps, "val_jf": float(np.mean(s))})
            print(f"  GF({'TTA' if tta else 'TTA 없음'}) r={r:<2} eps={eps:g}  val J&F {res[-1]['val_jf']:.4f}", flush=True)
    base = float(np.mean([em.jf_score(gt, (p.float() >= 0.5).cpu().numpy(), labels="hairseg") for _, gt, p in cache]))
    del cache
    torch.cuda.empty_cache()
    return res, base


def hard_split(run_dir):
    tags = {r["id"]: r["tags"] for r in csv.DictReader(open("/mnt/hairseg-v1-10k/manifest.csv", encoding="utf-8"))}
    per = list(csv.DictReader(open(f"{run_dir}/per_image.csv", encoding="utf-8")))
    out = {}
    for k, cond in (("hard", lambda t: t != ""), ("easy", lambda t: t == "")):
        sel = [float(r["jf"]) for r in per if cond(tags[r["id"]])]
        out[k] = {"n": len(sel), "jf": float(np.mean(sel)) if sel else None}
    return out


def summary(r):
    return {"jf": r["jf"], "j": r["j"], "f": r["f"], "sec": r["sec_per_image"], "run_dir": r["run_dir"], **hard_split(r["run_dir"])}


def chain_ok(n, res):
    while n in PARENT:
        if not res[n]["adopt"]:
            return False
        n = PARENT[n]
    return True


def cmd_val(a, model):
    from segmentation_refinement import Refiner
    os.makedirs(EVAL, exist_ok=True)
    out = {"ckpt": a.ckpt, "made": time.strftime("%Y-%m-%d %H:%M"),
           "rule": f"앞 단계 대비 val J&F +{MIN_GAIN} 이상 & em.compare 유의(95% 범위가 0 위) & 장당 {LIMIT_SEC*1000:.0f}ms 이하",
           "final_rule": "자기와 앞 단계들이 모두 채택된 구성 중 val J&F 최고",
           "gf_search": {"r": list(GF_R), "eps": list(GF_EPS), "threshold": 0.5, "guide": "회색조 원본 0~1", "input": "머리카락 softmax 확률"}}
    gf, grids = {}, {}
    for name, tta in (("b2_gf", False), ("b2_tta_gf", True)):
        grid, base = gf_search(model, tta)
        best = max(grid, key=lambda g: g["val_jf"])
        gf[name] = [best["r"], best["eps"]]
        grids[name] = {"grid": grid, "no_filter_prob05_jf": base, "chosen": gf[name], "chosen_jf": best["val_jf"]}
    out["gf"], out["gf_grids"] = gf, grids
    res = {}
    for n in ("b2", "b2_tta", "b2_gf", "b2_tta_gf"):
        res[n] = summary(run(n, "val", model, a.ckpt, gf=gf))
    refiner = Refiner(device="cuda:0")
    for n in ("b2_tta_psp_fast", "b2_tta_psp_full"):
        res[n] = summary(run(n, "val", model, a.ckpt, refiner=refiner))
    for n in CONFIGS:
        v = res[n]
        if n in PARENT:
            p = res[PARENT[n]]
            c = em.compare(v["run_dir"], p["run_dir"], verbose=False)
            v["parent"], v["gain"], v["compare"] = PARENT[n], v["jf"] - p["jf"], c["verdict"]
            v["significant"] = bool(c["clear"] and c["diff_jf"] > 0)
            v["pass_gain"], v["pass_sec"] = bool(v["gain"] >= MIN_GAIN), bool(v["sec"] <= LIMIT_SEC)
            v["adopt"] = v["pass_gain"] and v["significant"] and v["pass_sec"]
        else:
            v["adopt"] = True
    cands = [n for n in CONFIGS if chain_ok(n, res)]
    out["final_candidates"] = cands
    out["final"] = max(cands, key=lambda n: res[n]["jf"])
    if "b2_gf" in cands and "b2_tta_gf" in cands:          # 참고: TTA를 GF 위에 얹은 효과
        out["note_tta_gf_vs_gf"] = em.compare(res["b2_tta_gf"]["run_dir"], res["b2_gf"]["run_dir"], verbose=False)["verdict"]
    out["val"] = res
    json.dump(out, open(f"{EVAL}/decisions.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: {kk: v[kk] for kk in ("jf", "j", "f", "sec", "gain", "compare", "adopt") if kk in v} for k, v in res.items()},
                     ensure_ascii=False, indent=1))
    print("GF:", gf, "· 최종:", out["final"])


def cmd_test(a, model):
    from segmentation_refinement import Refiner
    dec = json.load(open(f"{EVAL}/decisions.json", encoding="utf-8"))     # 판정이 먼저 고정돼 있어야 한다
    refiner = Refiner(device="cuda:0")
    res = {}
    for n in CONFIGS:
        res[n] = summary(run(n, "test", model, a.ckpt, gf=dec["gf"], refiner=refiner))
    json.dump(res, open(f"{EVAL}/test_results.json", "w"), ensure_ascii=False, indent=1)
    lines = ["| 구성 | valid J&F | test J | test F | test J&F | 장당 추론 시간 (test) | 채택 |", "|---|---|---|---|---|---|---|",
             "| SAM3 (기준선, zeroshot) | – | 0.867 | 0.688 | 0.777 | – | – |"]
    for n in CONFIGS:
        v, t = dec["val"][n], res[n]
        mark = ("O" if v["adopt"] else "X") + (" (최종)" if n == dec["final"] else "")
        lines.append(f"| {LABEL[n]} | {v['jf']:.3f} | {t['j']:.3f} | {t['f']:.3f} | {t['jf']:.3f} | {t['sec']*1000:.0f} ms | {mark} |")
    lines += ["", "- zeroshot: SAM3 test 점수(학습 없음). SegFormer-B2는 사전학습(ADE20K)에 머리카락 클래스가 없어 출력층을 새로 만들었으므로 제로샷 점수를 낼 수 없음.",
              f"- Guided Filter (r, eps): " + ", ".join(f"{LABEL[k]} = {tuple(v)}" for k, v in dec["gf"].items()) + " — val 16조합 중 최고",
              f"- 채택 규칙: {dec['rule']}. 최종 조합: {LABEL[dec['final']]}",
              "- 채택은 val로만 정했고, test는 판정 고정 후 한 번만 채점함."]
    open(f"{EVAL}/results.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["val", "test"])
    ap.add_argument("--ckpt", default=f"{OUT}/b2/best.pt")
    ap.add_argument("--limit", type=int, default=None, help="연결 확인용: 데이터셋마다 앞에서 N장만")
    ap.add_argument("--eval-dir", default=f"{OUT}/eval")
    ap.add_argument("--reuse", action="store_true", help="같은 ckpt로 끝난 전체 채점 폴더가 있으면 다시 쓴다")
    a = ap.parse_args()
    global EVAL, LIMIT, REUSE
    EVAL, LIMIT, REUSE = os.path.expanduser(a.eval_dir), a.limit, a.reuse
    a.ckpt = os.path.expanduser(a.ckpt)
    torch.backends.cudnn.benchmark = True
    model = load_model(a.ckpt)
    (cmd_val if a.split == "val" else cmd_test)(a, model)


if __name__ == "__main__":
    main()
