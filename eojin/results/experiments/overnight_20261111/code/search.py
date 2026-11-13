"""Validation-only search over ensemble weights, flip TTA, decision threshold and post-processing.

Inference runs once per (model, flip) and is cached as fp16 softmax; every configuration is then
scored with the official per-image jf_score. A step that adds complexity (TTA, ensemble, threshold,
post-processing) is kept only if it raises Validation J&F by at least MIN_GAIN.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch

from common import decide, load_model, log, postprocess, predict_probs, score

MIN_GAIN = 0.0003
WEIGHTS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
SIZES = [50, 200, 800, 3000]


def build_cache(models: dict[str, Path], imgs: np.ndarray) -> tuple[dict, dict, dict]:
    cache, cost, info = {}, {}, {}
    for key, path in models.items():
        model, meta = load_model(Path(path))
        info[key] = meta
        for flip in (False, True):
            probs, secs = predict_probs(model, imgs, flip)
            cache[(key, flip)] = probs
            cost[(key, flip)] = secs / len(imgs) * 1000.0
            log(f"cached {key} flip={flip}: {cost[(key, flip)]:.1f} ms/img")
        del model
        torch.cuda.empty_cache()
    return cache, cost, info


def make_preds(cache: dict, spec: dict, n: int, chunk: int = 100) -> tuple[np.ndarray, float]:
    members = spec["members"]
    views = [False, True] if spec["flip"] else [False]
    wsum = sum(w for _, w in members)
    out, post_secs = None, 0.0
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        acc = None
        for key, w in members:
            for v in views:
                p = cache[(key, v)][s:e].astype(np.float32) * (w / wsum / len(views))
                acc = p if acc is None else acc + p
        m = decide(acc, spec["rule"], spec["threshold"])
        t = time.perf_counter()
        if spec["min_component"] or spec["fill_holes"]:
            m = np.stack([postprocess(x, spec["min_component"], spec["fill_holes"]) for x in m])
        post_secs += time.perf_counter() - t
        if out is None:
            out = np.empty((n,) + m.shape[1:], bool)
        out[s:e] = m
    return out, post_secs / n * 1000.0


def spec_of(members, flip, rule="argmax", threshold=0.5, min_component=0, fill_holes=0) -> dict:
    return {"members": [list(m) for m in members], "flip": flip, "rule": rule, "threshold": threshold,
            "min_component": min_component, "fill_holes": fill_holes}


def label_of(spec: dict) -> str:
    mem = "+".join(f"{k}x{w:g}" for k, w in spec["members"]) if len(spec["members"]) > 1 else spec["members"][0][0]
    s = mem + ("+flipTTA" if spec["flip"] else "")
    if spec["rule"] == "threshold":
        s += f"+thr{spec['threshold']:.2f}"
    if spec["min_component"]:
        s += f"+rmCC<{spec['min_component']}"
    if spec["fill_holes"]:
        s += f"+fill<{spec['fill_holes']}"
    return s


def run_search(cache: dict, cost: dict, gts: np.ndarray, primary: str, secondary: str | None, stage: str,
               results: list, budget_end: float | None = None) -> dict:
    n = len(gts)
    seen = {}

    def ev(spec: dict, step: str) -> float:
        lab = label_of(spec)
        if lab in seen:
            return seen[lab]
        if budget_end and time.time() > budget_end:
            raise TimeoutError("search budget exhausted")
        t = time.perf_counter()
        preds, post_ms = make_preds(cache, spec, n)
        agg, _ = score(gts, preds)
        views = [True, False] if spec["flip"] else [False]
        infer_ms = sum(cost[(k, v)] for k, _ in spec["members"] for v in views)
        row = {"stage": stage, "step": step, "config": lab, "j": agg["j"], "f": agg["f"], "jf": agg["jf"],
               "gpu_inference_ms_per_img": round(infer_ms, 2), "postprocess_ms_per_img": round(post_ms, 2),
               "forward_passes": len(spec["members"]) * len(views), "score_seconds": round(time.perf_counter() - t, 1), "spec": spec}
        results.append(row)
        seen[lab] = agg["jf"]
        log(f"[{stage}] {step:<11} {lab:<40} J {agg['j']:.4f} F {agg['f']:.4f} J&F {agg['jf']:.4f}")
        return agg["jf"]

    base = spec_of([(primary, 1.0)], False)
    best, best_jf = base, ev(base, "baseline")
    if secondary:
        ev(spec_of([(secondary, 1.0)], False), "baseline")
    # 1) flip TTA and 2) ensemble weights (with and without TTA)
    core_cands = [spec_of([(primary, 1.0)], True)]
    if secondary:
        for w in WEIGHTS:
            for fl in (False, True):
                core_cands.append(spec_of([(primary, w), (secondary, round(1 - w, 2))], fl))
    for c in core_cands:
        jf = ev(c, "tta/ensemble")
        if jf >= best_jf + MIN_GAIN and jf > best_jf:
            best, best_jf = c, jf
    # 3) decision threshold on p(hair)
    step_best, step_jf = best, best_jf
    for t in THRESHOLDS:
        c = dict(best, rule="threshold", threshold=t)
        jf = ev(c, "threshold")
        if jf > step_jf:
            step_best, step_jf = c, jf
    if step_jf >= best_jf + MIN_GAIN:
        best, best_jf = step_best, step_jf
    # 4) post-processing: small hair components, then small holes
    for key in ("min_component", "fill_holes"):
        step_best, step_jf = best, best_jf
        for s in SIZES:
            c = dict(best, **{key: s})
            jf = ev(c, "postprocess")
            if jf > step_jf:
                step_best, step_jf = c, jf
        if step_jf >= best_jf + MIN_GAIN:
            best, best_jf = step_best, step_jf
    log(f"[{stage}] selected {label_of(best)} J&F {best_jf:.4f}")
    return {"spec": best, "label": label_of(best), "val_jf": best_jf}


def write_results(path: Path, results: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k in results[0] if k != "spec"]
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=keys)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in keys})
