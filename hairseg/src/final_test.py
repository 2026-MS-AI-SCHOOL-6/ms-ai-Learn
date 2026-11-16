"""4단계: 최종 조합 선택(val만 사용) → progress.md에 먼저 기록 → test 1,000장 딱 한 번 채점. 2026-11-12 사용자 지시.

선택 규칙 (test를 보기 전에 고정, 사용자 지정):
  val_table_ensemble4.json에서 val J&F가 가장 높은 조합. 단, 모델 수가 더 적은 조합이 최고점과 0.002 이내면 그쪽
  (그런 조합이 여럿이면 모델 수가 가장 적은 것, 그중 val J&F가 높은 것). 비율·임계값은 3단계에서 val로 고른 값 그대로.
비교용(선택에 안 씀): 같은 test에서 SAM3 제로샷 @0.5, SAM3+LoRA(6000)+TTA @0.4,
  이진 U-Net++ 단독, 3클래스 U-Net++ 단독(각각 2단계에서 고른 TTA 버전, 3단계에서 val로 고른 임계값)
test 확률 지도: prob_cache/test_* (새 폴더). test_table_final.json이 이미 있으면 다시 하지 않고 멈춘다(1회만).

  python final_test.py select     # 선택만 하고 기록 (test 안 읽음)
  python final_test.py run        # select 기록을 읽어 test 추론·채점
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WS = Path("/home/azureuser/workspace")
O = WS / "outputs"
T = WS / "hairseg_tools"
PY = "/anaconda/envs/ML/bin/python"
CACHE = O / "prob_cache"
sys.path.insert(0, str(WS))
sys.path.insert(0, str(T))
import eval_methods as em  # noqa: E402

SEL = O / "final_choice.json"
RES = O / "test_table_final.json"
VAL4 = O / "val_table_ensemble4.json"
MARGIN = 0.002


def log(kind, msg):
    import datetime
    t = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).strftime("%H:%M")
    with open(O / "progress.md", "a") as f:
        f.write(f"| {t} | {kind} | {msg} |\n")


def choose(summary):
    best = max(summary, key=lambda s: s["jf"])
    n = lambda s: len(s["combo"].split("+"))
    near = [s for s in summary if n(s) < n(best) and s["jf"] >= best["jf"] - MARGIN]
    pick = min(near, key=lambda s: (n(s), -s["jf"])) if near else best
    return best, pick


def cmd_select(a):
    if SEL.exists():
        raise SystemExit(f"{SEL}가 이미 있음 — 선택은 한 번만. 멈춤")
    t = json.load(open(VAL4))
    ms = json.load(open(O / "ms_choice.json"))
    best, pick = choose(t["summary"])
    S = {s["combo"]: s for s in t["summary"]}
    rec = {"rule": f"val J&F 최고, 단 모델 수가 더 적은 조합이 최고점과 {MARGIN} 이내면 그쪽",
           "val_best": {k: best[k] for k in ("combo", "weights", "thr", "jf", "jf_heldout")},
           "final": {k: pick[k] for k in ("combo", "weights", "thr", "jf", "j", "f", "jf_heldout")},
           "tta_versions": ms,
           "comparisons": {"sam3_zeroshot": {"thr": 0.5}, "sam3_lora6000_tta": {"thr": 0.40},
                           "unetpp": {"thr": S["unetpp"]["thr"], "val_jf": S["unetpp"]["jf"]},
                           "unetpp3": {"thr": S["unetpp3"]["thr"], "val_jf": S["unetpp3"]["jf"]}}}
    json.dump(rec, open(SEL, "w"), ensure_ascii=False, indent=1)
    w = " + ".join(f"{m} {v:.1f}" for m, v in pick["weights"].items())
    why = "val 최고" if pick is best else f"모델 수가 적고 최고({best['combo']} {best['jf']:.4f})와 {MARGIN} 이내"
    log("최종 선택", f"**test 보기 전 고정**: {w} @{pick['thr']:.2f} (val J&F {pick['jf']:.4f}, 반 나눠 {pick['jf_heldout']:.4f}) — {why}. "
        f"U-Net++ TTA 버전 {ms}. 이 기록 뒤에 test 1회 채점")
    print("최종 선택:", json.dumps(rec["final"], ensure_ascii=False))


def run(cmd, logf):
    with open(logf, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT, check=True)


def cmd_run(a):
    if RES.exists():
        raise SystemExit(f"{RES}가 이미 있음 — test는 한 번만. 멈춤")
    sel = json.load(open(SEL))
    ms = sel["tta_versions"]
    final = sel["final"]
    logf = O / "final_test.log"
    # 1) test 확률 지도 (필요한 모델만). 2단계에서 고른 TTA 버전 그대로: *_ms면 0.9·1.0·1.1+반전, 아니면 1.0+반전(=반전만)
    need = set(final["combo"].split("+")) | {"sam3", "unetpp", "unetpp3"}
    dirs = {"sam3": "test_lora_6000", "sapiens2": "test_sapiens2", "unetpp": "test_unetpp", "unetpp3": "test_unetpp3"}
    run([PY, "eval_val.py", "infer", "--name", "test_zeroshot", "--split", "test", "--allow_test"], logf)
    run([PY, "eval_val.py", "infer", "--name", "test_lora_6000", "--lora", str(O / "lora_step6000.pt"), "--flip", "--split", "test", "--allow_test"], logf)
    if "sapiens2" in need:
        run([PY, "sapiens_infer.py", "--split", "test", "--allow_test", "--name", "test_sapiens2"], logf)
    for m, model, ck in (("unetpp", "bin", O / "unetpp" / "best.pt"), ("unetpp3", "tri", O / "unetpp3" / "best.pt")):
        scales = ["0.9", "1.0", "1.1"] if ms[m].endswith("_ms") else ["1.0"]
        run([PY, "ms_tta.py", "--model", model, "--ckpt", str(ck), "--name", dirs[m], "--split", "test", "--allow_test", "--scales", *scales], logf)
    log("진행", "4단계 test 확률 지도 생성 완료 → 채점")
    # 2) 채점 (최종 1개 + 비교 4개)
    from eval_val import split_rows
    rows = split_rows("test", allow_test=True)
    data = em.hairseg("test")

    def tta(d, i):
        z = np.load(CACHE / d / f"{i}.npz")
        return (z["p"].astype(np.float32) + z["pf"]) / 510 if "pf" in z.files else z["p"].astype(np.float32) / 255

    def score(name, weights, thr, dmap):
        md = O / "pred_masks" / name
        if md.exists() and any(md.iterdir()):
            raise SystemExit(f"{md}가 이미 있음 — 멈춤")
        md.mkdir(parents=True)
        for r in rows:
            pm = sum(v * tta(dmap[m], r["id"]) for m, v in weights.items())
            Image.fromarray(np.where(pm >= thr, 255, 0).astype(np.uint8)).save(md / f"{r['id']}.png")
        return em.evaluate_folder(str(md), data=data, name=name, out_dir=str(O / "eval_runs"), verbose=False)

    jobs = [("final", "최종: " + " + ".join(f"{m} {v:.1f}" for m, v in final["weights"].items()), final["weights"], final["thr"], dirs, final["jf"]),
            ("cmp", "SAM3 제로샷 (LoRA 없음)", {"sam3": 1.0}, 0.5, {"sam3": "test_zeroshot"}, 0.7667),
            ("cmp", "SAM3+LoRA(step 6000)+TTA", {"sam3": 1.0}, 0.40, dirs, 0.8496),
            ("cmp", f"U-Net++ 이진 ({ms['unetpp']})", {"unetpp": 1.0}, sel["comparisons"]["unetpp"]["thr"], dirs, sel["comparisons"]["unetpp"]["val_jf"]),
            ("cmp", f"U-Net++ 3클래스 ({ms['unetpp3']})", {"unetpp3": 1.0}, sel["comparisons"]["unetpp3"]["thr"], dirs, sel["comparisons"]["unetpp3"]["val_jf"])]
    out = []
    for k, (role, label, w, thr, dmap, vjf) in enumerate(jobs):
        res = score(f"test_final_{k}_{role}", w, thr, dmap)
        out.append({"role": "최종 조합" if role == "final" else "비교용(선택에 안 씀)", "label": label, "weights": w, "thr": thr,
                    "val_jf": vjf, "test_j": res["j"], "test_f": res["f"], "test_jf": res["jf"], "n": res["n"], "run_dir": res["run_dir"]})
        print(f"{label} @{thr:.2f}: test J&F {res['jf']:.4f} (J {res['j']:.4f} F {res['f']:.4f}) · val {vjf:.4f}", flush=True)
    print("\n최종 vs 비교 (같은 test 사진끼리, 보고용):")
    for o in out[1:]:
        em.compare(out[0]["run_dir"], o["run_dir"])
    json.dump({"note": "test 1,000장 1회 채점. 최종 조합은 test를 보기 전에 val로 고정(final_choice.json). 비교용은 선택에 안 씀",
               "selection": sel, "results": out}, open(RES, "w"), ensure_ascii=False, indent=1)
    f0 = out[0]
    log("완료", f"4단계 test 1회 채점 → test_table_final.json: 최종 {f0['label']} @{f0['thr']:.2f} test J&F **{f0['test_jf']:.4f}** "
        f"(J {f0['test_j']:.4f} F {f0['test_f']:.4f}, val {f0['val_jf']:.4f}). 비교: " +
        ", ".join(f"{o['label']} {o['test_jf']:.4f}" for o in out[1:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("select")
    sp.add_parser("run")
    a = ap.parse_args()
    {"select": cmd_select, "run": cmd_run}[a.cmd](a)
