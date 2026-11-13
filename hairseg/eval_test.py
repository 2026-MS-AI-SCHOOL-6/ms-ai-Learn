#!/usr/bin/env python
"""학습한 SegFormer를 hairseg test 1,000장으로 채점 (em.evaluate) + 어려운 경우·아닌 경우 따로.

  python eval_test.py --ckpt runs/main-a-20ep/best.pt --name main-a-20ep-best     # 학습 후
  python eval_test.py --ckpt runs/main-a-20ep/best.pt --tta --name main-a-20ep-best-tta  # + 좌우 뒤집기 TTA
  python eval_test.py --untrained --name segformer-b5-untrained                    # 학습 전 (출발점 a, 디코더 무작위, seed 2026)
"""
import argparse, json, sys
from pathlib import Path

import torch
from transformers import SegformerForSemanticSegmentation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_segformer as T
import eval_methods as em


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--name", required=True)
    ap.add_argument("--tta", action="store_true", help="좌우 뒤집기 TTA (make_coarse.segformer_tta와 같음)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "runs" / "test_eval"))
    a = ap.parse_args()
    if bool(a.ckpt) == a.untrained:
        ap.error("--ckpt 또는 --untrained 중 하나만")
    torch.manual_seed(a.seed)
    model = SegformerForSemanticSegmentation.from_pretrained(T.INITS["a"], num_labels=3, ignore_mismatched_sizes=True)
    if a.ckpt:
        model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model = model.cuda().eval()
    data = em.hairseg("test")                      # check=True: 팀 공식본 test인지 확인 (다르면 warning)
    if a.tta:
        import make_coarse as MC
        predict = lambda imgs: list(MC.coarse_from_probs(MC.segformer_tta(model, imgs))[1])
    else:
        predict = T.make_predict(model)
    res = em.evaluate(predict, name=a.name, data=data, out_dir=a.out, batch_size=8, save_masks=True)
    tags = T.split_by_tags(res["per_image"], T.manifest("test"))
    print(f"  어려운 {tags['hard']['n']}장 J&F {tags['hard']['jf']:.4f} (J {tags['hard']['j']:.4f} · F {tags['hard']['f']:.4f})"
          f" · 아닌 {tags['easy']['n']}장 J&F {tags['easy']['jf']:.4f} (J {tags['easy']['j']:.4f} · F {tags['easy']['f']:.4f})")
    json.dump({"name": a.name, "ckpt": a.ckpt, "untrained": a.untrained, "tta": a.tta, "jf": res["jf"], "j": res["j"], "f": res["f"],
               "n": res["n"], "warning": res["datasets"][0]["warning"], **tags},
              open(Path(res["run_dir"]) / "tags_split.json", "w"), indent=1)


if __name__ == "__main__":
    main()
