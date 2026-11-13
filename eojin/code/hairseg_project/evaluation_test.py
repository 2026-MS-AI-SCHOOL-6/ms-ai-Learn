#!/usr/bin/env python
"""CPU-only contract tests for the official metric integration."""

from __future__ import annotations

import numpy as np
import torch

from evaluation import (
    OFFICIAL_EVAL,
    logits_to_hair,
    smoke_validation_ids,
    validation_improved,
)


def main() -> int:
    ground_truth = np.zeros((64, 64), dtype=np.uint8)
    ground_truth[12:48, 10:52] = 2
    ground_truth[:, :8] = 255
    prediction_a = ground_truth == 2
    prediction_b = prediction_a.copy()
    prediction_b[:, :8] = True
    score_a = OFFICIAL_EVAL.jf_score(
        ground_truth, prediction_a, labels="hairseg", return_parts=True
    )
    score_b = OFFICIAL_EVAL.jf_score(
        ground_truth, prediction_b, labels="hairseg", return_parts=True
    )
    assert score_a == score_b, "Predictions inside ignore=255 must not affect J/F/J&F"

    prediction_c = prediction_a.copy()
    prediction_c[20:30, 20:30] = False
    score_c = OFFICIAL_EVAL.jf_score(
        ground_truth, prediction_c, labels="hairseg", return_parts=True
    )
    assert score_c != score_a, "Changing a valid region must affect the official score"

    logits = torch.zeros((1, 3, 4, 4))
    logits[:, 2, 1:3, 1:3] = 1
    expected = torch.zeros((1, 4, 4), dtype=torch.bool)
    expected[:, 1:3, 1:3] = True
    assert torch.equal(logits_to_hair(logits), expected)
    assert validation_improved(0.71, 0.70)
    assert not validation_improved(0.70, 0.70)
    fake_rows = [
        {"id": f"val_{index:02d}", "ignore_ratio": "0.2" if index == 9 else "0"}
        for index in range(10)
    ]
    selected = smoke_validation_ids(fake_rows, count=8, seed=2026)
    assert selected == smoke_validation_ids(list(reversed(fake_rows)), count=8, seed=2026)
    by_id = {row["id"]: row for row in fake_rows}
    assert any(float(by_id[sample_id]["ignore_ratio"]) > 0 for sample_id in selected)
    print("Official evaluation integration tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
