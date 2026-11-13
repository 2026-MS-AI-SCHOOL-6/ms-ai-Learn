"""Four-panel validation visualizations without modifying source images."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


PANEL_NAMES = ("Original", "Ground truth", "Prediction", "Overlay")


def _label_panel(mask: np.ndarray) -> np.ndarray:
    panel = np.zeros((*mask.shape, 3), dtype=np.uint8)
    panel[mask == 0] = (25, 25, 25)
    panel[mask == 1] = (70, 130, 220)
    panel[mask == 2] = (40, 210, 80)
    panel[mask == 255] = (145, 145, 145)
    return panel


def _prediction_panel(predicted_hair: np.ndarray, valid: np.ndarray) -> np.ndarray:
    panel = np.zeros((*predicted_hair.shape, 3), dtype=np.uint8)
    panel[predicted_hair & valid] = (230, 40, 210)
    panel[~valid] = (145, 145, 145)
    return panel


def _overlay_panel(
    image: np.ndarray, ground_truth: np.ndarray, predicted_hair: np.ndarray
) -> np.ndarray:
    valid = ground_truth != 255
    true_hair = (ground_truth == 2) & valid
    predicted_hair = predicted_hair.astype(bool) & valid
    tint = image.astype(np.float32).copy()
    only_truth = true_hair & ~predicted_hair
    only_prediction = predicted_hair & ~true_hair
    overlap = true_hair & predicted_hair
    tint[only_truth] = 0.45 * tint[only_truth] + 0.55 * np.array((40, 210, 80))
    tint[only_prediction] = 0.45 * tint[only_prediction] + 0.55 * np.array((230, 40, 210))
    tint[overlap] = 0.35 * tint[overlap] + 0.65 * np.array((245, 210, 40))
    tint[~valid] = 0.45 * tint[~valid] + 0.55 * np.array((145, 145, 145))
    return np.clip(tint, 0, 255).astype(np.uint8)


def save_four_panel(
    *,
    image_path: str | Path,
    ground_truth: np.ndarray,
    predicted_hair: np.ndarray,
    output_path: str | Path,
    sample_id: str,
    jf: float,
    j: float,
    f: float,
    selection: str,
) -> Path:
    with Image.open(image_path) as source:
        original = np.asarray(source.convert("RGB"), dtype=np.uint8).copy()
    if original.shape[:2] != ground_truth.shape or predicted_hair.shape != ground_truth.shape:
        raise ValueError("Visualization image, ground truth, and prediction shapes must match")

    valid = ground_truth != 255
    predicted_hair = predicted_hair.astype(bool) & valid
    panels = (
        original,
        _label_panel(ground_truth),
        _prediction_panel(predicted_hair, valid),
        _overlay_panel(original, ground_truth, predicted_hair),
    )
    header = 46
    height, width = ground_truth.shape
    canvas = Image.new("RGB", (width * 4, height + header), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (name, panel) in enumerate(zip(PANEL_NAMES, panels)):
        canvas.paste(Image.fromarray(panel), (index * width, header))
        draw.text((index * width + 8, 7), name, fill="black")
    draw.text(
        (width + 150, 26),
        f"{sample_id} | {selection} | J&F {jf:.4f} | J {j:.4f} | F {f:.4f}",
        fill="black",
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return destination


def save_selected_visualizations(
    samples: list[dict[str, Any]], output_dir: str | Path, *, maximum: int = 8
) -> list[str]:
    unique: dict[str, dict[str, Any]] = {}
    for sample in samples:
        current = unique.get(sample["id"])
        if current is None:
            unique[sample["id"]] = dict(sample)
        elif sample["selection"] not in current["selection"].split("+"):
            current["selection"] += "+" + sample["selection"]
    chosen = list(unique.values())[:maximum]
    written = []
    for sample in chosen:
        path = Path(output_dir) / f"{sample['id']}.png"
        written.append(
            str(
                save_four_panel(
                    image_path=sample["image_path"],
                    ground_truth=sample["ground_truth"],
                    predicted_hair=sample["predicted_hair"],
                    output_path=path,
                    sample_id=sample["id"],
                    jf=sample["jf"],
                    j=sample["j"],
                    f=sample["f"],
                    selection=sample["selection"],
                )
            )
        )
    return written
