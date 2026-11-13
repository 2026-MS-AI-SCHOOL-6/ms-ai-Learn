#!/usr/bin/env python
"""Build visual comparisons from saved test predictions; runs no model inference.

SAM3 is the zero-shot reference model and DeepLabV3+ is the fine-tuned model. They
are different models, so the figures compare models rather than before/after training.
Only final_eval/visualizations is written.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluation import OFFICIAL_EVAL as em


PROJECT_DIR = Path(__file__).resolve().parent
FINAL_EVAL = PROJECT_DIR / "final_eval"
DEEPLAB_RUN = FINAL_EVAL / "deeplabv3plus_resnet34_best_test_20261111-061526"
SAM3_RUN = FINAL_EVAL / "sam3_zero_shot_text_hair_test_20261111-063616"
DATA_ROOT = Path("/mnt/hairseg-v1-10k")
OUTPUT = FINAL_EVAL / "visualizations"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

CASES_PER_CATEGORY = 5
COMPLEX_MIN_HAIR_RATIO = 0.10
SCORE_MATCH_TOLERANCE = 1e-5
PANEL = 512
OVERVIEW_PANEL = 300

GT_COLOR = (0, 230, 255)
DEEPLAB_COLOR = (255, 150, 0)
SAM3_COLOR = (255, 40, 200)
IGNORE_COLOR = (145, 145, 145)
BACKGROUND_COLOR = (20, 20, 20)
FACE_COLOR = (62, 72, 96)
PAGE_COLOR = (255, 255, 255)
INK = (24, 24, 28)
MUTED = (96, 100, 110)

CATEGORIES = {
    "good": "Good: highest mean J&F of the two models",
    "average": "Average: mean J&F closest to the median",
    "low": "Low: lowest mean J&F of the two models",
    "tight_margin": "Tight margin: least space around the head",
    "complex_hair": "Complex hair: most intricate outline",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def read_scores(run: Path) -> dict[str, dict[str, float]]:
    with (run / "per_image.csv").open(encoding="utf-8", newline="") as handle:
        return {
            row["id"]: {key: float(row[key]) for key in ("j", "f", "jf")}
            for row in csv.DictReader(handle)
        }


def scored_boundaries(gt: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boundaries exactly as the official F score sees them, plus the valid mask."""
    hair, valid = em.label_to_hair(gt, "hairseg")
    predicted = em.to_mask(pred, hair.shape) & valid
    height, width = hair.shape
    yy, xx = np.ogrid[:height, :width]
    margin = np.minimum(np.minimum(yy + 1, height - yy), np.minimum(xx + 1, width - xx)).astype(np.float32)
    if not valid.all():
        margin = np.minimum(
            margin, cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        )
    keep = margin > em.TOL + 1
    return em._inner_boundary(hair) & keep, em._inner_boundary(predicted) & keep, valid


def boundary_complexity(gt: np.ndarray) -> float:
    hair, valid = em.label_to_hair(gt, "hairseg")
    edge, _, _ = scored_boundaries(gt, hair)
    return float(edge.sum() / np.sqrt(max(int((hair & valid).sum()), 1)))


def load_case(case_id: str, row: dict[str, str], deeplab_masks: Path, sam3_masks: Path) -> dict:
    image = np.asarray(Image.open(DATA_ROOT / row["image"]).convert("RGB"), dtype=np.uint8).copy()
    gt = np.asarray(Image.open(DATA_ROOT / row["mask"]), dtype=np.uint8).copy()
    deeplab = np.asarray(Image.open(deeplab_masks / f"{case_id}.png").convert("L")) > 127
    sam3 = np.asarray(Image.open(sam3_masks / f"{case_id}.png").convert("L")) > 127
    return {"image": image, "gt": gt, "deeplab": deeplab, "sam3": sam3}


def verify_scores(case_id: str, case: dict, deeplab: dict, sam3: dict) -> None:
    for predicted, expected in ((case["deeplab"], deeplab), (case["sam3"], sam3)):
        jf, j, f = em.jf_score(case["gt"], predicted, labels="hairseg", return_parts=True)
        delta = max(abs(jf - expected["jf"]), abs(j - expected["j"]), abs(f - expected["f"]))
        if delta > SCORE_MATCH_TOLERANCE:
            raise RuntimeError(f"{case_id}: saved mask does not match per_image.csv (delta {delta})")


def thick(mask: np.ndarray) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).astype(bool)


def draw_lines(panel: np.ndarray, lines: list[tuple[np.ndarray, tuple[int, int, int]]]) -> np.ndarray:
    output = panel.copy()
    for mask, color in lines:
        output[thick(mask)] = color
    return output


def gt_panel(gt: np.ndarray) -> np.ndarray:
    panel = np.full((*gt.shape, 3), BACKGROUND_COLOR, dtype=np.uint8)
    panel[gt == 1] = FACE_COLOR
    panel[gt == 2] = GT_COLOR
    panel[gt == 255] = IGNORE_COLOR
    return panel


def prediction_panel(pred: np.ndarray, valid: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    panel = np.full((*pred.shape, 3), BACKGROUND_COLOR, dtype=np.uint8)
    panel[pred & valid] = color
    panel[~valid] = IGNORE_COLOR
    return panel


def overlay_panel(
    image: np.ndarray,
    pred: np.ndarray,
    valid: np.ndarray,
    color: tuple[int, int, int],
    gt_edge: np.ndarray,
    pred_edge: np.ndarray,
) -> np.ndarray:
    tinted = image.astype(np.float32)
    region = pred & valid
    tinted[region] = 0.62 * tinted[region] + 0.38 * np.array(color)
    return draw_lines(tinted.astype(np.uint8), [(gt_edge, GT_COLOR), (pred_edge, color)])


def build_panels(case: dict) -> dict[str, np.ndarray]:
    gt_edge, deeplab_edge, valid = scored_boundaries(case["gt"], case["deeplab"])
    _, sam3_edge, _ = scored_boundaries(case["gt"], case["sam3"])
    dimmed = (case["image"].astype(np.float32) * 0.55 + 40).clip(0, 255).astype(np.uint8)
    return {
        "original": case["image"],
        "gt": gt_panel(case["gt"]),
        "deeplab_mask": prediction_panel(case["deeplab"], valid, DEEPLAB_COLOR),
        "sam3_mask": prediction_panel(case["sam3"], valid, SAM3_COLOR),
        "all_edges": draw_lines(
            dimmed, [(gt_edge, GT_COLOR), (deeplab_edge, DEEPLAB_COLOR), (sam3_edge, SAM3_COLOR)]
        ),
        "deeplab_overlay": overlay_panel(
            case["image"], case["deeplab"], valid, DEEPLAB_COLOR, gt_edge, deeplab_edge
        ),
        "sam3_overlay": overlay_panel(case["image"], case["sam3"], valid, SAM3_COLOR, gt_edge, sam3_edge),
    }


def draw_legend(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    items = (
        (GT_COLOR, "Ground truth boundary"),
        (DEEPLAB_COLOR, "DeepLabV3+ (Fine-tuned)"),
        (SAM3_COLOR, "SAM3 (Zero-shot reference)"),
        (IGNORE_COLOR, "Ignored region (not scored)"),
    )
    for color, label in items:
        draw.rectangle((x, y + 3, x + 26, y + 19), fill=color)
        draw.text((x + 34, y), label, font=font(16), fill=INK)
        x += 34 + int(draw.textlength(label, font=font(16))) + 34


def score_table(draw: ImageDraw.ImageDraw, x: int, y: int, deeplab: dict, sam3: dict) -> None:
    columns = (x, x + 248, x + 338, x + 428)
    for column, title in zip(columns[1:], ("J", "F", "J&F")):
        draw.text((column, y), title, font=font(20, True), fill=INK)
    rows = (
        ("DeepLabV3+", deeplab, DEEPLAB_COLOR, False),
        ("SAM3 Zero-shot", sam3, SAM3_COLOR, False),
        ("Difference", {key: deeplab[key] - sam3[key] for key in deeplab}, INK, True),
    )
    for index, (name, values, color, signed) in enumerate(rows):
        line = y + 38 + index * 40
        draw.rectangle((x, line + 4, x + 14, line + 20), fill=color)
        draw.text((x + 24, line), name, font=font(19), fill=INK)
        for column, key in zip(columns[1:], ("j", "f", "jf")):
            text = f"{values[key]:+.3f}" if signed else f"{values[key]:.3f}"
            draw.text((column, line), text, font=font(19), fill=INK)


def save_case_figure(path: Path, panels: dict, info: dict, deeplab: dict, sam3: dict) -> None:
    label_height = 34
    top = 62
    bottom = 52
    gap = 8
    width = PANEL * 4 + gap * 5
    height = top + 2 * (PANEL + label_height) + gap + bottom
    canvas = Image.new("RGB", (width, height), PAGE_COLOR)
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 14), info["title"], font=font(26, True), fill=INK)
    layout = (
        ("original", "Original", 0, 0),
        ("gt", "Ground truth mask", 1, 0),
        ("deeplab_mask", "DeepLabV3+ mask", 2, 0),
        ("sam3_mask", "SAM3 Zero-shot mask", 3, 0),
        ("all_edges", "All boundaries", 0, 1),
        ("deeplab_overlay", "DeepLabV3+ overlay", 1, 1),
        ("sam3_overlay", "SAM3 Zero-shot overlay", 2, 1),
    )
    for key, label, column, row in layout:
        x = gap + column * (PANEL + gap)
        y = top + row * (PANEL + label_height + gap)
        draw.text((x + 2, y + 4), label, font=font(20, True), fill=INK)
        canvas.paste(Image.fromarray(panels[key]), (x, y + label_height))
    x = gap + 3 * (PANEL + gap) + 6
    y = top + PANEL + label_height + gap
    draw.text((x, y + 4), "Scores", font=font(20, True), fill=INK)
    score_table(draw, x, y + 48, deeplab, sam3)
    notes = (
        f"Source: {info['source']}",
        f"Hard-case tags: {info['tags'] or 'none'}",
        f"Padded (no photo) area: {info['pad_ratio'] * 100:.1f}%",
        f"Hair area: {info['hair_ratio'] * 100:.1f}%",
        f"Outline complexity: {info['complexity']:.1f}",
    )
    for index, note in enumerate(notes):
        draw.text((x, y + 248 + index * 30), note, font=font(18), fill=MUTED)
    draw_legend(draw, gap, height - bottom + 14)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def resized(panel: np.ndarray) -> Image.Image:
    return Image.fromarray(panel).resize((OVERVIEW_PANEL, OVERVIEW_PANEL), Image.Resampling.LANCZOS)


def save_overview(path: Path, category: str, cases: list[dict]) -> None:
    columns = (("original", "Original"), ("gt", "Ground truth"), ("deeplab_overlay", "DeepLabV3+"), ("sam3_overlay", "SAM3 Zero-shot"))
    gap = 8
    top = 92
    row_height = OVERVIEW_PANEL + 50
    bottom = 46
    width = gap + (OVERVIEW_PANEL + gap) * 4
    height = top + row_height * len(cases) + bottom
    canvas = Image.new("RGB", (width, height), PAGE_COLOR)
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 12), CATEGORIES[category], font=font(24, True), fill=INK)
    for column, (_, label) in enumerate(columns):
        draw.text((gap + column * (OVERVIEW_PANEL + gap) + 2, 60), label, font=font(18, True), fill=INK)
    for row, item in enumerate(cases):
        y = top + row * row_height
        draw.text((gap + 2, y + OVERVIEW_PANEL + 8), item["id"], font=font(14), fill=MUTED)
        for column, (key, _) in enumerate(columns):
            x = gap + column * (OVERVIEW_PANEL + gap)
            canvas.paste(resized(item["panels"][key]), (x, y))
        for column, name, scores in ((2, "deeplab", item["deeplab_scores"]), (3, "sam3", item["sam3_scores"])):
            x = gap + column * (OVERVIEW_PANEL + gap) + 2
            text = f"J {scores['j']:.3f}  F {scores['f']:.3f}  J&F {scores['jf']:.3f}"
            draw.text((x, y + OVERVIEW_PANEL + 8), text, font=font(15, True), fill=INK)
    draw_legend(draw, gap, height - bottom + 12)
    canvas.save(path)


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def main() -> int:
    for protected in (DEEPLAB_RUN, SAM3_RUN):
        if protected in OUTPUT.parents or OUTPUT == protected:
            raise ValueError("Refusing to write inside an evaluation run")
    deeplab_scores = read_scores(DEEPLAB_RUN)
    sam3_scores = read_scores(SAM3_RUN)
    if set(deeplab_scores) != set(sam3_scores) or len(deeplab_scores) != 1000:
        raise RuntimeError("The two evaluation runs do not cover the same 1000 images")
    with (DATA_ROOT / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        manifest = {row["id"]: row for row in csv.DictReader(handle) if row["split"] == "test"}
    if set(manifest) != set(deeplab_scores):
        raise RuntimeError("Scores do not match the test manifest")

    records = {}
    for case_id, row in manifest.items():
        gt = np.asarray(Image.open(DATA_ROOT / row["mask"]), dtype=np.uint8)
        records[case_id] = {
            "id": case_id,
            "source": row["source"],
            "tags": row["tags"],
            "pad_ratio": float(row["pad_ratio"]),
            "hair_ratio": float(row["hair_ratio"]),
            "ignore_ratio": float(row["ignore_ratio"]),
            "complexity": boundary_complexity(gt),
            "mean_jf": (deeplab_scores[case_id]["jf"] + sam3_scores[case_id]["jf"]) / 2,
        }

    median = statistics.median(item["mean_jf"] for item in records.values())
    rankings = {
        "good": sorted(records, key=lambda key: (-records[key]["mean_jf"], key)),
        "low": sorted(records, key=lambda key: (records[key]["mean_jf"], key)),
        "average": sorted(records, key=lambda key: (abs(records[key]["mean_jf"] - median), key)),
        "tight_margin": sorted(records, key=lambda key: (-records[key]["pad_ratio"], key)),
        "complex_hair": sorted(
            (key for key in records if records[key]["hair_ratio"] >= COMPLEX_MIN_HAIR_RATIO),
            key=lambda key: (-records[key]["complexity"], key),
        ),
    }
    selected: dict[str, list[str]] = {}
    used: set[str] = set()
    for category in ("good", "low", "average", "tight_margin", "complex_hair"):
        picks = [key for key in rankings[category] if key not in used][:CASES_PER_CATEGORY]
        selected[category] = picks
        used.update(picks)
    category_of = {key: category for category, keys in selected.items() for key in keys}

    deeplab_masks = DEEPLAB_RUN / "masks" / "hairseg-test"
    sam3_masks = SAM3_RUN / "masks" / "hairseg-test"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected_rows = []
    for category in CATEGORIES:
        overview_cases = []
        for rank, case_id in enumerate(selected[category], start=1):
            record = records[case_id]
            case = load_case(case_id, manifest[case_id], deeplab_masks, sam3_masks)
            verify_scores(case_id, case, deeplab_scores[case_id], sam3_scores[case_id])
            panels = build_panels(case)
            info = {**record, "title": f"{CATEGORIES[category]}  |  #{rank}  |  {case_id}"}
            figure = OUTPUT / "cases" / category / f"{rank:02d}_{case_id}.png"
            save_case_figure(figure, panels, info, deeplab_scores[case_id], sam3_scores[case_id])
            overview_cases.append(
                {
                    "id": case_id,
                    "panels": panels,
                    "deeplab_scores": deeplab_scores[case_id],
                    "sam3_scores": sam3_scores[case_id],
                }
            )
            selected_rows.append((category, rank, case_id, figure.relative_to(OUTPUT)))
        save_overview(OUTPUT / f"overview_{category}.png", category, overview_cases)

    columns = (
        "id", "source", "tags", "hair_ratio", "pad_ratio", "ignore_ratio", "outline_complexity",
        "deeplabv3plus_j", "deeplabv3plus_f", "deeplabv3plus_jf",
        "sam3_zero_shot_j", "sam3_zero_shot_f", "sam3_zero_shot_jf",
        "jf_difference_deeplabv3plus_minus_sam3", "selected_category",
    )
    with (OUTPUT / "scores_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for case_id in sorted(records):
            item, dl, sam = records[case_id], deeplab_scores[case_id], sam3_scores[case_id]
            writer.writerow([
                case_id, item["source"], item["tags"], item["hair_ratio"], item["pad_ratio"],
                item["ignore_ratio"], f"{item['complexity']:.3f}",
                f"{dl['j']:.6f}", f"{dl['f']:.6f}", f"{dl['jf']:.6f}",
                f"{sam['j']:.6f}", f"{sam['f']:.6f}", f"{sam['jf']:.6f}",
                f"{dl['jf'] - sam['jf']:+.6f}", category_of.get(case_id, ""),
            ])

    deeplab_summary = json.loads((DEEPLAB_RUN / "provenance.json").read_text(encoding="utf-8"))
    sam3_summary = json.loads((SAM3_RUN / "provenance.json").read_text(encoding="utf-8"))
    overall = [
        ("DeepLabV3+ (Fine-tuned)", deeplab_summary),
        ("SAM3 (Zero-shot reference)", sam3_summary),
    ]
    with (OUTPUT / "scores_overall.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("model", "n", "j", "f", "jf"))
        for name, data in overall:
            writer.writerow((name, data["n"], f"{data['j']:.6f}", f"{data['f']:.6f}", f"{data['jf']:.6f}"))

    lines = [
        "# DeepLabV3+ vs SAM3 Zero-shot: Test 1,000 images",
        "",
        "SAM3 is the zero-shot reference model and DeepLabV3+ is the fine-tuned model. "
        "They are different models, so differences are between models, not before and after training.",
        "",
        "## Overall scores",
        "",
    ]
    lines += markdown_table(
        ["Model", "N", "J", "F", "J&F"],
        [[name, str(data["n"]), f"{data['j']:.4f}", f"{data['f']:.4f}", f"{data['jf']:.4f}"] for name, data in overall],
    )
    lines += ["", "## Selection rules", ""]
    lines += [
        "Cases are illustrative and not a random sample. Each image appears in one category only.",
        "",
        "- good, low: highest and lowest mean J&F of the two models.",
        "- average: mean J&F closest to the median of all 1,000 images.",
        "- tight_margin: highest `pad_ratio`, the share of the frame with no photo around the head.",
        f"- complex_hair: longest scored ground-truth outline relative to hair area, with hair area at least {COMPLEX_MIN_HAIR_RATIO:.0%}.",
        "  The dataset has no hairstyle label, so this is an approximation.",
        "",
        "## Selected cases",
        "",
    ]
    table = []
    for category, rank, case_id, figure in selected_rows:
        record, dl, sam = records[case_id], deeplab_scores[case_id], sam3_scores[case_id]
        table.append([
            category, str(rank), case_id, record["tags"] or "-", f"{record['pad_ratio'] * 100:.1f}%",
            f"{dl['j']:.3f}", f"{dl['f']:.3f}", f"{dl['jf']:.3f}",
            f"{sam['j']:.3f}", f"{sam['f']:.3f}", f"{sam['jf']:.3f}",
            f"[image]({figure.as_posix()})",
        ])
    lines += markdown_table(
        ["Category", "#", "ID", "Tags", "Padded", "DL J", "DL F", "DL J&F", "SAM3 J", "SAM3 F", "SAM3 J&F", "Figure"],
        table,
    )
    lines += [
        "",
        "Boundary colors: cyan = ground truth, orange = DeepLabV3+, magenta = SAM3. "
        "Boundaries are drawn where the official F score counts them; gray regions are not scored.",
        "",
    ]
    (OUTPUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    for category, keys in selected.items():
        print(category, [(key, round(records[key]["mean_jf"], 3), records[key]["pad_ratio"], round(records[key]["complexity"], 1)) for key in keys])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
