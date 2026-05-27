from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_PREDICTIONS = Path("BailAct_DeepseekOutput.json")
DEFAULT_REFERENCE = Path("ResidentialTenancyDatabases_FinalReport.json")
DEFAULT_OUTPUT = Path("accuracy_results.json")


def load_json(path: Path) -> Any:
    raw = path.read_bytes()
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be"):
        try:
            return json.loads(raw.decode(encoding))
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Unable to decode JSON file: {path}") from last_error


def normalize_labels(value: Any) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(sorted(str(item) for item in value if item is not None))
    if value is None:
        return tuple()
    return (str(value),)


def normalize_box(box: dict[str, Any], page_width: float | None, page_height: float | None) -> dict[str, float] | None:
    try:
        x = float(box["x"])
        y = float(box["y"])
        width = float(box["width"])
        height = float(box["height"])
    except (KeyError, TypeError, ValueError):
        return None

    values = [abs(x), abs(y), abs(width), abs(height)]
    if page_width and page_height and max(values) > 100:
        return {
            "x": (x / page_width) * 100.0,
            "y": (y / page_height) * 100.0,
            "width": (width / page_width) * 100.0,
            "height": (height / page_height) * 100.0,
        }

    return {"x": x, "y": y, "width": width, "height": height}


def box_to_corners(box: dict[str, float]) -> tuple[float, float, float, float]:
    x1 = box["x"]
    y1 = box["y"]
    x2 = x1 + box["width"]
    y2 = y1 + box["height"]
    return x1, y1, x2, y2


def iou(box_a: dict[str, float] | None, box_b: dict[str, float] | None) -> float | None:
    if not box_a or not box_b:
        return None

    ax1, ay1, ax2, ay2 = box_to_corners(box_a)
    bx1, by1, bx2, by2 = box_to_corners(box_b)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def extract_reference_items(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        raise TypeError("Reference file must be a Label Studio export object.")

    annotations = data.get("annotations") or []
    if not annotations:
        return []

    results = annotations[0].get("result") or []
    items: list[dict[str, Any]] = []
    for result in results:
        value = result.get("value") or {}
        items.append(
            {
                "labels": normalize_labels(value.get("rectanglelabels")),
                "box": {
                    "x": value.get("x"),
                    "y": value.get("y"),
                    "width": value.get("width"),
                    "height": value.get("height"),
                },
                "page_width": result.get("original_width"),
                "page_height": result.get("original_height"),
                "item_index": result.get("item_index"),
            }
        )
    return items


def group_reference_pages(reference: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pages: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in reference:
        page_index = int(item.get("item_index") or 0)
        pages[page_index].append(item)
    return [{"page_index": page_index, "items": pages[page_index]} for page_index in sorted(pages)]


def extract_prediction_items(data: Any) -> list[dict[str, Any]]:
    def flatten_entries(source: Any) -> list[dict[str, Any]]:
        flattened: list[dict[str, Any]] = []
        if isinstance(source, list):
            for entry in source:
                flattened.extend(flatten_entries(entry))
            return flattened

        if not isinstance(source, dict):
            return flattened

        labels = normalize_labels(source.get("rectanglelabels") or source.get("labels") or source.get("value", {}).get("rectanglelabels"))
        box = source if {"x", "y", "width", "height"}.issubset(source.keys()) else source.get("value", {})
        flattened.append(
            {
                "labels": labels,
                "box": {
                    "x": box.get("x"),
                    "y": box.get("y"),
                    "width": box.get("width"),
                    "height": box.get("height"),
                },
            }
        )
        return flattened

    if isinstance(data, list):
        source = data
    elif isinstance(data, dict):
        if isinstance(data.get("predictions"), list) and data["predictions"]:
            first_prediction = data["predictions"][0]
            source = first_prediction.get("result") or first_prediction.get("value") or []
        elif isinstance(data.get("results"), list):
            source = data["results"]
        elif isinstance(data.get("result"), list):
            source = data["result"]
        else:
            source = []
    else:
        source = []

    return flatten_entries(source)


def ensure_output_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    counter = 1
    while True:
        candidate = parent / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def evaluate(predictions: list[dict[str, Any]], reference: list[dict[str, Any]]) -> dict[str, Any]:
    reference_pages = group_reference_pages(reference)
    prediction_offset = 0

    label_matches = 0
    exact_matches = 0
    ious: list[float] = []
    bbox_match_50 = 0
    per_label = defaultdict(lambda: {"count": 0, "label_matches": 0, "bbox_matches": 0, "iou_sum": 0.0})
    page_stats: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []

    for page in reference_pages:
        page_index = page["page_index"]
        reference_items = page["items"]
        page_prediction_items = predictions[prediction_offset: prediction_offset + len(reference_items)]
        prediction_offset += len(reference_items)

        page_compared = min(len(reference_items), len(page_prediction_items))
        page_label_matches = 0
        page_exact_matches = 0
        page_ious: list[float] = []
        page_bbox_matches = 0

        for index in range(page_compared):
            pred = page_prediction_items[index]
            ref = reference_items[index]

            pred_labels = pred["labels"]
            ref_labels = ref["labels"]
            label_match = pred_labels == ref_labels
            if label_match:
                label_matches += 1
                page_label_matches += 1

            pred_box = normalize_box(pred["box"], ref["page_width"], ref["page_height"])
            ref_box = normalize_box(ref["box"], ref["page_width"], ref["page_height"])
            score = iou(pred_box, ref_box)
            if score is not None:
                ious.append(score)
                page_ious.append(score)
                if score >= 0.5:
                    bbox_match_50 += 1
                    page_bbox_matches += 1

            exact_match = label_match and score is not None and score >= 0.5
            if exact_match:
                exact_matches += 1
                page_exact_matches += 1

            label_key = ",".join(ref_labels) if ref_labels else "<unlabeled>"
            bucket = per_label[label_key]
            bucket["count"] += 1
            bucket["label_matches"] += int(label_match)
            bucket["bbox_matches"] += int(score is not None and score >= 0.5)
            bucket["iou_sum"] += float(score or 0.0)

            if len(mismatches) < 25 and not label_match:
                mismatches.append(
                    {
                        "page_index": page_index,
                        "index_on_page": index,
                        "prediction_labels": list(pred_labels),
                        "reference_labels": list(ref_labels),
                        "prediction_box": pred_box,
                        "reference_box": ref_box,
                        "iou": score,
                    }
                )

        page_stats.append(
            {
                "page_index": page_index,
                "reference_count": len(reference_items),
                "prediction_count": len(page_prediction_items),
                "compared_count": page_compared,
                "label_accuracy": page_label_matches / page_compared if page_compared else None,
                "bbox_match_rate_0_5": page_bbox_matches / page_compared if page_compared else None,
                "exact_match_rate": page_exact_matches / page_compared if page_compared else None,
                "mean_iou": statistics.fmean(page_ious) if page_ious else None,
            }
        )

    per_label_summary = {
        label: {
            "count": values["count"],
            "label_accuracy": values["label_matches"] / values["count"] if values["count"] else None,
            "bbox_match_rate_0_5": values["bbox_matches"] / values["count"] if values["count"] else None,
            "mean_iou": values["iou_sum"] / values["count"] if values["count"] else None,
        }
        for label, values in sorted(per_label.items())
    }

    compared = sum(page["compared_count"] for page in page_stats)
    return {
        "comparison_method": "page_ordered_reference_segments",
        "prediction_count": len(predictions),
        "reference_count": len(reference),
        "page_count": len(reference_pages),
        "compared_count": compared,
        "extra_predictions": max(0, len(predictions) - prediction_offset),
        "missing_predictions": max(0, prediction_offset - len(predictions)),
        "label_accuracy": label_matches / compared if compared else None,
        "bbox_match_rate_0_5": bbox_match_50 / compared if compared else None,
        "exact_match_rate": exact_matches / compared if compared else None,
        "mean_iou": statistics.fmean(ious) if ious else None,
        "median_iou": statistics.median(ious) if ious else None,
        "label_matches": label_matches,
        "bbox_matches_0_5": bbox_match_50,
        "exact_matches": exact_matches,
        "page_stats": page_stats,
        "per_label": per_label_summary,
        "mismatches": mismatches,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure similarity between a DeepSeek JSON export and a Label Studio reference export.")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS, help="Path to the model output JSON file.")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="Path to the ground-truth Label Studio JSON file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path to write the accuracy report JSON file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions_data = load_json(args.predictions)
    reference_data = load_json(args.reference)

    predictions = extract_prediction_items(predictions_data)
    reference = extract_reference_items(reference_data)

    report = {
        "predictions_file": str(args.predictions),
        "reference_file": str(args.reference),
        "result": evaluate(predictions, reference),
    }

    output_path = ensure_output_path(args.output)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved accuracy report to {output_path}")


if __name__ == "__main__":
    main()