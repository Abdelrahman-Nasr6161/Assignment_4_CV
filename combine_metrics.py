"""Validate and combine per-model evaluation CSVs into one table."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

FIELDS = [
    "model",
    "dataset",
    "split",
    "images",
    "class",
    "objects",
    "matched",
    "mean_iou",
    "AP50",
    "AP50_95",
    "mAP50",
    "mAP50_95",
]
EXPECTED_CLASSES = {"coco": 80, "voc": 20}
DEFAULT_MODELS = ("fasterrcnn", "retinanet", "ssd300")
DEFAULT_SPLITS = ("coco_val", "voc_test")


def _parse_float(value):
    return None if value in ("", None) else float(value)


def _check_close(name, actual, expected, tol=1e-9):
    if actual is None and expected is None:
        return
    if actual is None or expected is None or not math.isclose(
        actual, expected, rel_tol=tol, abs_tol=tol
    ):
        raise ValueError(f"{name}: ALL={actual} does not match {expected}")


def validate_csv(path):
    """Read a metrics CSV and verify its ALL row matches the per-class rows."""
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path}: unexpected columns {reader.fieldnames}")
        rows = list(reader)
    if not rows or rows[0]["class"] != "ALL":
        raise ValueError(f"{path}: first row must be class='ALL'")

    overall = rows[0]
    classes = rows[1:]
    dataset = overall["dataset"]
    expected_count = EXPECTED_CLASSES.get(dataset)
    if expected_count is not None and len(classes) != expected_count:
        raise ValueError(
            f"{path}: expected {expected_count} classes for {dataset}, got {len(classes)}"
        )

    labels = [row["class"] for row in classes]
    if len(set(labels)) != len(labels):
        raise ValueError(f"{path}: duplicate class rows found")

    objects = sum(int(row["objects"]) for row in classes)
    matched = sum(int(row["matched"]) for row in classes)
    if int(overall["objects"]) != objects:
        raise ValueError(f"{path}: objects ALL={overall['objects']} != sum={objects}")
    if int(overall["matched"]) != matched:
        raise ValueError(f"{path}: matched ALL={overall['matched']} != sum={matched}")

    total_iou = sum(
        int(row["matched"]) * (_parse_float(row["mean_iou"]) or 0.0) for row in classes
    )
    _check_close(
        f"{path} mean_iou",
        _parse_float(overall["mean_iou"]),
        total_iou / matched if matched else None,
    )

    present = [row for row in classes if int(row["objects"]) > 0]
    _check_close(
        f"{path} mAP50",
        _parse_float(overall["mAP50"]),
        mean(float(row["AP50"]) for row in present) if present else None,
    )
    _check_close(
        f"{path} mAP50_95",
        _parse_float(overall["mAP50_95"]),
        mean(float(row["AP50_95"]) for row in present) if present else None,
    )
    return rows


def find_csv(model, split, roots=(Path("results"), Path("report"))):
    for root in roots:
        candidate = root / model / f"{split}.csv"
        if candidate.is_file():
            return candidate
    return None


def combine(models, splits, output, roots=(Path("results"), Path("report"))):
    combined = []
    sources = []
    for split in splits:
        for model in models:
            path = find_csv(model, split, roots)
            if path is None:
                continue
            rows = validate_csv(path)
            combined.extend(rows)
            sources.append((path, rows[0]))

    if not combined:
        raise FileNotFoundError("No matching evaluation CSV files found.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(combined)
    return sources, combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument(
        "--output", type=Path, default=Path("results/combined_metrics.csv")
    )
    args = parser.parse_args()
    sources, rows = combine(args.models, args.splits, args.output)
    for path, overall in sources:
        iou = float(overall["mean_iou"]) * 100 if overall["mean_iou"] else 0.0
        map50 = float(overall["mAP50"]) * 100 if overall["mAP50"] else 0.0
        map95 = float(overall["mAP50_95"]) * 100 if overall["mAP50_95"] else 0.0
        print(
            f"OK {path}: {overall['matched']}/{overall['objects']} matched, "
            f"mean IoU={iou:.2f}%, mAP50={map50:.2f}%, mAP50-95={map95:.2f}%"
        )
    print(f"{len(rows)} rows → {args.output}")


if __name__ == "__main__":
    main()
