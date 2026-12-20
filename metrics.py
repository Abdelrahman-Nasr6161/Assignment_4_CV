"""Score a JSONL prediction file, one image at a time."""

import csv
import json
from collections import defaultdict
from statistics import mean

import numpy as np

THRESHOLDS = tuple(i / 100 for i in range(50, 100, 5))


def overlap(box, target):
    """Box IoU, or the covered fraction of the prediction for crowd regions."""
    x1, y1, x2, y2 = box
    a, b, c, d = target["box"]
    intersection = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
    area = (x2 - x1) * (y2 - y1)
    if not target.get("iscrowd"):
        area += (c - a) * (d - b) - intersection
    return intersection / area if area > 0 else 0.0


def match(predictions, targets, threshold):
    """Return IoUs in score order. Zero is a false positive, -1 is ignored."""
    used = set()
    for overlaps in predictions:
        for index, iou in overlaps:
            if iou < threshold:
                continue
            if targets[index].get("iscrowd") or targets[index].get("difficult"):
                yield -1
                break
            if index not in used:
                used.add(index)
                yield iou
                break
        else:
            yield 0


def average_precision(matches, positives):
    """101-point interpolated precision at one IoU threshold."""
    matches = matches[matches >= 0]
    hits = np.cumsum(matches > 0)
    precision = hits / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    # Use integer comparisons to include recall values exactly on the grid.
    indices = np.searchsorted(hits * 100, np.arange(101) * positives)
    return float(np.append(envelope, 0)[indices].mean())


class ClassMetrics:
    def __init__(self):
        self.positives = 0
        self.scores = []
        self.matches = [[] for _ in THRESHOLDS]

    def add_image(self, targets, predictions):
        predictions.sort(key=lambda item: item["score"], reverse=True)
        self.scores.extend(item["score"] for item in predictions)
        ignored = [bool(t.get("iscrowd") or t.get("difficult")) for t in targets]
        self.positives += ignored.count(False)
        if not targets:
            for column in self.matches:
                column.extend([0] * len(predictions))
            return

        # Prefer regular targets, then the highest overlap within each group.
        candidates = []
        for item in predictions:
            pairs = [(i, overlap(item["box"], t)) for i, t in enumerate(targets)]
            candidates.append(
                sorted(pairs, key=lambda pair: (ignored[pair[0]], -pair[1]))
            )
        for threshold, column in zip(THRESHOLDS, self.matches):
            column.extend(match(candidates, targets, threshold))

    def summary(self):
        order = np.argsort(-np.asarray(self.scores), kind="stable")
        matches = np.asarray(self.matches)[:, order]
        ious = matches[0][matches[0] > 0]
        aps = (
            [average_precision(row, self.positives) for row in matches]
            if self.positives
            else []
        )
        return {
            "objects": self.positives,
            "matched": len(ious),
            "mean_iou": float(ious.mean()) if len(ious) else None,
            "AP50": aps[0] if aps else None,
            "AP50_95": mean(aps) if aps else None,
        }


def evaluate(records, classes):
    stats = {label: ClassMetrics() for label in sorted(classes)}
    count = 0
    for count, record in enumerate(records, 1):
        targets = defaultdict(list)
        predictions = defaultdict(list)
        for target in record["targets"]:
            targets[target["label"]].append(target)
        for item in record["predictions"]:
            predictions[item["label"]].append(item)
        for label in targets.keys() | predictions.keys():
            stats[label].add_image(targets[label], predictions[label])

    rows = [{"class": label, **metric.summary()} for label, metric in stats.items()]
    matched = sum(row["matched"] for row in rows)
    total_iou = sum(row["matched"] * (row["mean_iou"] or 0) for row in rows)
    valid = [row for row in rows if row["objects"]]
    overall = {
        "class": "ALL",
        "objects": sum(row["objects"] for row in rows),
        "matched": matched,
        "mean_iou": total_iou / matched if matched else None,
        "mAP50": mean(r["AP50"] for r in valid) if valid else None,
        "mAP50_95": mean(r["AP50_95"] for r in valid) if valid else None,
    }
    return count, [overall, *rows]


def save_metrics(path, classes, model, dataset, split):
    with path.open() as stream:
        count, rows = evaluate(map(json.loads, stream), classes)
    info = {"model": model, "dataset": dataset, "split": split, "images": count}
    destination = path.with_suffix(".csv")
    with destination.open("w", newline="") as stream:
        fields = [
            *info,
            "class",
            "objects",
            "matched",
            "mean_iou",
            "AP50",
            "AP50_95",
            "mAP50",
            "mAP50_95",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**info, **row})
    print(f"Metrics → {destination}")
