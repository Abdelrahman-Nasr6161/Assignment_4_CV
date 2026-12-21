"""Offline unit tests validating datasets, shared metrics, and CSV combining."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from combine_metrics import FIELDS, combine, validate_csv
from datasets import VOC_CLASSES, VOC_TO_COCO, coco, voc
from metrics import ClassMetrics, average_precision, evaluate, match, overlap, save_metrics


class OverlapTests(unittest.TestCase):
    def test_standard_iou_and_disjoint(self):
        target = {"box": [0, 0, 10, 10]}
        self.assertAlmostEqual(overlap([0, 0, 10, 10], target), 1.0)
        self.assertAlmostEqual(overlap([5, 0, 15, 10], target), 50 / 150)
        self.assertEqual(overlap([10, 10, 20, 20], target), 0.0)
        self.assertEqual(overlap([5, 5, 5, 5], target), 0.0)

    def test_crowd_uses_prediction_coverage(self):
        crowd = {"box": [0, 0, 100, 100], "iscrowd": True}
        self.assertAlmostEqual(overlap([10, 10, 20, 20], crowd), 1.0)
        self.assertAlmostEqual(overlap([90, 0, 110, 10], crowd), 0.5)
        self.assertEqual(overlap([120, 120, 130, 130], crowd), 0.0)


class MatchAndAPTests(unittest.TestCase):
    def test_single_match_duplicate_fp_and_miss(self):
        targets = [{"box": [0, 0, 10, 10]}, {"box": [50, 50, 60, 60]}]
        overlaps = [
            [(0, 0.9), (1, 0.0)],
            [(0, 0.8), (1, 0.0)],
            [(0, 0.0), (1, 0.0)],
        ]
        self.assertEqual(list(match(overlaps, targets, 0.5)), [0.9, 0, 0])

    def test_ignored_targets_yield_minus_one(self):
        targets = [
            {"box": [0, 0, 10, 10]},
            {"box": [0, 0, 10, 10], "difficult": True},
        ]
        # Candidate order places regular targets before ignored targets.
        overlaps = [
            [(0, 0.7), (1, 0.9)],
            [(0, 0.7), (1, 0.9)],
        ]
        # First detection claims the regular target; duplicate hitting difficult is ignored.
        self.assertEqual(list(match(overlaps, targets, 0.5)), [0.7, -1])

    def test_average_precision_edge_cases(self):
        self.assertAlmostEqual(average_precision(np.array([0.9, 0.8]), 2), 1.0)
        self.assertAlmostEqual(average_precision(np.array([0.0, 0.0]), 2), 0.0)
        self.assertAlmostEqual(average_precision(np.array([]), 2), 0.0)
        # Ignored predictions (-1) do not hurt precision denominator.
        self.assertAlmostEqual(average_precision(np.array([0.9, -1, 0.8]), 2), 1.0)

    def test_exact_recall_grid_boundary(self):
        # 4 positives, hits at ranks 1,2,4,5 -> precisions [1, 1, 2/3, 3/4, 4/5].
        # Envelope is [1, 1, 4/5, 4/5, 4/5].
        # Recall grid 0..0.50 (51 points) hits 1.0; 0.51..1.00 (50 points) hits 0.8.
        matches = np.array([0.9, 0.8, 0.0, 0.7, 0.6])
        expected = (51 * 1.0 + 50 * 0.8) / 101
        self.assertAlmostEqual(average_precision(matches, 4), expected)

    def test_class_metrics_no_predictions_and_ties(self):
        metric = ClassMetrics()
        metric.add_image([{"box": [0, 0, 10, 10]}], [])
        summary = metric.summary()
        self.assertEqual(summary["objects"], 1)
        self.assertEqual(summary["matched"], 0)
        self.assertIsNone(summary["mean_iou"])
        self.assertEqual(summary["AP50"], 0.0)
        self.assertEqual(summary["AP50_95"], 0.0)


class EvaluateAndDatasetsTests(unittest.TestCase):
    def test_evaluate_pools_iou_and_handles_absent_class(self):
        records = [
            {
                "targets": [
                    {"label": "cat", "box": [0, 0, 10, 10]},
                    {"label": "cat", "box": [20, 20, 30, 30]},
                    {"label": "cat", "box": [40, 40, 50, 50], "iscrowd": True},
                    {"label": "dog", "box": [0, 0, 10, 10]},
                ],
                "predictions": [
                    {"label": "cat", "box": [0, 0, 10, 10], "score": 0.9},
                    {"label": "cat", "box": [42, 42, 48, 48], "score": 0.8},
                    {"label": "dog", "box": [0, 0, 10, 10], "score": 0.7},
                    {"label": "bird", "box": [0, 0, 10, 10], "score": 0.6},
                ],
            }
        ]
        count, rows = evaluate(records, {"cat", "dog", "bird"})
        self.assertEqual(count, 1)
        by_cls = {row["class"]: row for row in rows}
        self.assertEqual(by_cls["ALL"]["objects"], 3)
        self.assertEqual(by_cls["ALL"]["matched"], 2)
        self.assertAlmostEqual(by_cls["ALL"]["mean_iou"], 1.0)
        self.assertIsNone(by_cls["bird"]["AP50"])
        self.assertIsNone(by_cls["bird"]["AP50_95"])
        # cat: 1 TP out of 2 eligible -> hits at 0..0.50 (51 pts) => AP50 = 51/101.
        # dog: 1 TP out of 1 eligible -> AP50 = 1.0.
        expected_cat_ap = 51 / 101
        self.assertAlmostEqual(by_cls["cat"]["AP50"], expected_cat_ap)
        self.assertAlmostEqual(by_cls["dog"]["AP50"], 1.0)
        self.assertAlmostEqual(by_cls["ALL"]["mAP50"], (expected_cat_ap + 1.0) / 2)

    def test_voc_mapping_and_coordinate_conversion(self):
        self.assertEqual(len(VOC_TO_COCO), 20)
        self.assertEqual(len(VOC_CLASSES), 20)
        self.assertEqual(VOC_TO_COCO["aeroplane"], "airplane")
        self.assertEqual(VOC_TO_COCO["motorbike"], "motorcycle")
        self.assertEqual(VOC_TO_COCO["sofa"], "couch")
        self.assertEqual(VOC_TO_COCO["tvmonitor"], "tv")
        self.assertEqual(VOC_TO_COCO["diningtable"], "dining table")
        self.assertEqual(VOC_TO_COCO["pottedplant"], "potted plant")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voc_dir = root / "VOCdevkit/VOC2007"
            (voc_dir / "ImageSets/Main").mkdir(parents=True)
            (voc_dir / "Annotations").mkdir(parents=True)
            (voc_dir / "JPEGImages").mkdir(parents=True)
            (voc_dir / "ImageSets/Main/test.txt").write_text("000001\n")
            (voc_dir / "JPEGImages/000001.jpg").write_bytes(b"")
            (voc_dir / "Annotations/000001.xml").write_text(
                "<annotation><object><name>aeroplane</name>"
                "<difficult>1</difficult>"
                "<bndbox><xmin>1</xmin><ymin>2</ymin><xmax>10</xmax><ymax>20</ymax></bndbox>"
                "</object></annotation>"
            )
            samples = list(voc(root=root, split="test"))
            self.assertEqual(samples[0].image_id, "000001")
            self.assertEqual(
                samples[0].targets,
                [{"label": "airplane", "box": [0, 1, 10, 20], "difficult": True}],
            )

    def test_coco_bbox_conversion_and_id_sort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ann_dir = root / "coco/annotations"
            ann_dir.mkdir(parents=True)
            (root / "coco/val2017").mkdir(parents=True)
            payload = {
                "categories": [{"id": 1, "name": "person"}],
                "images": [
                    {"id": 20, "file_name": "20.jpg"},
                    {"id": 5, "file_name": "5.jpg"},
                ],
                "annotations": [
                    {
                        "image_id": 5,
                        "category_id": 1,
                        "bbox": [10, 20, 30, 40],
                        "iscrowd": 1,
                    }
                ],
            }
            (ann_dir / "instances_val2017.json").write_text(json.dumps(payload))
            samples = list(coco(root=root, split="val"))
            self.assertEqual([s.image_id for s in samples], ["5", "20"])
            self.assertEqual(
                samples[0].targets,
                [{"label": "person", "box": [10, 20, 40, 60], "iscrowd": True}],
            )

    def test_combine_metrics_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl = root / "model_a/voc_test.jsonl"
            jsonl.parent.mkdir(parents=True)
            records = [
                {
                    "image_id": "000001",
                    "image": "VOCdevkit/VOC2007/JPEGImages/000001.jpg",
                    "targets": [{"label": "cat", "box": [0, 0, 10, 10]}],
                    "predictions": [
                        {"label": "cat", "box": [0, 0, 10, 10], "score": 0.95}
                    ],
                }
            ]
            jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n")
            save_metrics(jsonl, VOC_CLASSES, "model_a", "voc", "test")
            csv_path = jsonl.with_suffix(".csv")
            rows = validate_csv(csv_path)
            self.assertEqual(len(rows), 21)

            output = root / "combined.csv"
            sources, combined = combine(
                ["model_a"], ["voc_test"], output, roots=(root,)
            )
            self.assertEqual(len(sources), 1)
            self.assertEqual(len(combined), 21)
            with output.open(newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, FIELDS)

            # Tamper with ALL row and confirm validator catches it.
            rows[0]["mAP50"] = "0.123"
            with csv_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(ValueError):
                validate_csv(csv_path)


if __name__ == "__main__":
    unittest.main()
