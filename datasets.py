"""Detection samples in original image coordinates, using COCO class names."""

import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

VOC_TO_COCO = {
    "aeroplane": "airplane",
    "motorbike": "motorcycle",
    "sofa": "couch",
    "tvmonitor": "tv",
    "diningtable": "dining table",
    "pottedplant": "potted plant",
    "bus": "bus",
    "car": "car",
    "cat": "cat",
    "chair": "chair",
    "cow": "cow",
    "dog": "dog",
    "horse": "horse",
    "person": "person",
    "sheep": "sheep",
    "train": "train",
    "bird": "bird",
    "bicycle": "bicycle",
    "boat": "boat",
    "bottle": "bottle",
}
VOC_CLASSES = frozenset(VOC_TO_COCO.values())


@dataclass
class Sample:
    image_id: str
    path: Path
    targets: list


def coco(root=DATA, split="val"):
    folder = root / "coco"
    name = f"{split}2017"
    annotations = folder / "annotations" / f"instances_{name}.json"
    records = json.loads(annotations.read_text())
    names = {c["id"]: c["name"] for c in records["categories"]}
    targets = defaultdict(list)
    for obj in records["annotations"]:
        x, y, w, h = obj["bbox"]
        targets[obj["image_id"]].append(
            {
                "label": names[obj["category_id"]],
                "box": [x, y, x + w, y + h],
                "iscrowd": bool(obj["iscrowd"]),
            }
        )

    for image in sorted(records["images"], key=lambda row: row["id"]):
        key = image["id"]
        yield Sample(str(key), folder / name / image["file_name"], targets[key])


def voc(root=DATA, split="test"):
    folder = root / "VOCdevkit/VOC2007"
    ids = (folder / "ImageSets/Main" / f"{split}.txt").read_text().split()
    for key in ids:
        xml = ET.parse(folder / "Annotations" / f"{key}.xml")
        targets = []
        for obj in xml.findall("object"):
            box = obj.find("bndbox")
            x1, y1, x2, y2 = (
                int(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")
            )
            # VOC uses one-based inclusive corners. Keep the far edge exclusive.
            targets.append(
                {
                    "label": VOC_TO_COCO[obj.findtext("name")],
                    "box": [x1 - 1, y1 - 1, x2, y2],
                    "difficult": obj.findtext("difficult") == "1",
                }
            )
        yield Sample(key, folder / "JPEGImages" / f"{key}.jpg", targets)
