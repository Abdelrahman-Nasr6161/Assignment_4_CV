"""Run a pretrained Torchvision detector on the shared evaluation splits."""

import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)

from datasets import DATA, VOC_CLASSES, coco, voc
from metrics import save_metrics

SPLITS = {"coco": ("val", coco), "voc": ("test", voc)}
MODELS = {
    "fasterrcnn": (
        fasterrcnn_resnet50_fpn_v2,
        FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
    ),
}


def predictions(output, categories, allowed=None):
    boxes = output["boxes"].tolist()
    scores = output["scores"].tolist()
    labels = output["labels"].tolist()
    return [
        {"box": box, "label": categories[label], "score": score}
        for box, label, score in zip(boxes, labels, scores)
        if categories[label] != "N/A"
        and (allowed is None or categories[label] in allowed)
    ]


class Detector:
    def __init__(self, name, device):
        build, weights = MODELS[name]
        self.model = build(weights=weights).eval().to(device)
        self.device = device
        self.transform = weights.transforms()
        self.categories = weights.meta["categories"]

    @torch.inference_mode()
    def predict(self, path, allowed=None):
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB")).to(self.device)
        output = self.model([tensor])[0]
        return predictions(output, self.categories, allowed)


def write_results(detector, samples, destination, allowed=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial")
    count = 0
    with partial.open("w") as stream:
        for count, sample in enumerate(samples, 1):
            record = {
                "image_id": sample.image_id,
                "image": str(sample.path.relative_to(DATA)),
                "targets": sample.targets,
                "predictions": detector.predict(sample.path, allowed),
            }
            print(json.dumps(record, allow_nan=False), file=stream)
            if count % 100 == 0:
                print(f"{destination.stem} • {count} images", flush=True)
    partial.replace(destination)
    print(f"{count} images → {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="fasterrcnn")
    parser.add_argument("--dataset", choices=["both", *SPLITS], default="both")
    parser.add_argument(
        "--train", action="store_true", help="Use separately installed training splits"
    )
    parser.add_argument(
        "--limit", type=int, help="First N images per dataset for a quick check"
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this environment. Use --device cpu.")

    print(f"{args.model} • {args.device}", flush=True)
    detector = Detector(args.model, args.device)
    folder = Path("results") / args.model
    suffix = f"_first{args.limit}" if args.limit else ""
    datasets = SPLITS if args.dataset == "both" else [args.dataset]
    for dataset in datasets:
        default_split, load = SPLITS[dataset]
        split = "train" if args.train else default_split
        samples = islice(load(split=split), args.limit)
        allowed = VOC_CLASSES if dataset == "voc" else None
        destination = folder / f"{dataset}_{split}{suffix}.jsonl"
        try:
            write_results(detector, samples, destination, allowed)
            classes = allowed or set(detector.categories) - {"__background__", "N/A"}
            save_metrics(destination, classes, args.model, dataset, split)
        except FileNotFoundError as exc:
            hint = (
                "Install the training split."
                if args.train
                else "Run setup_data.py first."
            )
            parser.error(f"Missing {exc.filename}. {hint}")


if __name__ == "__main__":
    main()
