"""Run a pretrained Torchvision detector on the shared evaluation splits."""

import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    RetinaNet_ResNet50_FPN_V2_Weights,
    SSD300_VGG16_Weights,
    fasterrcnn_resnet50_fpn_v2,
    retinanet_resnet50_fpn_v2,
    ssd300_vgg16,
)

from datasets import DATA, VOC_CLASSES, coco, voc
from metrics import save_metrics

SPLITS = {"coco": ("val", coco), "voc": ("test", voc)}
MODELS = {
    "fasterrcnn": (
        fasterrcnn_resnet50_fpn_v2,
        FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
    ),
    "retinanet": (
        retinanet_resnet50_fpn_v2,
        RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT,
    ),
    "ssd300": (
        ssd300_vgg16,
        SSD300_VGG16_Weights.DEFAULT,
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
        return self.predict_batch([path], allowed)[0]

    @torch.inference_mode()
    def predict_batch(self, paths, allowed=None):
        tensors = []
        for path in paths:
            with Image.open(path) as image:
                tensors.append(self.transform(image.convert("RGB")).to(self.device))
        outputs = self.model(tensors)
        return [
            predictions(output, self.categories, allowed) for output in outputs
        ]


def batched(iterable, size):
    while batch := list(islice(iterable, size)):
        yield batch


def write_results(detector, samples, destination, allowed=None, batch_size=1):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial")
    count = 0
    with partial.open("w") as stream:
        for batch in batched(samples, batch_size):
            batch_preds = detector.predict_batch(
                [sample.path for sample in batch], allowed
            )
            for sample, preds in zip(batch, batch_preds):
                count += 1
                record = {
                    "image_id": sample.image_id,
                    "image": str(sample.path.relative_to(DATA)),
                    "targets": sample.targets,
                    "predictions": preds,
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
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Images per forward pass (higher values help on GPU)",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this environment. Use --device cpu.")

    print(f"{args.model} • {args.device} • batch={args.batch_size}", flush=True)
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
            write_results(detector, samples, destination, allowed, args.batch_size)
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
