"""Render the same annotated evaluation scenes for each detector from saved JSONL."""

import argparse
import base64
import json
from html import escape
from pathlib import Path

from PIL import Image

from datasets import DATA

SCENES = {"coco_val": ("20059", "325306"), "voc_test": ("000243", "002629")}
WIDTH = 640


def panel(items, title, color, offset, scale):
    yield f'<g transform="translate({offset},0)">'
    yield f'<text x="0" y="24" fill="{color}" font-size="20">{escape(title)}</text>'
    yield '<use href="#scene" y="38"/>'
    for item in items:
        x, y, right, bottom = (v * scale for v in item["box"])
        y += 38
        label = item["label"]
        if "score" in item:
            label += f" {item['score']:.2%}"
        if item.get("iscrowd") or item.get("difficult"):
            label += " (ignored)"
        width = 11 * len(label) + 18
        left = min(x, WIDTH - width)
        top = max(38, y - 27)
        yield f'<rect x="{x}" y="{y}" width="{right - x}" height="{bottom + 38 - y}" fill="none" stroke="{color}" stroke-width="3"/>'
        yield f'<rect x="{left}" y="{top}" width="{width}" height="27" fill="{color}"/>'
        yield f'<text x="{left + 8}" y="{top + 20}" fill="white">{escape(label)}</text>'
    yield "</g>"


def render(record, threshold):
    path = DATA / record["image"]
    with Image.open(path) as image:
        scale = WIDTH / image.width
        height = round(image.height * scale)
    encoded = base64.b64encode(path.read_bytes()).decode()
    shown = [p for p in record["predictions"] if p["score"] >= threshold]
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {2 * WIDTH + 20} {height + 40}" font-family="DejaVu Sans, sans-serif" font-size="18" font-weight="bold">',
            f'<defs><image id="scene" width="{WIDTH}" height="{height}" href="data:image/jpeg;base64,{encoded}"/></defs>',
            *panel(record["targets"], "Ground truth", "#007568", 0, scale),
            *panel(
                shown,
                f"Predictions   /   score ≥ {threshold:.0%}",
                "#2256b6",
                WIDTH + 20,
                scale,
            ),
            "</svg>",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="fasterrcnn", help="Model folder under results/"
    )
    parser.add_argument("--threshold", type=float, default=0.30, help="Display only")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    output = Path("report") / args.model
    output.mkdir(parents=True, exist_ok=True)
    for split, ids in SCENES.items():
        source = Path("results") / args.model / f"{split}.jsonl"
        if not source.is_file():
            parser.error(f"Missing {source}. Run inference on this split first.")
        with source.open() as stream:
            scenes = {
                r["image_id"]: r
                for r in map(json.loads, stream)
                if r["image_id"] in ids
            }
        for key in ids:
            if key not in scenes:
                parser.error(f"Missing image {key} in {source}")
            filename = output / f"{split}_{key}.svg"
            filename.write_text(render(scenes[key], args.threshold), encoding="utf-8")
            print(filename)


if __name__ == "__main__":
    main()
