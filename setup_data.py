"""Download and check evaluation or training splits. Requires Python 3.12 and curl."""

import argparse
import hashlib
import json
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
CACHE = DATA / "downloads"
COCO = "https://s3.amazonaws.com/images.cocodataset.org/"
COCO_IMAGES = {
    "val": (815585330, 5000),
    "train": (19336861798, 118287),
}
VOC_ARCHIVES = {
    "test": ("test", 451020800, "b6e924de25625d8de591ea690078ad9f", 4952),
    "train": ("trainval", 460032000, "c52e279531787c972589f7e41ab4ae64", 2501),
}


def fetch(url, size, wait):
    path = CACHE / url.split("/")[-1]
    print(f"Waiting for {path.name}" if wait else f"Checking {path.name}", flush=True)
    while not path.exists() or path.stat().st_size < size:
        if wait:
            time.sleep(15)
        else:
            subprocess.run(
                ["curl", "-fL", "--retry", "5", "-C", "-", "-o", path, url], check=True
            )
            break
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected size for {path}")
    return path


def check_images(paths, expected):
    if len(paths) != expected or len(set(paths)) != expected:
        raise ValueError(f"Expected {expected} unique images")
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty file {path}")


def prepare_coco(split, wait):
    size, count = COCO_IMAGES[split]
    name = f"{split}2017"
    archive = fetch(COCO + f"zips/{name}.zip", size, wait)
    with zipfile.ZipFile(archive) as images:
        images.extractall(DATA / "coco")
    archive = fetch(COCO + "annotations/annotations_trainval2017.zip", 252907541, wait)
    with zipfile.ZipFile(archive) as annotations:
        labels = annotations.extract(
            f"annotations/instances_{name}.json", DATA / "coco"
        )
    records = json.loads(Path(labels).read_text())["images"]
    check_images([DATA / "coco" / name / r["file_name"] for r in records], count)
    print(f"COCO {split} ready ({count:,} images)", flush=True)


def prepare_voc(split, wait):
    name, size, checksum, count = VOC_ARCHIVES[split]
    url = f"https://data.pjreddie.com/files/VOC{name}_06-Nov-2007.tar"
    archive = fetch(url, size, wait)
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "md5").hexdigest() != checksum:
            raise ValueError(f"VOC {split} archive checksum mismatch")
    with tarfile.open(archive) as voc:
        voc.extractall(DATA, filter="data")
    root = DATA / "VOCdevkit/VOC2007"
    ids = (root / "ImageSets/Main" / f"{split}.txt").read_text().split()
    for folder, suffix in [("JPEGImages", ".jpg"), ("Annotations", ".xml")]:
        check_images([root / folder / (key + suffix) for key in ids], count)
    print(f"VOC {split} ready ({count:,} images)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wait", action="store_true", help="Use an existing download in progress"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Download training splits instead (about 20 GB)",
    )
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    prepare_coco("train" if args.train else "val", args.wait)
    prepare_voc("train" if args.train else "test", args.wait)
