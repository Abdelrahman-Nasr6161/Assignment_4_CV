# Assignment 4 | Object detection

## Quick start

Use Python 3.12, uv and curl. Run the downloader once per machine. If a download stops, repeat the command to resume.

```sh
python3.12 setup_data.py
uv run --extra cpu detect.py --limit 5
```

The second command runs pretrained Faster R-CNN on the first five images of each split. Remove `--limit 5` for the full evaluation. Choose one backend for every uv run. For NVIDIA systems compatible with CUDA 12.8, use `uv run --extra cuda detect.py --limit 5`. The first CUDA install downloads several GB. The first inference also downloads the weights.

| Option | Effect |
|---|---|
| `--dataset coco` or `--dataset voc` | Run one dataset. Both run by default. |
| `--limit N` | Use the first N images in deterministic order per split. Sample outputs have separate filenames. |
| `--train` | Evaluate separately installed training data with the same weights. No training takes place. |
| `--device cpu` | Force CPU execution even when CUDA is available. |

Run the offline tests with `uv run --extra cpu python -m unittest`.

## Data and shared interface

The evaluation archives total 1.52 GB. Allow about 3 GB including extraction. Git ignores data and generated results. Only use `setup_data.py --wait` when a separate process is already downloading the archives to `data/downloads/`.

- COCO 2017 uses `data/coco/val2017/` and `data/coco/annotations/instances_val2017.json`. Images are sorted by numeric ID. Training uses train2017 and instances_train2017.json.
- Pascal VOC 2007 uses `data/VOCdevkit/VOC2007/` in the order of `ImageSets/Main/test.txt`. Training uses train.txt from the trainval archive. VOC IDs retain leading zeros.
- `datasets.coco()` and `datasets.voc()` yield samples with an image ID, path and targets. Both use COCO names and zero-based box edges in original pixels (x1, y1, x2, y2). VOC predictions are restricted to the 20 mapped classes.
- Register additional Torchvision builders and weights in `MODELS` in detect.py. Each model uses its own weight transforms. Faster R-CNN uses ResNet-50 FPN V2, proposes regions on multiscale features, then classifies and refines the proposed boxes.

### Training-split table

Run `python3.12 setup_data.py --train` for COCO train2017 and VOC 2007 trainval. Allow about 20 GB of extra downloads and 41 GB of free disk space for archives and extraction. Then use `uv run --extra cpu detect.py --train` or the CUDA equivalent. Keep these rows separate because COCO training images overlap with pretraining.

## Results

Each run writes a JSONL file and a CSV under `results/<model>/`. Each JSONL line contains image_id, image (relative to data), targets and predictions. Both lists contain label and box. Predictions include score. Targets retain iscrowd or difficult. The detector's built-in score filtering and detection limits apply.

Each CSV has an ALL row and one row per class. Values are fractions from 0 to 1.

- **Mean IoU** averages true positive overlaps at the 0.50 matching threshold. The ALL row pools all matches. A blank means no matches. Compare matched and objects to see misses.
- **AP50** uses score-ranked predictions and 101 interpolated recall points. At each threshold a target can match once per image and class. Extra detections count as false positives. Matches to ignored VOC difficult objects or COCO crowd regions are excluded. Crowd overlap uses the fraction of the prediction covered.
- **AP50_95** averages class AP at ten thresholds from 0.50 through 0.95 in steps of 0.05. **mAP50** and **mAP50_95** average the corresponding scores across classes with eligible ground truth. A present class with no detections scores zero. An absent class has blank AP.

Both datasets use this shared evaluation protocol. The VOC scores use the same 101 recall points as COCO for comparison.

## Annotated examples

After the full evaluation, run `uv run --extra cpu visualize.py` to draw ground truth and detections side by side from the saved JSONL files. No model runs again. Use `--model` with another detector's results folder name to compare the same four images. The default score threshold of 0.30 applies only to the figures.

## Shared LaTeX report

The report starts in [main.tex](report/main.tex). The [compiled draft](report/main.pdf) uses standard pdfLaTeX. Upload [the source ZIP](report/Assignment4_LaTeX.zip) to Overleaf or build locally from the project root with `cd report && latexmk -pdf main.tex`.

| Contributor | Files under report/sections |
|---|---|
| Abdel Rahman Nasr | method.tex and fasterrcnn.tex |
| Lojine Sameh | retinanet.tex |
| Sama Yosri | ssd300.tex and bonus.tex |
| Everyone | comparison.tex and references.tex |

Add each model's PDF figures to its own figures directory and uncomment the matching scene commands. To convert newly generated SVGs from the project root, replace `retinanet` as needed and run

```sh
mkdir -p report/retinanet/figures
for file in report/retinanet/*.svg; do
    uvx --from cairosvg cairosvg "$file" -o "report/retinanet/figures/$(basename "$file" .svg).pdf"
done
```

Before submission, replace all draft prompts and pending table entries. Remove the bonus section if unused. The [COCO](report/fasterrcnn/coco_val.csv) and [VOC](report/fasterrcnn/voc_test.csv) tables contain the full Faster R-CNN evaluation results.
