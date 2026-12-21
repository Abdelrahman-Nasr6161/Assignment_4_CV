# Assignment 4 | Object detection
Computer Vision • Team of three • Due Tuesday, 22 December 2026

## Dataset downloads | Checklist for each teammate
- [ ] COCO 2017 validation • 5,000 images and instance annotations (1.07 GB).
- [ ] Pascal VOC 2007 test • 4,952 images and XML annotations (451 MB).
- Run python3.12 setup_data.py once for both. Check each box after the script reports ready.
- [ ] Training results • Use python3.12 setup_data.py --train for COCO train2017 and VOC 2007 trainval (about 20 GB). Evaluate only train IDs for these rows.

## Abdel Rahman Nasr (ID 22010887) | Faster R-CNN and datasets
- Run Faster R-CNN and explain how its proposal and classification stages work.
- Prepare COCO 2017 and Pascal VOC 2007 loaders. Share split lists, image IDs, ground-truth boxes and the COCO-to-VOC class mapping, including synonyms.
- Give everyone the same sample images for an early test. Write the dataset section and check that the submitted code runs from the README.

## Lojine Sameh (ID 22011054) | RetinaNet and evaluation
- Run RetinaNet and explain how focal loss handles the imbalance between foreground and background examples.
- Validate the shared evaluator. For every model and split, report mean matched IoU and AP per class, then mean matched IoU and mAP per dataset. Use both @0.50 and @0.50–0.95.
- Check misses and ignored objects. Combine the CSVs with separate rows for all 80 COCO and 20 VOC classes, plus each dataset total.

## Sama Yosri (ID 22010819) | SSD300 and visualizations
- Run SSD300 and explain how it detects objects at different scales.
- Build a shared plotting function. Show ground truth and predictions side by side with labels and confidence scores. Assemble the test image figures and report.
- For the optional bonus, visualize feature maps from three SSD300 layers for the same image. Label the layers and describe what changes with depth.

## What each member delivers
- Use pretrained Torchvision weights with each model’s required preprocessing. Run your detector on both datasets. Save image IDs, boxes in original pixel coordinates (x1, y1, x2, y2), labels and scores for the shared evaluator.
- Submit your code, results and annotated examples. For each dataset, explain one success and one failure using evidence from the image and predictions.

## Team schedule and final review
- 21 Dec • Agree on splits and test all three models on the same few images before full runs. Use COCO validation and VOC test for evaluation. The PDF also requests training results. Include separate train rows and disclose any sampling or overlap with pretraining.
- 22 Dec • Write the comparison together. This carries the most marks. Use the same scenes to compare missed objects, false positives and box accuracy. Connect the evidence to architecture and check whether the model rankings change across datasets.
- Before submission • Abdel Rahman Nasr checks code and run instructions. Lojine Sameh checks all results against saved outputs. Sama Yosri compiles the report, comparison and test images. All three review the final package and nominate one person to submit.
