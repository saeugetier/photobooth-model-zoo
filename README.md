# photobooth-model-zoo

A collection of YOLO-based models for a smart photobooth application.

## Overview

The project trains two YOLOv8-nano models:

| Model | Task | Output |
|---|---|---|
| `yolov8n-seg` | Foreground segmentation | Single mask: person + tie + cup/mug |
| `yolov8n-pose` | Hand gesture detection | Class 0 = no gesture, Class 1 = open raised hand |

A photo is captured automatically when the gesture model detects an **open raised hand**.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset

Downloads COCO 2017 images + annotations and COCO-WholeBody hand keypoints,
merges them, and converts everything to YOLO format.

```bash
python scripts/prepare_dataset.py --config configs/training_config.yaml
```

Skip the download step if you already have the raw data:

```bash
python scripts/prepare_dataset.py --skip-download
```

### 3. Train both models

```bash
# Default (batch=8, ~6 GB VRAM)
python scripts/train_combined.py

# Reduce batch for GPUs with ≤6 GB VRAM
python scripts/train_combined.py --batch 4

# Full example
python scripts/train_combined.py \
    --batch 6 \
    --epochs 150 \
    --device cuda \
    --skip-download
```

Train a single model:

```bash
python scripts/train_segmentation.py --batch 8
python scripts/train_gesture.py --batch 8
```

### 4. Run live inference

```bash
python scripts/infer.py \
    --seg-weights runs/segment/foreground/weights/best.pt \
    --gesture-weights runs/gesture/open_hand/weights/best.pt
```

Press **q** to quit the window. Captured photos are saved to `./captures/`.

## Configuration

All parameters are in `configs/training_config.yaml`:

| Parameter | Default | Description |
|---|---|---|
| `batch` | `8` | Training batch size. Reduce to 4–6 for 6 GB VRAM |
| `epochs` | `100` | Training epochs |
| `imgsz` | `640` | Input image size |
| `device` | `""` (auto) | Training device (`cpu`, `0`, `cuda`) |
| `foreground_coco_ids` | `[1, 27, 47]` | COCO category IDs merged into foreground mask |
| `annotation_source` | `both` | `coco2017`, `wholebody`, or `both` |
| `raise_threshold` | `0.05` | Fraction of image height wrist must be above shoulder |
| `min_extended_fingers` | `4` | Minimum fingers extended to classify as open hand |
| `conf_seg` | `0.5` | Segmentation inference confidence threshold |
| `conf_gest` | `0.6` | Gesture inference confidence threshold |

## Dataset

- **COCO 2017** — instance segmentation annotations for person, tie, cup
- **COCO WholeBody** — extends COCO 2017 with 21-keypoint hand annotations

Both datasets share the same image IDs and are merged automatically by
`prepare_dataset.py`.

## Repository Structure

```
photobooth-model-zoo/
├── configs/
│   └── training_config.yaml   # all hyperparameters
├── models/
│   └── coco.names             # COCO class names
├── scripts/
│   ├── prepare_dataset.py     # download, merge, convert to YOLO format
│   ├── train_segmentation.py  # train foreground segmentation model
│   ├── train_gesture.py       # train gesture detection model
│   ├── train_combined.py      # unified training orchestrator
│   └── infer.py               # live inference + photo trigger
└── requirements.txt
```
