# photobooth-model-zoo

A collection of YOLO-based models for a smart photobooth application.

## Overview

The project trains a **single** YOLO11-nano segmentation model that handles
both background removal and gesture detection in **one forward pass**:

| Class | Name | Meaning |
|---|---|---|
| 0 | `foreground` | Person / tie / cup mask → background removal |
| 1 | `open_hand` | Raised open hand → **triggers photo capture** |
| 2 | `hand` | Any other visible hand → no trigger |

Using a single model avoids running two separate inference passes, reducing
compute load at runtime.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset

Downloads COCO 2017 images + annotations and COCO-WholeBody hand keypoints,
merges them, and converts everything to YOLO segmentation format.

```bash
python scripts/prepare_dataset.py --config configs/training_config.yaml
```

Skip the download step if you already have the raw data:

```bash
python scripts/prepare_dataset.py --skip-download
```

### 3. Train the combined model

**`train_combined.py` is the primary entry point.** It runs dataset
preparation (optional) and then calls `train_multitask.py` internally to
train the single combined YOLO11n-seg model.

```bash
# Default (batch=8, ~6 GB VRAM)
python scripts/train_combined.py

# Reduce batch for GPUs with ≤6 GB VRAM
python scripts/train_combined.py --batch 4

# Skip dataset download if already present
python scripts/train_combined.py --skip-download

# Full example
python scripts/train_combined.py \
    --batch 6 \
    --epochs 150 \
    --device cuda \
    --skip-download
```

> **Note:** `train_multitask.py` can also be run directly if the dataset is
> already prepared and you only want to (re-)train the model without touching
> the data pipeline.

### 4. Run live inference

```bash
python scripts/infer.py \
    --weights runs/combined/photobooth/weights/best.pt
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
| `conf_seg` | `0.5` | General detection confidence threshold |
| `conf_gest` | `0.6` | Minimum confidence for open_hand to trigger a photo |

## Dataset

- **COCO 2017** — instance segmentation annotations for person, tie, cup
- **COCO WholeBody** — extends COCO 2017 with 21-keypoint hand annotations

Both datasets share the same image IDs and are merged automatically by
`prepare_dataset.py`. Open-hand labels are derived from the WholeBody hand
keypoints using a heuristic (wrist above shoulder + ≥4 fingers extended). The
hand polygon is the convex hull of the 21 visible hand keypoints.

## Repository Structure

```
photobooth-model-zoo/
├── configs/
│   └── training_config.yaml   # all hyperparameters
├── models/
│   └── coco.names             # COCO class names
├── scripts/
│   ├── prepare_dataset.py     # download, merge, convert to YOLO format
│   ├── train_combined.py      # ← PRIMARY entry point: data prep + model training
│   ├── train_multitask.py     # train single combined model (called by train_combined.py)
│   ├── train_segmentation.py  # standalone foreground-only model (optional)
│   ├── train_gesture.py       # standalone gesture-only model (optional)
│   └── infer.py               # live inference + photo trigger
└── requirements.txt
```
