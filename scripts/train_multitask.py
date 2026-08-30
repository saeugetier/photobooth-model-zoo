"""
train_multitask.py
==================
Train a single YOLO11-nano segmentation model that handles both tasks in
one forward pass:

  Class 0 – foreground  : person / tie / cup instance masks
                          (used to remove background in the photobooth)
  Class 1 – open_hand   : raised open-hand region mask
                          (triggers a photo capture)
  Class 2 – hand        : any other visible hand region mask
                          (detected but does not trigger a capture)

By encoding gesture detection as an extra segmentation class the backbone
and neck are shared, eliminating the overhead of running two separate
inference passes at runtime.

This script is called internally by train_combined.py.  Run train_combined.py
as the primary entry point; use this script only for standalone training.

Usage
-----
    python scripts/train_multitask.py

    # Reduce batch for 6 GB VRAM
    python scripts/train_multitask.py --batch 4

    # Full example
    python scripts/train_multitask.py \\
        --config configs/training_config.yaml \\
        --batch 6 \\
        --epochs 150 \\
        --device cuda

The dataset must already be prepared by prepare_dataset.py (which creates
<data_dir>/combined/ and <data_dir>/dataset_combined.yaml).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a single YOLO11n-seg model for segmentation + gesture"
    )
    p.add_argument("--config", default="configs/training_config.yaml",
                   help="Path to training_config.yaml")
    p.add_argument("--batch", type=int,
                   help="Batch size (reduce to 4–6 for 6 GB VRAM)")
    p.add_argument("--epochs", type=int, help="Number of training epochs")
    p.add_argument("--imgsz", type=int, help="Input image size")
    p.add_argument("--device",
                   help="Device: '' (auto), 'cpu', '0' (first GPU), 'cuda'")
    p.add_argument("--workers", type=int, help="DataLoader workers")
    p.add_argument("--weights",
                   help="Override combined_model_weights from config")
    p.add_argument("--data",
                   help="Override path to dataset_combined.yaml")
    p.add_argument("--resume", action="store_true",
                   help="Resume training from the last checkpoint")
    p.add_argument("--patience", type=int,
                   help="Early-stopping patience (0 = disabled)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    weights = args.weights or cfg.get("combined_model_weights", "yolo11n-seg.pt")
    data_dir = Path(cfg.get("data_dir", "./data/coco_merged"))
    data_yaml = args.data or str(data_dir / "dataset_combined.yaml")
    batch = args.batch if args.batch is not None else cfg.get("batch", 8)
    epochs = args.epochs if args.epochs is not None else cfg.get("epochs", 100)
    imgsz = args.imgsz if args.imgsz is not None else cfg.get("imgsz", 640)
    device = args.device if args.device is not None else cfg.get("device", "")
    workers = args.workers if args.workers is not None else cfg.get("workers", 8)
    project = cfg.get("combined_project", "runs/combined")
    name = cfg.get("combined_name", "photobooth")
    patience = args.patience if args.patience is not None else cfg.get("patience", 50)
    seed = cfg.get("seed", 42)

    if not Path(data_yaml).exists():
        print(
            f"ERROR: dataset YAML not found at '{data_yaml}'. "
            "Run scripts/prepare_dataset.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "ERROR: ultralytics is not installed. Run: pip install ultralytics",
            file=sys.stderr,
        )
        sys.exit(1)

    print("=" * 60)
    print("Combined Segmentation + Gesture Training (single YOLO11n-seg model)")
    print("=" * 60)
    print(f"  weights  : {weights}")
    print(f"  data     : {data_yaml}")
    print(f"  batch    : {batch}")
    print(f"  epochs   : {epochs}")
    print(f"  imgsz    : {imgsz}")
    print(f"  device   : {device or 'auto'}")
    print(f"  project  : {project}/{name}")
    print("  classes  : foreground (0)  open_hand (1)  hand (2)")
    print("=" * 60)

    model = YOLO(weights)

    train_kwargs: dict = dict(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device,
        project=project,
        name=name,
        patience=patience,
        seed=seed,
        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=0.5,
        close_mosaic=10,
    )

    if args.resume:
        last_ckpt = Path(project) / name / "weights" / "last.pt"
        if not last_ckpt.exists():
            print(
                f"ERROR: No checkpoint found at '{last_ckpt}'. "
                "Cannot resume training.",
                file=sys.stderr,
            )
            sys.exit(1)
        resume_model = YOLO(str(last_ckpt))
        resume_model.train(resume=True, **train_kwargs)
        val_model = resume_model
    else:
        results = model.train(**train_kwargs)
        best_pt = Path(results.save_dir) / "weights" / "best.pt"
        print("\nTraining complete.")
        print(f"Best model saved to: {best_pt}")
        val_model = model

    print("\nRunning validation …")
    val_results = val_model.val(data=data_yaml, imgsz=imgsz, batch=batch, device=device)
    print(f"Validation mask mAP50-95: {val_results.seg.map:.4f}")


if __name__ == "__main__":
    main()
