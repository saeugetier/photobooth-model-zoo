"""
train_segmentation.py
======================
Train a YOLO11-nano segmentation model that produces a single foreground mask
(merging: person, tie, cup/mug → class 0 "foreground").

Usage
-----
    python scripts/train_segmentation.py [--config configs/training_config.yaml]
                                         [--batch 8] [--epochs 100]
                                         [--device cuda] [--resume]

The dataset must already be prepared by prepare_dataset.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train YOLO11n-seg for foreground segmentation"
    )
    p.add_argument("--config", default="configs/training_config.yaml",
                   help="Path to training_config.yaml")
    p.add_argument("--batch", type=int, help="Override batch size from config")
    p.add_argument("--epochs", type=int, help="Override number of epochs from config")
    p.add_argument("--imgsz", type=int, help="Override image size from config")
    p.add_argument("--device", help="Override device from config (e.g. 'cpu', '0', 'cuda')")
    p.add_argument("--workers", type=int, help="Override number of dataloader workers")
    p.add_argument("--weights", help="Override seg_model_weights from config")
    p.add_argument("--data", help="Override path to dataset_seg.yaml")
    p.add_argument("--resume", action="store_true",
                   help="Resume training from the last checkpoint")
    p.add_argument("--patience", type=int, help="Early-stopping patience (0 = disabled)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Resolve parameters (CLI overrides config)
    weights = args.weights or cfg.get("seg_model_weights", "yolo11n-seg.pt")
    data_dir = Path(cfg.get("data_dir", "./data/coco_merged"))
    data_yaml = args.data or str(data_dir / "dataset_seg.yaml")
    batch = args.batch if args.batch is not None else cfg.get("batch", 8)
    epochs = args.epochs if args.epochs is not None else cfg.get("epochs", 100)
    imgsz = args.imgsz if args.imgsz is not None else cfg.get("imgsz", 640)
    device = args.device if args.device is not None else cfg.get("device", "")
    workers = args.workers if args.workers is not None else cfg.get("workers", 8)
    project = cfg.get("seg_project", "runs/segment")
    name = cfg.get("seg_name", "foreground")
    patience = args.patience if args.patience is not None else cfg.get("patience", 50)
    seed = cfg.get("seed", 42)

    # Validate dataset YAML exists
    if not Path(data_yaml).exists():
        print(
            f"ERROR: dataset YAML not found at '{data_yaml}'. "
            "Run scripts/prepare_dataset.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Import Ultralytics here so the script can be imported without ultralytics installed
    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "ERROR: ultralytics is not installed. Run: pip install ultralytics",
            file=sys.stderr,
        )
        sys.exit(1)

    print("=" * 60)
    print("Foreground Segmentation Training")
    print("=" * 60)
    print(f"  weights : {weights}")
    print(f"  data    : {data_yaml}")
    print(f"  batch   : {batch}")
    print(f"  epochs  : {epochs}")
    print(f"  imgsz   : {imgsz}")
    print(f"  device  : {device or 'auto'}")
    print(f"  project : {project}/{name}")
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
        # Augmentation tweaks for portrait / person segmentation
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
        # When resuming, load the last checkpoint rather than the base weights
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
        print("\nTraining complete.")
        print(f"Best model saved to: {results.save_dir}/weights/best.pt")
        val_model = model

    # Quick validation pass
    print("\nRunning validation …")
    val_results = val_model.val(data=data_yaml, imgsz=imgsz, batch=batch, device=device)
    print(f"Validation mAP50-95 (mask): {val_results.seg.map:.4f}")


if __name__ == "__main__":
    main()
