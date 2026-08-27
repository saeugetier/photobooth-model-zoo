"""
train_combined.py
=================
Unified orchestrator that runs the full training pipeline:
  1. (Optionally) prepare the dataset
  2. Train the single combined segmentation + gesture model

The combined model is a YOLOv8n-seg with 3 classes:
  0 = foreground  (person / tie / cup masks)
  1 = open_hand   (raised open hand → triggers photo)
  2 = hand        (any other visible hand → no trigger)

Usage
-----
    # Prepare data + train the combined model
    python scripts/train_combined.py

    # Skip data preparation (dataset already ready)
    python scripts/train_combined.py --skip-prepare

    # Reduce batch for 6 GB VRAM
    python scripts/train_combined.py --batch 4

    # Full example
    python scripts/train_combined.py \\
        --config configs/training_config.yaml \\
        --batch 6 \\
        --epochs 150 \\
        --device cuda \\
        --skip-download
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the repository root is on sys.path so that `scripts.*` sub-modules can
# be imported regardless of the working directory the script is invoked from.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import yaml


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Full training pipeline: data prep → combined seg+gesture model"
    )
    p.add_argument("--config", default="configs/training_config.yaml",
                   help="Path to training_config.yaml")
    # Data preparation
    p.add_argument("--skip-prepare", action="store_true",
                   help="Skip dataset preparation (dataset already exists)")
    p.add_argument("--skip-download", action="store_true",
                   help="Skip downloading COCO (images/annotations already present)")
    p.add_argument("--annotation-source",
                   choices=["coco2017", "wholebody", "both"],
                   help="Override annotation_source from config")
    # Training
    p.add_argument("--batch", type=int,
                   help="Batch size (reduce to 4–6 for 6 GB VRAM)")
    p.add_argument("--epochs", type=int, help="Number of training epochs")
    p.add_argument("--imgsz", type=int, help="Input image size")
    p.add_argument("--device",
                   help="Device: '' (auto), 'cpu', '0' (first GPU), 'cuda'")
    p.add_argument("--workers", type=int, help="DataLoader workers")
    p.add_argument("--weights",
                   help="Override combined_model_weights from config")
    p.add_argument("--resume", action="store_true",
                   help="Resume training from the last checkpoint")
    return p.parse_args(argv)


def _forward_args(args: argparse.Namespace, extra: list[str] | None = None) -> list[str]:
    """Build a list of CLI args to forward to sub-scripts."""
    fwd: list[str] = ["--config", args.config]
    if args.batch is not None:
        fwd += ["--batch", str(args.batch)]
    if args.epochs is not None:
        fwd += ["--epochs", str(args.epochs)]
    if args.imgsz is not None:
        fwd += ["--imgsz", str(args.imgsz)]
    if args.device is not None:
        fwd += ["--device", args.device]
    if args.workers is not None:
        fwd += ["--workers", str(args.workers)]
    if args.resume:
        fwd.append("--resume")
    if extra:
        fwd.extend(extra)
    return fwd


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    print("=" * 60)
    print("Photobooth Model Zoo – Combined Training Pipeline")
    print("=" * 60)

    # ── Step 1: Dataset preparation ───────────────────────────────────────
    if not args.skip_prepare:
        print("\n[1/2] Preparing dataset …")
        from scripts.prepare_dataset import main as prepare_main

        prep_args: list[str] = ["--config", args.config]
        if args.skip_download:
            prep_args.append("--skip-download")
        if args.annotation_source:
            prep_args += ["--annotation-source", args.annotation_source]
        prepare_main(prep_args)
    else:
        print("\n[1/2] Skipping dataset preparation (--skip-prepare)")

    # ── Step 2: Combined model ────────────────────────────────────────────
    print("\n[2/2] Training combined segmentation + gesture model …")
    from scripts.train_multitask import main as multitask_main

    mt_extra = []
    if args.weights:
        mt_extra += ["--weights", args.weights]
    multitask_main(_forward_args(args, mt_extra))

    # ── Summary ────────────────────────────────────────────────────────────
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_out = (
        Path(cfg.get("combined_project", "runs/combined"))
        / cfg.get("combined_name", "photobooth")
    )

    print("\n" + "=" * 60)
    print("Pipeline finished.")
    print(f"  Combined model : {model_out}/weights/best.pt")
    print("=" * 60)


if __name__ == "__main__":
    main()

