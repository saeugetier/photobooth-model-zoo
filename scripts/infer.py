"""
infer.py
========
Real-time inference using the single combined YOLOv8n-seg model.

The model detects three classes in one forward pass:
  Class 0 – foreground  : overlaid as a green mask on the camera feed
  Class 1 – open_hand   : triggers a photo capture
  Class 2 – hand        : drawn as an orange box (no trigger)

A photo capture is triggered when the model detects an "open_hand" (class 1)
with confidence above conf_gest threshold, subject to a cooldown period.

Usage
-----
    # Use defaults from config
    python scripts/infer.py

    # Override weights and thresholds
    python scripts/infer.py \\
        --weights runs/combined/photobooth/weights/best.pt \\
        --conf 0.5

    # Save captured photos to a custom directory
    python scripts/infer.py --output-dir ./captures

Press 'q' to quit the live window.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Live inference: combined seg+gesture model → photo trigger"
    )
    p.add_argument("--config", default="configs/training_config.yaml")
    p.add_argument("--weights",
                   help="Override combined_weights from config")
    p.add_argument("--conf", type=float,
                   help="Detection confidence threshold (used for all classes)")
    p.add_argument("--conf-gest", type=float,
                   help="Minimum confidence to trigger a photo (class 1 only)")
    p.add_argument("--camera", type=int, help="OpenCV camera index")
    p.add_argument("--imgsz", type=int, help="Inference image size")
    p.add_argument("--device", help="Device: '' (auto), 'cpu', '0'")
    p.add_argument("--output-dir", default="captures",
                   help="Directory where triggered photos are saved")
    p.add_argument("--cooldown", type=float, default=3.0,
                   help="Minimum seconds between consecutive photo captures")
    p.add_argument("--no-display", action="store_true",
                   help="Disable the live OpenCV window (headless mode)")
    return p.parse_args(argv)


# ─────────────────────────────────────────────────────────────────────────────
# Overlay helpers
# ─────────────────────────────────────────────────────────────────────────────

def _apply_mask_overlay(
    frame: np.ndarray,
    mask: np.ndarray,
    colour: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.4,
) -> np.ndarray:
    """Blend a binary mask onto *frame* with the given colour and transparency."""
    overlay = frame.copy()
    overlay[mask > 0] = colour
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


def _save_photo(frame: np.ndarray, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = output_dir / f"capture_{ts}.jpg"
    cv2.imwrite(str(path), frame)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    weights = args.weights or cfg.get(
        "combined_weights",
        "runs/combined/photobooth/weights/best.pt",
    )
    # General detection confidence (lower bound for any class to appear)
    conf = args.conf if args.conf is not None else cfg.get("conf_seg", 0.5)
    # Minimum confidence specifically required to trigger a photo
    conf_gest = args.conf_gest if args.conf_gest is not None else cfg.get("conf_gest", 0.6)
    camera_idx = args.camera if args.camera is not None else cfg.get("camera_index", 0)
    imgsz = args.imgsz or cfg.get("imgsz", 640)
    device = args.device if args.device is not None else cfg.get("device", "")
    output_dir = Path(args.output_dir)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics is not installed.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading combined model: {weights}")
    if not Path(weights).exists():
        print(f"ERROR: Model not found at '{weights}'.", file=sys.stderr)
        sys.exit(1)
    model = YOLO(weights)

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera index {camera_idx}.", file=sys.stderr)
        sys.exit(1)

    print("\nRunning … Press 'q' to quit.")
    last_capture_time = 0.0
    flash_until = 0.0

    consecutive_failures = 0
    max_failures = 10

    # Class IDs (must match the training dataset)
    CLS_FOREGROUND = 0
    CLS_OPEN_HAND = 1
    CLS_HAND = 2
    CLASS_COLOURS = {
        CLS_FOREGROUND: (0, 255, 0),    # green mask
        CLS_OPEN_HAND:  (0, 0, 255),    # red box (trigger)
        CLS_HAND:       (0, 165, 255),  # orange box
    }

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    print(
                        f"ERROR: Camera failed {max_failures} consecutive times. Stopping."
                    )
                    break
                continue
            consecutive_failures = 0

            display = frame.copy()

            # ── Single forward pass ────────────────────────────────────────
            results = model.predict(
                frame, imgsz=imgsz, conf=conf, device=device, verbose=False
            )[0]

            gesture_triggered = False

            # ── Foreground mask overlay (class 0) ──────────────────────────
            if results.masks is not None:
                combined_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                for mask_data, box in zip(results.masks.data, results.boxes):
                    if int(box.cls[0]) != CLS_FOREGROUND:
                        continue
                    mask_np = mask_data.cpu().numpy().astype(np.uint8)
                    if mask_np.shape != frame.shape[:2]:
                        mask_np = cv2.resize(
                            mask_np, (frame.shape[1], frame.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    combined_mask = cv2.bitwise_or(combined_mask, mask_np)
                display = _apply_mask_overlay(
                    display, combined_mask, CLASS_COLOURS[CLS_FOREGROUND]
                )

            # ── Hand detections (class 1 + 2) ──────────────────────────────
            for box in results.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in (CLS_OPEN_HAND, CLS_HAND):
                    continue
                conf_val = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                colour = CLASS_COLOURS[cls_id]
                label = results.names[cls_id]
                cv2.rectangle(display, (x1, y1), (x2, y2), colour, 2)
                cv2.putText(
                    display, f"{label} {conf_val:.2f}",
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2,
                )
                if cls_id == CLS_OPEN_HAND and conf_val >= conf_gest:
                    gesture_triggered = True

            # ── Photo capture ──────────────────────────────────────────────
            now = time.monotonic()
            if gesture_triggered and (now - last_capture_time) >= args.cooldown:
                photo_path = _save_photo(frame, output_dir)
                print(f"[CAPTURE] {photo_path}")
                last_capture_time = now
                flash_until = now + 0.3

            if now < flash_until:
                display = cv2.addWeighted(
                    np.full_like(display, 255), 0.6, display, 0.4, 0
                )
                cv2.putText(display, "PHOTO!", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 200, 0), 4)

            cv2.putText(display, "Open hand to capture photo",
                        (10, display.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            if not args.no_display:
                cv2.imshow("Photobooth", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("Inference stopped.")


if __name__ == "__main__":
    main()

