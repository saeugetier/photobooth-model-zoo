"""
infer.py
========
Real-time inference: foreground segmentation + open-hand gesture detection.

A photo capture is *triggered* when:
  • The gesture model detects an "open_hand" (class 1) with confidence
    above conf_gest threshold.

The foreground mask (class 0 of the segmentation model) is overlaid on the
live camera feed at all times.

Usage
-----
    # Use defaults from config
    python scripts/infer.py

    # Override weights and thresholds
    python scripts/infer.py \\
        --seg-weights runs/segment/foreground/weights/best.pt \\
        --gesture-weights runs/gesture/open_hand/weights/best.pt \\
        --conf-seg 0.5 --conf-gest 0.6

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
        description="Live inference: segmentation + gesture → photo trigger"
    )
    p.add_argument("--config", default="configs/training_config.yaml")
    p.add_argument("--seg-weights", help="Override seg_weights from config")
    p.add_argument("--gesture-weights", help="Override gesture_weights from config")
    p.add_argument("--conf-seg", type=float, help="Segmentation confidence threshold")
    p.add_argument("--conf-gest", type=float, help="Gesture confidence threshold")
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


def _draw_gesture_boxes(
    frame: np.ndarray,
    results,
    conf_threshold: float,
) -> bool:
    """
    Draw detected hand boxes; return True if an open-hand gesture is found.
    """
    gesture_detected = False
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = results.names[cls_id]
        colour = (0, 0, 255) if cls_id == 1 else (200, 200, 200)
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(
            frame, f"{label} {conf:.2f}",
            (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2
        )
        if cls_id == 1:  # open_hand
            gesture_detected = True
    return gesture_detected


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

    seg_weights = args.seg_weights or cfg.get("seg_weights",
        "runs/segment/foreground/weights/best.pt")
    gest_weights = args.gesture_weights or cfg.get("gesture_weights",
        "runs/gesture/open_hand/weights/best.pt")
    conf_seg = args.conf_seg if args.conf_seg is not None else cfg.get("conf_seg", 0.5)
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

    # Load models
    print(f"Loading segmentation model: {seg_weights}")
    if not Path(seg_weights).exists():
        print(f"ERROR: Segmentation model not found at '{seg_weights}'.", file=sys.stderr)
        sys.exit(1)
    seg_model = YOLO(seg_weights)

    print(f"Loading gesture model: {gest_weights}")
    if not Path(gest_weights).exists():
        print(f"ERROR: Gesture model not found at '{gest_weights}'.", file=sys.stderr)
        sys.exit(1)
    gest_model = YOLO(gest_weights)

    # Open camera
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera index {camera_idx}.", file=sys.stderr)
        sys.exit(1)

    print("\nRunning … Press 'q' to quit.")
    last_capture_time = 0.0
    flash_until = 0.0  # timestamp until which to show capture flash

    consecutive_failures = 0
    max_failures = 10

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

            # ── Segmentation ───────────────────────────────────────────────
            seg_results = seg_model.predict(
                frame, imgsz=imgsz, conf=conf_seg, device=device, verbose=False
            )[0]

            if seg_results.masks is not None:
                # Merge all foreground masks into one binary mask
                combined_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                for m in seg_results.masks.data:
                    mask_np = m.cpu().numpy().astype(np.uint8)
                    # Resize to original frame dimensions if needed
                    if mask_np.shape != frame.shape[:2]:
                        mask_np = cv2.resize(
                            mask_np, (frame.shape[1], frame.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    combined_mask = cv2.bitwise_or(combined_mask, mask_np)
                display = _apply_mask_overlay(display, combined_mask)

            # ── Gesture detection ──────────────────────────────────────────
            gest_results = gest_model.predict(
                frame, imgsz=imgsz, conf=conf_gest, device=device, verbose=False
            )[0]

            gesture_triggered = _draw_gesture_boxes(display, gest_results, conf_gest)

            # ── Photo capture ──────────────────────────────────────────────
            now = time.monotonic()
            if gesture_triggered and (now - last_capture_time) >= args.cooldown:
                photo_path = _save_photo(frame, output_dir)
                print(f"[CAPTURE] {photo_path}")
                last_capture_time = now
                flash_until = now + 0.3  # 300 ms white flash

            # Flash overlay when a photo is captured
            if now < flash_until:
                display = cv2.addWeighted(
                    np.full_like(display, 255), 0.6, display, 0.4, 0
                )
                cv2.putText(display, "PHOTO!", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 200, 0), 4)

            # Status text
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
