"""
prepare_dataset.py
==================
Downloads COCO 2017 and/or COCO-WholeBody annotations, merges them, and
converts the result into the YOLO segmentation format expected by
Ultralytics YOLO11.

Output layout
─────────────
<data_dir>/
    images/
        train/   *.jpg
        val/     *.jpg
    labels/
        train/   *.txt   (YOLO polygon segmentation lines)
        val/     *.txt
    dataset_seg.yaml
    dataset_gesture.yaml

YOLO segmentation label format (one object per line):
    <class_id> <x1> <y1> <x2> <y2> … <xn> <yn>
    all coordinates normalised to [0, 1]

Gesture labels use YOLO keypoint format:
    <class_id> <cx> <cy> <w> <h> <kp1_x> <kp1_y> <kp1_v> …
    class 0 = no_gesture, class 1 = open_hand
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pycocotools import mask as coco_mask
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# COCO 2017 download URLs
# ─────────────────────────────────────────────────────────────────────────────
COCO_URLS = {
    "train_images": "https://images.cocodataset.org/zips/train2017.zip",
    "val_images": "https://images.cocodataset.org/zips/val2017.zip",
    "annotations": "https://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}

WHOLEBODY_URLS = {
    # Prefer stable mirrors or direct download URLs. The legacy Google Drive URL
    # included one-time query params that can expire and break dataset prep.
    "train": "https://huggingface.co/hngan/cocowholebody/resolve/main/coco_wholebody_train_v1.0.json?download=true",
    "val": "https://drive.google.com/uc?export=download&id=1N6VgwKnj8DeyGXCvp1eYgNbRmw6jdfrb",
}

# COCO category IDs that are merged into the single foreground class.
DEFAULT_FOREGROUND_IDS = {1, 27, 47}  # person, tie, cup(≈mug)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _download(url: str, dest: Path) -> None:
    """Download *url* to *dest* with a progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  [skip] {dest.name} already exists")
        return
    print(f"  Downloading {url} …")
    tmp = dest.with_suffix(".tmp")
    with urllib.request.urlopen(url) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def _extract_zip(zip_path: Path, dest_dir: Path) -> None:
    import zipfile

    print(f"  Extracting {zip_path.name} …")
    dest_dir = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            member_path = (dest_dir / member.filename).resolve()
            if dest_dir not in member_path.parents and member_path != dest_dir:
                raise ValueError(
                    f"Refusing to extract unsafe zip entry: {member.filename!r}"
                )
        zf.extractall(dest_dir)


def _ensure_coco_images(coco_dir: Path, split: str) -> Path:
    """Return the directory that contains the raw COCO images for *split*."""
    img_dir = coco_dir / f"{split}2017"
    if img_dir.exists() and any(img_dir.iterdir()):
        return img_dir
    zip_path = coco_dir / f"{split}2017.zip"
    _download(COCO_URLS[f"{split}_images"], zip_path)
    _extract_zip(zip_path, coco_dir)
    return img_dir


def _ensure_coco_annotations(coco_dir: Path, split: str) -> Path:
    """Return path to COCO instances annotation file."""
    ann_file = coco_dir / "annotations" / f"instances_{split}2017.json"
    if ann_file.exists():
        return ann_file
    zip_path = coco_dir / "annotations_trainval2017.zip"
    _download(COCO_URLS["annotations"], zip_path)
    _extract_zip(zip_path, coco_dir)
    return ann_file


def _ensure_wholebody_annotations(wb_dir: Path, split: str, *, urls: dict[str, str] | None = None) -> Path:
    """Return path to COCO-WholeBody annotation file."""
    ann_file = wb_dir / f"coco_wholebody_{split}_v1.0.json"
    if ann_file.exists():
        return ann_file
    wb_dir.mkdir(parents=True, exist_ok=True)
    url_map = urls or WHOLEBODY_URLS
    _download(url_map[split], ann_file)
    return ann_file


# ─────────────────────────────────────────────────────────────────────────────
# Annotation loading & merging
# ─────────────────────────────────────────────────────────────────────────────

def _load_json(path: Path) -> dict[str, Any]:
    print(f"  Loading {path.name} …")
    with open(path) as f:
        return json.load(f)


def _remove_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


def _polygon_area(xs: list[float], ys: list[float]) -> float:
    """Shoelace formula."""
    n = len(xs)
    area = 0.0
    j = n - 1
    for i in range(n):
        area += (xs[j] + xs[i]) * (ys[j] - ys[i])
        j = i
    return abs(area) / 2.0


def _segmentation_to_polygon(seg: Any, img_w: int, img_h: int) -> list[float] | None:
    """Convert a COCO segmentation (polygon list or RLE) to a flat normalised polygon."""
    if isinstance(seg, dict):  # RLE
        rle = coco_mask.frPyObjects(seg, img_h, img_w)
        binary = coco_mask.decode(rle)
        contours = _mask_to_polygon(binary)
        if not contours:
            return None
        flat = contours
    else:
        if not seg:
            return None
        # Pick the largest polygon part
        best: list[float] = []
        best_area = -1.0
        for part in seg:
            xs = part[0::2]
            ys = part[1::2]
            area = _polygon_area(xs, ys)
            if area > best_area:
                best_area = area
                best = part
        flat = best

    if len(flat) < 6:
        return None

    # Normalise
    normed: list[float] = []
    for i in range(0, len(flat), 2):
        normed.append(min(max(flat[i] / img_w, 0.0), 1.0))
        normed.append(min(max(flat[i + 1] / img_h, 0.0), 1.0))
    return normed


def _mask_to_polygon(binary: np.ndarray) -> list[float]:
    """Convert a binary mask to a flat polygon (largest contour)."""
    import cv2

    contours, _ = cv2.findContours(
        binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    return largest.reshape(-1).tolist()


def _hand_keypoints_to_polygon(
    hand_kps: list[float],
    img_w: int,
    img_h: int,
    visibility_threshold: float = 0.5,
) -> list[float] | None:
    """
    Build a normalised polygon from 21 WholeBody hand keypoints by computing
    the convex hull of all visible keypoints.  Returns None when fewer than 3
    visible keypoints are available.
    """
    import cv2

    pts = []
    for i in range(21):
        x = hand_kps[i * 3]
        y = hand_kps[i * 3 + 1]
        v = hand_kps[i * 3 + 2]
        if v >= visibility_threshold and x > 0 and y > 0:
            pts.append([int(x), int(y)])

    if len(pts) < 3:
        return None

    pts_arr = np.array(pts, dtype=np.int32)
    hull = cv2.convexHull(pts_arr)
    flat = hull.reshape(-1).tolist()

    normed: list[float] = []
    for i in range(0, len(flat), 2):
        normed.append(min(max(flat[i] / img_w, 0.0), 1.0))
        normed.append(min(max(flat[i + 1] / img_h, 0.0), 1.0))
    return normed


# ─────────────────────────────────────────────────────────────────────────────
# Gesture heuristic (COCO-WholeBody hand keypoints)
# ─────────────────────────────────────────────────────────────────────────────

# WholeBody hand keypoint indices (0-based, 21 keypoints per hand):
# 0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=pinky
# Finger tip indices: thumb=4, index=8, middle=12, ring=16, pinky=20
# Finger PIP (proximal interphalangeal) indices: thumb=3, index=7, middle=11, ring=15, pinky=19
_FINGER_TIP_IDX = [4, 8, 12, 16, 20]
_FINGER_PIP_IDX = [3, 7, 11, 15, 19]

# COCO body keypoint indices (17 keypoints):
# 5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow,
# 9=left_wrist, 10=right_wrist
_KP_LEFT_SHOULDER = 5
_KP_RIGHT_SHOULDER = 6
_KP_LEFT_WRIST = 9
_KP_RIGHT_WRIST = 10


def _is_open_raised_hand(
    body_kps: list[float],
    hand_kps: list[float],
    side: str,
    img_h: int,
    raise_thr: float,
    ext_thr: float,
    min_ext: int,
) -> bool:
    """
    Return True when a hand is raised AND open.

    Parameters
    ----------
    body_kps  : flat list [x,y,v, x,y,v, …] – 17 body keypoints
    hand_kps  : flat list [x,y,v, x,y,v, …] – 21 hand keypoints
    side      : "left" or "right"
    img_h     : image height in pixels
    raise_thr : wrist must be above shoulder by at least this fraction of img_h
    ext_thr   : fingertip must be above PIP by at least this fraction of img_h
    min_ext   : minimum number of extended fingers
    """
    shoulder_idx = _KP_LEFT_SHOULDER if side == "left" else _KP_RIGHT_SHOULDER
    wrist_idx = _KP_LEFT_WRIST if side == "left" else _KP_RIGHT_WRIST

    def _bkp(idx: int) -> tuple[float, float, float]:
        return body_kps[idx * 3], body_kps[idx * 3 + 1], body_kps[idx * 3 + 2]

    def _hkp(idx: int) -> tuple[float, float, float]:
        return hand_kps[idx * 3], hand_kps[idx * 3 + 1], hand_kps[idx * 3 + 2]

    sx, sy, sv = _bkp(shoulder_idx)
    wx, wy, wv = _bkp(wrist_idx)

    if sv < 0.5 or wv < 0.5:
        return False  # insufficient visibility

    # Raised: wrist y < shoulder y (image y grows downward)
    if not (sy - wy) > raise_thr * img_h:
        return False

    # Open hand: count extended fingers
    extended = 0
    for tip_i, pip_i in zip(_FINGER_TIP_IDX, _FINGER_PIP_IDX):
        tx, ty, tv = _hkp(tip_i)
        px, py, pv = _hkp(pip_i)
        if tv < 0.5 or pv < 0.5:
            continue
        if (py - ty) > ext_thr * img_h:
            extended += 1

    return extended >= min_ext


# ─────────────────────────────────────────────────────────────────────────────
# Per-split conversion
# ─────────────────────────────────────────────────────────────────────────────

def _convert_split(
    split: str,
    coco_ann_path: Path,
    wb_ann_path: Path | None,
    src_img_dir: Path,
    out_dir: Path,
    foreground_ids: set[int],
    raise_thr: float,
    ext_thr: float,
    min_ext: int,
    annotation_source: str,
) -> None:
    coco_ann = _load_json(coco_ann_path)
    wb_ann = _load_json(wb_ann_path) if wb_ann_path else None

    # Build look-up tables
    img_meta: dict[int, dict] = {img["id"]: img for img in coco_ann["images"]}

    # segmentation annotations keyed by image_id
    # Only populated when the annotation_source includes COCO 2017 instance data.
    seg_by_img: dict[int, list[dict]] = {}
    if annotation_source in ("coco2017", "both"):
        for ann in coco_ann["annotations"]:
            if ann.get("category_id") in foreground_ids and ann.get("segmentation"):
                seg_by_img.setdefault(ann["image_id"], []).append(ann)

    # WholeBody annotations keyed by image_id
    # Only populated when the annotation_source includes WholeBody data.
    wb_by_img: dict[int, list[dict]] = {}
    if wb_ann and annotation_source in ("wholebody", "both"):
        for ann in wb_ann["annotations"]:
            wb_by_img.setdefault(ann["image_id"], []).append(ann)

    # Ultralytics resolves label paths by replacing the "images" component in the
    # image path with "labels".  We therefore write segmentation and gesture labels
    # into separate dataset roots (seg/ and gesture/) so that each dataset YAML
    # can point to its own images/ and the matching labels/ directory.
    seg_root = out_dir / "seg"
    gest_root = out_dir / "gesture"

    out_seg_img_dir = seg_root / "images" / split
    out_seg_dir = seg_root / "labels" / split
    out_gest_img_dir = gest_root / "images" / split
    out_gest_dir = gest_root / "labels" / split

    for d in (out_seg_img_dir, out_seg_dir, out_gest_img_dir, out_gest_dir):
        d.mkdir(parents=True, exist_ok=True)

    image_ids = set(seg_by_img.keys()) | set(wb_by_img.keys())
    skipped = 0

    for img_id in tqdm(image_ids, desc=f"  {split}", unit="img"):
        meta = img_meta.get(img_id)
        if meta is None:
            skipped += 1
            continue

        img_w, img_h = meta["width"], meta["height"]
        file_name = meta["file_name"]
        src_path = src_img_dir / file_name
        if not src_path.exists():
            skipped += 1
            continue

        stem = Path(file_name).stem
        img_basename = Path(file_name).name

        # Copy image into both task-specific image directories
        for img_dir in (out_seg_img_dir, out_gest_img_dir):
            dst = img_dir / img_basename
            if not dst.exists():
                shutil.copy2(src_path, dst)

        # ── Segmentation labels ───────────────────────────────────────────
        seg_lines: list[str] = []
        for ann in seg_by_img.get(img_id, []):
            poly = _segmentation_to_polygon(ann["segmentation"], img_w, img_h)
            if poly is None:
                continue
            coords = " ".join(f"{v:.6f}" for v in poly)
            seg_lines.append(f"0 {coords}")

        seg_label_path = out_seg_dir / f"{stem}.txt"
        if seg_lines:
            seg_label_path.write_text("\n".join(seg_lines))
        else:
            _remove_if_exists(seg_label_path)

        # ── Gesture labels ────────────────────────────────────────────────
        gest_lines: list[str] = []
        for ann in wb_by_img.get(img_id, []):
            body_kps = ann.get("keypoints", [])  # 51 values (17 * 3)
            left_hand = ann.get("lefthand_kpts", [])   # 63 values (21 * 3)
            right_hand = ann.get("righthand_kpts", [])

            if len(body_kps) != 51:
                continue

            for side, hand_kps in (("left", left_hand), ("right", right_hand)):
                if len(hand_kps) != 63:
                    continue
                is_open = _is_open_raised_hand(
                    body_kps, hand_kps, side, img_h, raise_thr, ext_thr, min_ext
                )
                gesture_cls = 1 if is_open else 0

                # Bounding box from hand keypoints
                xs = hand_kps[0::3]
                ys = hand_kps[1::3]
                vs = hand_kps[2::3]
                valid_xs = [x for x, v in zip(xs, vs) if v > 0.5]
                valid_ys = [y for y, v in zip(ys, vs) if v > 0.5]
                if not valid_xs:
                    continue

                x_min, x_max = min(valid_xs), max(valid_xs)
                y_min, y_max = min(valid_ys), max(valid_ys)
                cx = ((x_min + x_max) / 2.0) / img_w
                cy = ((y_min + y_max) / 2.0) / img_h
                bw = (x_max - x_min) / img_w
                bh = (y_max - y_min) / img_h

                # Normalised hand keypoints
                kp_parts: list[str] = []
                for i in range(21):
                    kx = hand_kps[i * 3] / img_w
                    ky = hand_kps[i * 3 + 1] / img_h
                    kv = int(hand_kps[i * 3 + 2])
                    kp_parts.append(f"{kx:.6f} {ky:.6f} {kv}")

                kp_str = " ".join(kp_parts)
                gest_lines.append(
                    f"{gesture_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kp_str}"
                )

        gest_label_path = out_gest_dir / f"{stem}.txt"
        if gest_lines:
            gest_label_path.write_text("\n".join(gest_lines))
        else:
            _remove_if_exists(gest_label_path)

    if skipped:
        print(f"  Warning: {skipped} images were skipped (missing file / metadata)")


# ─────────────────────────────────────────────────────────────────────────────
# Combined single-model per-split conversion
# ─────────────────────────────────────────────────────────────────────────────

# Class IDs used in the combined dataset
_CLS_FOREGROUND = 0  # person / tie / cup → background removal mask
_CLS_OPEN_HAND = 1   # raised open hand   → photo trigger
_CLS_HAND = 2        # any other hand      → no trigger


def _convert_split_combined(
    split: str,
    coco_ann_path: Path,
    wb_ann_path: Path | None,
    src_img_dir: Path,
    out_dir: Path,
    foreground_ids: set[int],
    raise_thr: float,
    ext_thr: float,
    min_ext: int,
) -> None:
    """
    Write a single combined YOLO-segmentation label file per image that
    encodes ALL three classes:

    Class 0 (foreground) – polygon mask from COCO instance segmentation
                           for person / tie / cup instances.
    Class 1 (open_hand)  – convex-hull polygon of raised-open-hand keypoints
                           from COCO-WholeBody.
    Class 2 (hand)       – convex-hull polygon of any other visible hand
                           from COCO-WholeBody.

    Images are copied once into <out_dir>/combined/images/<split>/.
    Labels are written to <out_dir>/combined/labels/<split>/.
    """
    coco_ann = _load_json(coco_ann_path)
    wb_ann = _load_json(wb_ann_path) if wb_ann_path else None

    img_meta: dict[int, dict] = {img["id"]: img for img in coco_ann["images"]}

    seg_by_img: dict[int, list[dict]] = {}
    for ann in coco_ann["annotations"]:
        if ann.get("category_id") in foreground_ids and ann.get("segmentation"):
            seg_by_img.setdefault(ann["image_id"], []).append(ann)

    wb_by_img: dict[int, list[dict]] = {}
    if wb_ann:
        for ann in wb_ann["annotations"]:
            wb_by_img.setdefault(ann["image_id"], []).append(ann)

    combined_root = out_dir / "combined"
    out_img_dir = combined_root / "images" / split
    out_lbl_dir = combined_root / "labels" / split
    for d in (out_img_dir, out_lbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    image_ids = set(seg_by_img.keys()) | set(wb_by_img.keys())
    skipped = 0

    for img_id in tqdm(image_ids, desc=f"  {split} (combined)", unit="img"):
        meta = img_meta.get(img_id)
        if meta is None:
            skipped += 1
            continue

        img_w, img_h = meta["width"], meta["height"]
        file_name = meta["file_name"]
        src_path = src_img_dir / file_name
        if not src_path.exists():
            skipped += 1
            continue

        stem = Path(file_name).stem
        dst_img = out_img_dir / Path(file_name).name
        if not dst_img.exists():
            shutil.copy2(src_path, dst_img)

        label_lines: list[str] = []

        # ── Foreground masks (class 0) ──────────────────────────────────
        for ann in seg_by_img.get(img_id, []):
            poly = _segmentation_to_polygon(ann["segmentation"], img_w, img_h)
            if poly is None:
                continue
            coords = " ".join(f"{v:.6f}" for v in poly)
            label_lines.append(f"{_CLS_FOREGROUND} {coords}")

        # ── Hand masks (class 1 = open_hand, class 2 = hand) ───────────
        for ann in wb_by_img.get(img_id, []):
            body_kps = ann.get("keypoints", [])
            left_hand = ann.get("lefthand_kpts", [])
            right_hand = ann.get("righthand_kpts", [])

            if len(body_kps) != 51:
                continue

            for side, hand_kps in (("left", left_hand), ("right", right_hand)):
                if len(hand_kps) != 63:
                    continue

                poly = _hand_keypoints_to_polygon(hand_kps, img_w, img_h)
                if poly is None:
                    continue

                is_open = _is_open_raised_hand(
                    body_kps, hand_kps, side, img_h, raise_thr, ext_thr, min_ext
                )
                cls_id = _CLS_OPEN_HAND if is_open else _CLS_HAND
                coords = " ".join(f"{v:.6f}" for v in poly)
                label_lines.append(f"{cls_id} {coords}")

        label_path = out_lbl_dir / f"{stem}.txt"
        if label_lines:
            label_path.write_text("\n".join(label_lines))
        else:
            _remove_if_exists(label_path)

    if skipped:
        print(f"  Warning: {skipped} images were skipped (missing file / metadata)")

# ─────────────────────────────────────────────────────────────────────────────

def _write_dataset_yamls(out_dir: Path) -> None:
    seg_root = (out_dir / "seg").resolve()
    gest_root = (out_dir / "gesture").resolve()
    combined_root = (out_dir / "combined").resolve()

    seg_yaml = {
        "path": str(seg_root),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["foreground"],
    }
    with open(out_dir / "dataset_seg.yaml", "w") as f:
        yaml.dump(seg_yaml, f, default_flow_style=False)

    gest_yaml = {
        "path": str(gest_root),
        "train": "images/train",
        "val": "images/val",
        "nc": 2,
        "names": ["no_gesture", "open_hand"],
        "kpt_shape": [21, 3],  # 21 hand keypoints, each with (x, y, visibility)
        "flip_idx": list(range(21)),  # hand keypoints are not symmetric
    }
    with open(out_dir / "dataset_gesture.yaml", "w") as f:
        yaml.dump(gest_yaml, f, default_flow_style=False)

    # Combined single-model dataset: 3 classes in one segmentation model.
    # Class 0 = foreground (person/tie/cup masks)
    # Class 1 = open_hand  (raised open-hand convex-hull mask → triggers photo)
    # Class 2 = hand       (any other hand → no trigger)
    combined_yaml = {
        "path": str(combined_root),
        "train": "images/train",
        "val": "images/val",
        "nc": 3,
        "names": ["foreground", "open_hand", "hand"],
    }
    with open(out_dir / "dataset_combined.yaml", "w") as f:
        yaml.dump(combined_yaml, f, default_flow_style=False)

    print(f"\nDataset YAMLs written to {out_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare COCO 2017 + WholeBody dataset for YOLO training"
    )
    p.add_argument("--config", default="configs/training_config.yaml",
                   help="Path to training_config.yaml")
    p.add_argument("--coco-dir", help="Override coco_dir from config")
    p.add_argument("--wholebody-dir", help="Override coco_wholebody_dir from config")
    p.add_argument("--data-dir", help="Override data_dir from config")
    p.add_argument("--annotation-source", choices=["coco2017", "wholebody", "both"],
                   help="Override annotation_source from config")
    p.add_argument("--skip-download", action="store_true",
                   help="Assume images are already present; skip download step")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    coco_dir = Path(args.coco_dir or cfg["coco_dir"])
    wb_dir = Path(args.wholebody_dir or cfg["coco_wholebody_dir"])
    out_dir = Path(args.data_dir or cfg["data_dir"])
    annotation_source = args.annotation_source or cfg.get("annotation_source", "both")
    foreground_ids = set(cfg.get("foreground_coco_ids", list(DEFAULT_FOREGROUND_IDS)))
    wholebody_urls = {
        "train": cfg.get("wholebody_train_url", WHOLEBODY_URLS["train"]),
        "val": cfg.get("wholebody_val_url", WHOLEBODY_URLS["val"]),
    }
    raise_thr = float(cfg.get("raise_threshold", 0.05))
    ext_thr = float(cfg.get("extension_threshold", 0.02))
    min_ext = int(cfg.get("min_extended_fingers", 4))

    for split in ("train", "val"):
        print(f"\n{'─'*60}")
        print(f"Processing split: {split}")
        print(f"{'─'*60}")

        # ── Images ────────────────────────────────────────────────────────
        if not args.skip_download:
            src_img_dir = _ensure_coco_images(coco_dir, split)
        else:
            src_img_dir = coco_dir / f"{split}2017"

        # ── COCO 2017 annotations ─────────────────────────────────────────
        if annotation_source in ("coco2017", "both"):
            if not args.skip_download:
                coco_ann_path = _ensure_coco_annotations(coco_dir, split)
            else:
                coco_ann_path = coco_dir / "annotations" / f"instances_{split}2017.json"
        else:
            # Use WholeBody file which also has COCO-compatible instance annotations
            coco_ann_path = wb_dir / f"coco_wholebody_{split}_v1.0.json"
            if not args.skip_download:
                _ensure_wholebody_annotations(wb_dir, split, urls=wholebody_urls)

        if not coco_ann_path.exists():
            print(
                f"  ERROR: annotation file not found at '{coco_ann_path}'. "
                "Either download it first or provide the correct --coco-dir/--wholebody-dir.",
                file=sys.stderr,
            )
            raise SystemExit(1)

        # ── WholeBody annotations ─────────────────────────────────────────
        if annotation_source in ("wholebody", "both"):
            if not args.skip_download:
                wb_ann_path = _ensure_wholebody_annotations(wb_dir, split, urls=wholebody_urls)
            else:
                wb_ann_path = wb_dir / f"coco_wholebody_{split}_v1.0.json"
            if not wb_ann_path.exists():
                print(f"  Warning: WholeBody annotations not found at {wb_ann_path}")
                wb_ann_path = None
        else:
            wb_ann_path = None

        _convert_split(
            split=split,
            coco_ann_path=coco_ann_path,
            wb_ann_path=wb_ann_path,
            src_img_dir=src_img_dir,
            out_dir=out_dir,
            foreground_ids=foreground_ids,
            raise_thr=raise_thr,
            ext_thr=ext_thr,
            min_ext=min_ext,
            annotation_source=annotation_source,
        )

        # Also build the combined single-model dataset
        _convert_split_combined(
            split=split,
            coco_ann_path=coco_ann_path,
            wb_ann_path=wb_ann_path,
            src_img_dir=src_img_dir,
            out_dir=out_dir,
            foreground_ids=foreground_ids,
            raise_thr=raise_thr,
            ext_thr=ext_thr,
            min_ext=min_ext,
        )

    _write_dataset_yamls(out_dir)
    print("\nDataset preparation complete.")


if __name__ == "__main__":
    main()
