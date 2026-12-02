"""Dual-format dataset exporter: COCO (RF-DETR) + YOLO-Seg + Truth NPZ."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from .schema import CLASS_NAMES, CLASS_TO_COCO_ID, CLASS_TO_YOLO_ID, SampleMeta


def mask_to_polygons(
    mask: np.ndarray,
    min_area_px: int = 25,
    approx_eps_frac: float = 0.002,
) -> List[List[float]]:
    """Convert a (H, W) bool mask into COCO-style flat [x1, y1, ...] polygons."""
    mask_u8 = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: List[List[float]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area_px:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, approx_eps_frac * peri, True)
        pts = approx.reshape(-1, 2)
        if len(pts) < 3:
            continue
        flat = [float(v) for xy in pts for v in xy]
        if len(flat) >= 6:
            polys.append(flat)
    return polys


def save_truth_npz(
    path: Path,
    masks: Sequence[np.ndarray],
    class_ids_yolo: Sequence[int],
    height: int,
    width: int,
) -> None:
    """Save ground-truth instance masks (bit-packed) and 0-indexed class IDs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(masks) == 0:
        packed = np.zeros((0, (height * width + 7) // 8), dtype=np.uint8)
        cls_arr = np.zeros((0,), dtype=np.int32)
    else:
        flat = np.stack([(m > 0).astype(np.uint8).reshape(-1) for m in masks], axis=0)
        packed = np.packbits(flat, axis=1)
        cls_arr = np.asarray(class_ids_yolo, dtype=np.int32)
    np.savez_compressed(
        str(path),
        masks=packed,
        classes=cls_arr,
        height=np.int32(height),
        width=np.int32(width),
    )


def load_truth_npz(path: Path) -> Tuple[np.ndarray, List[int]]:
    """Load bit-packed GT masks -> ((N, H, W) bool, list of 0-indexed class IDs)."""
    with np.load(str(path)) as d:
        h = int(d["height"])
        w = int(d["width"])
        cls_list = d["classes"].astype(int).tolist()
        if len(cls_list) == 0:
            return np.zeros((0, h, w), dtype=bool), []
        unpacked = np.unpackbits(d["masks"], axis=1)[:, : h * w]
        masks = unpacked.reshape(-1, h, w).astype(bool)
        return masks, cls_list


def export_dual_dataset(
    out_root: Path,
    splits: Dict[str, List[SampleMeta]],
    raw_images: Dict[str, np.ndarray],
    raw_instances: Dict[str, List[Tuple[str, np.ndarray]]],
    min_area_px: int = 25,
) -> Dict[str, int]:
    """Export one collected dataset simultaneously into COCO, YOLO-Seg, and Truth NPZ.

    Args:
        out_root: Target dataset directory (e.g., datasets/wrist_v1).
        splits: {"train": [...], "valid": [...], "test": [...]}.
        raw_images: sample_id -> (H, W, 3) RGB uint8.
        raw_instances: sample_id -> list of (class_name, (H, W) bool mask).
    """
    out_root = Path(out_root)
    coco_root = out_root / "coco"
    yolo_root = out_root / "yolo"
    truth_root = out_root / "truth"
    images_root = out_root / "images"

    categories = [
        {"id": CLASS_TO_COCO_ID[name], "name": name, "supercategory": "object"}
        for name in CLASS_NAMES
    ]

    counts = {"images": 0, "annotations": 0}
    manifest_all: List[Dict] = []

    for split_name, metas in splits.items():
        coco_split_dir = coco_root / split_name
        yolo_img_dir = yolo_root / "images" / split_name
        yolo_lbl_dir = yolo_root / "labels" / split_name
        truth_split_dir = truth_root / split_name
        img_split_dir = images_root / split_name
        for d in (coco_split_dir, yolo_img_dir, yolo_lbl_dir, truth_split_dir, img_split_dir):
            d.mkdir(parents=True, exist_ok=True)

        coco_images: List[Dict] = []
        coco_annotations: List[Dict] = []
        ann_id = 1
        split_manifest: List[Dict] = []

        for img_idx, meta in enumerate(metas, start=1):
            rgb = raw_images[meta.sample_id]
            h, w = rgb.shape[:2]
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            fname = meta.image_file

            # Write image to canonical images/, coco/<split>/, yolo/images/<split>/
            cv2.imwrite(str(img_split_dir / fname), bgr)
            cv2.imwrite(str(coco_split_dir / fname), bgr)
            cv2.imwrite(str(yolo_img_dir / fname), bgr)

            coco_images.append({
                "id": img_idx,
                "file_name": fname,
                "width": w,
                "height": h,
            })

            yolo_lines: List[str] = []
            gt_masks: List[np.ndarray] = []
            gt_cls_yolo: List[int] = []

            for cname, mask in raw_instances.get(meta.sample_id, []):
                if cname not in CLASS_TO_YOLO_ID:
                    continue
                mask_bool = (mask > 0)
                area = int(mask_bool.sum())
                if area < min_area_px:
                    continue
                polys = mask_to_polygons(mask_bool, min_area_px=min_area_px)
                if not polys:
                    continue

                ys, xs = np.where(mask_bool)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                bbox = [float(x1), float(y1), float(x2 - x1 + 1), float(y2 - y1 + 1)]

                coco_annotations.append({
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": CLASS_TO_COCO_ID[cname],
                    "segmentation": polys,
                    "area": float(area),
                    "bbox": bbox,
                    "iscrowd": 0,
                })
                ann_id += 1
                counts["annotations"] += 1

                # YOLO-Seg uses largest polygon contour (normalized [0, 1])
                yolo_cid = CLASS_TO_YOLO_ID[cname]
                main_poly = max(polys, key=len)
                norm_coords: List[str] = []
                for k in range(0, len(main_poly), 2):
                    nx = min(1.0, max(0.0, main_poly[k] / float(w)))
                    ny = min(1.0, max(0.0, main_poly[k + 1] / float(h)))
                    norm_coords.append(f"{nx:.6f}")
                    norm_coords.append(f"{ny:.6f}")
                yolo_lines.append(f"{yolo_cid} " + " ".join(norm_coords))

                gt_masks.append(mask_bool)
                gt_cls_yolo.append(yolo_cid)

            stem = Path(fname).stem
            (yolo_lbl_dir / f"{stem}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
            save_truth_npz(truth_split_dir / f"{stem}.npz", gt_masks, gt_cls_yolo, h, w)

            meta_dict = meta.to_dict()
            meta_dict["split"] = split_name
            split_manifest.append(meta_dict)
            manifest_all.append(meta_dict)
            counts["images"] += 1

        coco_json = {
            "images": coco_images,
            "annotations": coco_annotations,
            "categories": categories,
        }
        (coco_split_dir / "_annotations.coco.json").write_text(
            json.dumps(coco_json, indent=2), encoding="utf-8"
        )
        (out_root / f"{split_name}_manifest.json").write_text(
            json.dumps(split_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Write Ultralytics data.yaml
    yaml_lines = [
        f"path: {yolo_root.resolve()}",
        "train: images/train",
        "val: images/valid",
        "test: images/test",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)]
    (yolo_root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    (out_root / "manifest_all.json").write_text(
        json.dumps(manifest_all, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return counts
