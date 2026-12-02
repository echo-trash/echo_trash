#!/usr/bin/env python3
"""Evaluate a single segmentation model (YOLO or RF-DETR) on a unified dataset."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from echo_trash_perception.dataset.format_converter import load_truth_npz
from echo_trash_perception.dataset.schema import CLASS_NAMES, CLASS_TO_YOLO_ID
from echo_trash_perception.evaluation.metrics import (
    compute_mask_iou_matrix,
    evaluate_records,
    slice_metrics,
    tune_thresholds,
)
from echo_trash_perception.perceptors.factory import create_perceptor


def _render_overlay(rgb_u8: np.ndarray, dets, threshold: float, title: str) -> np.ndarray:
    palette = {
        "trash_bag": (40, 210, 40),
        "parcel_box": (30, 160, 255),
        "fire_extinguisher": (40, 40, 240),
        "bicycle": (240, 160, 30),
    }
    short = {
        "trash_bag": "bag",
        "parcel_box": "box",
        "fire_extinguisher": "ext",
        "bicycle": "bike",
    }
    vis = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    h, w = vis.shape[:2]
    for d in dets:
        if d.conf < threshold:
            continue
        col = palette.get(d.class_name, (200, 200, 80))
        if d.mask.shape == (h, w):
            vis[d.mask] = (vis[d.mask] * 0.52 + np.array(col, dtype=np.float32) * 0.48).astype(np.uint8)
        x1, y1, x2, y2 = d.bbox_xyxy
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 3)
        lbl = f"{short.get(d.class_name, d.class_name)} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        ty = max(th + 8, y1 - 4)
        tx = min(max(2, x1), max(2, w - tw - 8))
        cv2.rectangle(vis, (tx - 2, ty - th - 6), (tx + tw + 4, ty + 4), col, -1)
        cv2.putText(vis, lbl, (tx + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def run_evaluation(
    model_name: str,
    weights: Path,
    dataset_dir: Path,
    out_json: Path,
    dataset_version: str = "v1",
    rfdetr_variant: Optional[str] = None,
    save_vis_dir: Optional[Path] = None,
    device: str = "cuda",
) -> Dict:
    """Tune thresholds on valid split and evaluate on test split with timing/VRAM."""
    import torch

    perceptor = create_perceptor(
        model_path=str(weights),
        conf_threshold=0.08,   # Low floor so tune_thresholds can sweep freely
        device=device,
        rfdetr_variant=rfdetr_variant,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    perceptor.load()

    def _infer_split(split_name: str, collect_vis: bool = False):
        manifest = json.loads((dataset_dir / f"{split_name}_manifest.json").read_text(encoding="utf-8"))
        records: List[Dict] = []
        lat_ms: List[float] = []
        vis_map: Dict[str, tuple] = {}

        for idx, row in enumerate(manifest):
            img_path = dataset_dir / "images" / split_name / row["image_file"]
            truth_path = dataset_dir / "truth" / split_name / (Path(row["image_file"]).stem + ".npz")
            bgr = cv2.imread(str(img_path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gt_masks, gt_cls = load_truth_npz(truth_path)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            dets = perceptor.predict_raw(rgb)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

            pred_masks_list = []
            pred_cls: List[int] = []
            pred_conf: List[float] = []
            for d in dets:
                cname = d.class_name.lower()
                if cname not in CLASS_TO_YOLO_ID:
                    continue
                pred_masks_list.append(d.mask)
                pred_cls.append(CLASS_TO_YOLO_ID[cname])
                pred_conf.append(float(d.conf))

            h, w = rgb.shape[:2]
            pred_masks = (
                np.stack(pred_masks_list, axis=0)
                if pred_masks_list
                else np.zeros((0, h, w), dtype=bool)
            )
            iou_mat = compute_mask_iou_matrix(gt_masks, pred_masks)
            rec = dict(row)
            rec["gt_cls"] = gt_cls
            rec["pred_cls"] = pred_cls
            rec["pred_conf"] = pred_conf
            rec["iou_matrix"] = iou_mat.tolist()
            records.append(rec)

            if collect_vis and idx < 8:
                vis_map[row["sample_id"]] = (rgb, dets, row)

        return records, lat_ms, vis_map

    val_recs, _, _ = _infer_split("valid", collect_vis=False)
    thresholds, val_metrics = tune_thresholds(val_recs)

    test_recs, test_lat, vis_map = _infer_split("test", collect_vis=(save_vis_dir is not None))
    test_metrics = evaluate_records(test_recs, thresholds)
    slices = slice_metrics(test_recs, thresholds)

    # Drop first 2 warmup frames if enough samples
    lat_clean = test_lat[2:] if len(test_lat) > 4 else test_lat
    med_ms = float(np.median(lat_clean)) if lat_clean else 0.0
    p95_ms = float(np.percentile(lat_clean, 95)) if lat_clean else 0.0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        if torch.cuda.is_available()
        else 0.0
    )
    model_size_mb = float(weights.stat().st_size / (1024 * 1024)) if weights.is_file() else 0.0

    saved_overlays: Dict[str, str] = {}
    if save_vis_dir is not None:
        save_vis_dir.mkdir(parents=True, exist_ok=True)
        bag_thr = thresholds.get("trash_bag", 0.25)
        for sid, (rgb, dets, row) in vis_map.items():
            title = f"{model_name} | {row['view_type']} | {row['clutter_tier'].split('_')[0]}"
            vis = _render_overlay(rgb, dets, bag_thr, title)
            p = save_vis_dir / f"{sid}.png"
            cv2.imwrite(str(p), vis)
            saved_overlays[sid] = str(p.resolve())

    macro_f1 = float(np.mean([test_metrics[c]["f1"] for c in CLASS_NAMES]))
    payload = {
        "model_name": model_name,
        "dataset_version": dataset_version,
        "weights": str(weights.resolve()),
        "model_size_mb": round(model_size_mb, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "latency_median_ms": round(med_ms, 2),
        "latency_p95_ms": round(p95_ms, 2),
        "fps": round(1000.0 / med_ms, 1) if med_ms > 0 else 0.0,
        "thresholds": thresholds,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "macro_f1": round(macro_f1, 4),
        "slices": slices,
        "overlays": saved_overlays,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    tb = test_metrics["trash_bag"]
    print(
        f"[BENCH] {model_name:22s} | trash_bag F1={tb['f1']:.3f} (P={tb['precision']:.3f}, R={tb['recall']:.3f}, IoU={tb['mean_iou']:.3f}) "
        f"| macroF1={macro_f1:.3f} | {med_ms:.1f} ms ({payload['fps']} FPS) | {model_size_mb:.1f} MB",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate single perception model on unified test set")
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--version", type=str, default="v1")
    parser.add_argument("--rfdetr-variant", type=str, default=None)
    parser.add_argument("--vis-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_evaluation(
        model_name=args.model_name,
        weights=args.weights,
        dataset_dir=args.dataset,
        out_json=args.out_json,
        dataset_version=args.version,
        rfdetr_variant=args.rfdetr_variant,
        save_vis_dir=args.vis_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
