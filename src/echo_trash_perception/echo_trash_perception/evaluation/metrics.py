"""Instance segmentation evaluation metrics (class-wise, viewpoint, clutter tier)."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from echo_trash_perception.dataset.schema import CLASS_NAMES


def compute_mask_iou_matrix(gt_masks: np.ndarray, pred_masks: np.ndarray) -> np.ndarray:
    """Compute (N_gt, N_pred) pairwise mask IoU matrix."""
    n_gt = len(gt_masks)
    n_pr = len(pred_masks)
    if n_gt == 0 or n_pr == 0:
        return np.zeros((n_gt, n_pr), dtype=np.float32)
    gt_flat = gt_masks.reshape(n_gt, -1).astype(np.bool_)
    pr_flat = pred_masks.reshape(n_pr, -1).astype(np.bool_)
    out = np.zeros((n_gt, n_pr), dtype=np.float32)
    for i in range(n_gt):
        inter = np.logical_and(gt_flat[i : i + 1], pr_flat).sum(axis=1)
        union = np.logical_or(gt_flat[i : i + 1], pr_flat).sum(axis=1)
        out[i] = inter / np.maximum(union, 1)
    return out


def evaluate_records(
    records: Sequence[Dict],
    thresholds: Dict[str, float],
    iou_thr: float = 0.50,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Dict[str, float]]:
    """Compute per-class Precision, Recall, F1, Mean Mask IoU, TP/FP/FN."""
    stats = {
        cname: {"tp": 0, "fp": 0, "fn": 0, "ious": []}
        for cname in class_names
    }

    for rec in records:
        gt_cls: List[int] = rec["gt_cls"]
        pr_cls: List[int] = rec["pred_cls"]
        pr_conf: List[float] = rec["pred_conf"]
        iou_mat = np.asarray(rec["iou_matrix"], dtype=np.float32)

        for cid, cname in enumerate(class_names):
            thr = float(thresholds.get(cname, 0.25))
            gt_idxs = [i for i, c in enumerate(gt_cls) if c == cid]
            pr_idxs = [i for i, (c, sc) in enumerate(zip(pr_cls, pr_conf)) if c == cid and sc >= thr]
            # Sort predictions by descending confidence (greedy 1-to-1 matching)
            pr_idxs.sort(key=lambda i: pr_conf[i], reverse=True)

            matched_gt = set()
            for pi in pr_idxs:
                best_gi = -1
                best_iou = 0.0
                for gi in gt_idxs:
                    if gi in matched_gt:
                        continue
                    v = float(iou_mat[gi, pi]) if iou_mat.size > 0 else 0.0
                    if v > best_iou:
                        best_iou = v
                        best_gi = gi
                if best_gi >= 0 and best_iou >= iou_thr:
                    matched_gt.add(best_gi)
                    stats[cname]["tp"] += 1
                    stats[cname]["ious"].append(best_iou)
                else:
                    stats[cname]["fp"] += 1
            stats[cname]["fn"] += len(gt_idxs) - len(matched_gt)

    out: Dict[str, Dict[str, float]] = {}
    for cname in class_names:
        tp = stats[cname]["tp"]
        fp = stats[cname]["fp"]
        fn = stats[cname]["fn"]
        prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        mean_iou = float(np.mean(stats[cname]["ious"])) if stats[cname]["ious"] else 0.0
        out[cname] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "mean_iou": round(mean_iou, 4),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }
    return out


def tune_thresholds(
    val_records: Sequence[Dict],
    iou_thr: float = 0.50,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Grid-search per-class confidence threshold maximizing F1 on validation set."""
    grid = [round(0.10 + 0.05 * i, 2) for i in range(16)]  # 0.10 .. 0.85
    best_thrs: Dict[str, float] = {}
    for cname in class_names:
        best_t = 0.25
        best_f1 = -1.0
        for t in grid:
            m = evaluate_records(val_records, {cname: t}, iou_thr=iou_thr, class_names=[cname])[cname]
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_t = t
        best_thrs[cname] = best_t
    val_metrics = evaluate_records(val_records, best_thrs, iou_thr=iou_thr, class_names=class_names)
    return best_thrs, val_metrics


def slice_metrics(
    records: Sequence[Dict],
    thresholds: Dict[str, float],
    iou_thr: float = 0.50,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Slice trash_bag metrics by viewpoint, clutter tier, and bag pose."""
    def _group(field: str) -> Dict[str, Dict[str, float]]:
        vals = sorted({str(r.get(field, "unknown")) for r in records})
        res: Dict[str, Dict[str, float]] = {}
        for v in vals:
            sub = [r for r in records if str(r.get(field, "unknown")) == v]
            if not sub:
                continue
            m = evaluate_records(sub, thresholds, iou_thr=iou_thr, class_names=["trash_bag"])["trash_bag"]
            m["n_images"] = len(sub)
            res[v] = m
        return res

    return {
        "by_view": _group("view_type"),
        "by_tier": _group("clutter_tier"),
        "by_pose": _group("bag_pose"),
    }
