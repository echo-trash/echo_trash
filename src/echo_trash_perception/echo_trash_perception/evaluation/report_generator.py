#!/usr/bin/env python3
"""Aggregate multi-model benchmark JSONs into presentation Markdown, CSV, and charts."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np


def _make_grouped_bar_chart(
    results: Sequence[Dict],
    slice_key: str,
    title: str,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = sorted({g for r in results for g in r.get("slices", {}).get(slice_key, {}).keys()})
    if not groups:
        return
    models = [r["model_name"] for r in results]
    x = np.arange(len(groups))
    w = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    for mi, r in enumerate(results):
        vals = [r.get("slices", {}).get(slice_key, {}).get(g, {}).get("f1", 0.0) for g in groups]
        bars = ax.bar(x + (mi - (len(models) - 1) / 2) * w, vals, width=w, label=r["model_name"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("trash_bag Mask F1")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path))
    plt.close(fig)


def _make_speed_accuracy_chart(results: Sequence[Dict], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    for r in results:
        lat = r["latency_median_ms"]
        f1 = r["test_metrics"]["trash_bag"]["f1"]
        size = max(40.0, r["model_size_mb"] * 4.0)
        ax.scatter([lat], [f1], s=size, alpha=0.8)
        ax.annotate(
            f"{r['model_name']}\n({lat:.1f}ms, F1={f1:.2f})",
            (lat, f1),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=8,
        )
    ax.set_xlabel("Inference Latency Median (ms, lower is faster)")
    ax.set_ylabel("trash_bag Mask F1 (higher is better)")
    ax.set_title("Speed vs Accuracy Trade-off (Bubble Size = Model MB)")
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path))
    plt.close(fig)


def _render_gt_tile(dataset_dir: Path, sample_id: str) -> np.ndarray:
    """Render Ground Truth masks on top of the test RGB image for left-most reference column."""
    from echo_trash_perception.dataset.format_converter import load_truth_npz
    from echo_trash_perception.dataset.schema import CLASS_NAMES

    palette = {
        "trash_bag": (40, 210, 40),
        "parcel_box": (30, 160, 255),
        "fire_extinguisher": (40, 40, 240),
        "bicycle": (240, 160, 30),
    }
    short = {"trash_bag": "bag", "parcel_box": "box", "fire_extinguisher": "ext", "bicycle": "bike"}
    img_path = dataset_dir / "images" / "test" / f"{sample_id}.png"
    truth_path = dataset_dir / "truth" / "test" / f"{sample_id}.npz"
    vis = cv2.imread(str(img_path))
    if vis is None:
        return np.zeros((420, 560, 3), dtype=np.uint8)
    h, w = vis.shape[:2]
    if truth_path.is_file():
        masks, cls_ids = load_truth_npz(truth_path)
        for m, cid in zip(masks, cls_ids):
            cname = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else f"cls_{cid}"
            col = palette.get(cname, (200, 200, 80))
            vis[m] = (vis[m] * 0.52 + np.array(col, dtype=np.float32) * 0.48).astype(np.uint8)
            ys, xs = np.where(m)
            if len(xs) > 0:
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 3)
                lbl = f"GT:{short.get(cname, cname)}"
                (tw_l, th_l), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
                ty = max(th_l + 8, y1 - 4)
                tx = min(max(2, x1), max(2, w - tw_l - 8))
                cv2.rectangle(vis, (tx - 2, ty - th_l - 6), (tx + tw_l + 4, ty + 4), col, -1)
                cv2.putText(vis, lbl, (tx + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def _make_comparison_grid(
    results: Sequence[Dict],
    out_path: Path,
    max_samples: int = 4,
    dataset_dir: Path | None = None,
) -> None:
    """Place Ground Truth (left-most) + all model overlays side-by-side at high clarity."""
    common_ids = None
    for r in results:
        ov = r.get("overlays", {})
        if not ov:
            return
        ids = set(ov.keys())
        common_ids = ids if common_ids is None else (common_ids & ids)
    if not common_ids:
        return
    chosen = sorted(common_ids)[:max_samples]
    tw, th = 520, 390
    hdr_h = 56
    pad = 8
    include_gt = dataset_dir is not None and (Path(dataset_dir) / "images" / "test").is_dir()

    # Top header banner: Ground Truth + each model
    hdr_cells = []
    if include_gt:
        gt_hdr = np.full((hdr_h, tw, 3), 38, dtype=np.uint8)
        cv2.putText(gt_hdr, "Ground Truth (GT)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (120, 255, 160), 2, cv2.LINE_AA)
        cv2.putText(gt_hdr, "Replicator Instance Masks", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (210, 210, 210), 1, cv2.LINE_AA)
        hdr_cells.append(gt_hdr)
    for r in results:
        cell = np.full((hdr_h, tw, 3), 24, dtype=np.uint8)
        tb = r["test_metrics"]["trash_bag"]
        line1 = r["model_name"]
        line2 = f"bag F1={tb['f1']:.1%} | macro={r['macro_f1']:.1%} | {r['latency_median_ms']:.1f}ms"
        cv2.putText(cell, line1, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.76, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(cell, line2, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 230, 140), 1, cv2.LINE_AA)
        hdr_cells.append(cell)
    sep_v = np.full((hdr_h, pad, 3), 255, dtype=np.uint8)
    hdr_row = hdr_cells[0]
    for c in hdr_cells[1:]:
        hdr_row = np.hstack([hdr_row, sep_v, c])

    rows_img = [hdr_row]
    sep_h = np.full((pad, hdr_row.shape[1], 3), 255, dtype=np.uint8)
    sep_img_v = np.full((th, pad, 3), 255, dtype=np.uint8)

    for sid in chosen:
        cols_img = []
        if include_gt:
            gt_img = _render_gt_tile(Path(dataset_dir), sid)
            cols_img.append(cv2.resize(gt_img, (tw, th), interpolation=cv2.INTER_AREA))
        for r in results:
            img = cv2.imread(r["overlays"][sid])
            if img is None:
                img = np.zeros((th, tw, 3), dtype=np.uint8)
            else:
                img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            cols_img.append(img)
        row_cat = cols_img[0]
        for c in cols_img[1:]:
            row_cat = np.hstack([row_cat, sep_img_v, c])
        rows_img.append(sep_h)
        rows_img.append(row_cat)

    grid = np.vstack(rows_img)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def make_learning_curves_chart(runs_dir: Path, out_path: Path, dataset_version: str = "v1") -> bool:
    """Plot unified Val Mask mAP@50 & Training Loss curves for YOLO (3x) and RF-DETR."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series_map = []
    series_loss = []

    yolo_dir = runs_dir / "yolo"
    if yolo_dir.is_dir():
        for m in ("yolov8n-seg", "yolo11n-seg", "yolo26n-seg"):
            csv_p = yolo_dir / m / "results.csv"
            if not csv_p.is_file():
                continue
            rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(csv_p.open())]
            eps = [int(r["epoch"]) for r in rows]
            maps = [float(r["metrics/mAP50(M)"]) for r in rows]
            losses = [float(r["train/seg_loss"]) + float(r["train/cls_loss"]) for r in rows]
            series_map.append((m, eps, maps))
            series_loss.append((m, eps, [v / max(losses[0], 1e-6) for v in losses]))

    detr_csv = runs_dir / "rfdetr_nano" / "metrics.csv"
    if detr_csv.is_file():
        rows = list(csv.DictReader(detr_csv.open()))
        ep_map, val_map, ep_loss, tr_loss = [], [], [], []
        for r in rows:
            ep = r.get("epoch", "")
            if not ep:
                continue
            m50 = r.get("val/ema_segm_mAP_50", "")
            if m50:
                ep_map.append(int(ep) + 1)
                val_map.append(float(m50))
            tl = r.get("train/loss", "")
            if tl:
                ep_loss.append(int(ep) + 1)
                tr_loss.append(float(tl))
        if ep_map:
            series_map.append(("rfdetr-seg-nano (EMA)", ep_map, val_map))
        if ep_loss:
            series_loss.append(("rfdetr-seg-nano", ep_loss, [v / max(tr_loss[0], 1e-6) for v in tr_loss]))

    if not series_map:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)
    for name, eps, vals in series_map:
        ax1.plot(eps, vals, marker="o", markersize=3, linewidth=2, label=f"{name} (best={max(vals):.3f})")
    ax1.set_title(f"Validation Mask mAP@50 Convergence ({dataset_version})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Val Mask mAP@50")
    ax1.set_ylim(0.0, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8, loc="lower right")

    for name, eps, vals in series_loss:
        ax2.plot(eps, vals, linewidth=2, label=name)
    ax2.set_title(f"Normalized Training Loss ({dataset_version}, ep1=1.0)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Relative Loss")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path))
    plt.close(fig)
    return True


def generate_benchmark_report(
    result_jsons: Sequence[Path],
    out_dir: Path,
    history_csv: Path,
    dataset_version: str = "v1",
    dataset_dir: Path | None = None,
    runs_dir: Path | None = None,
) -> Path:
    """Generate presentation Markdown report, charts, comparison grid, and CSV log."""
    results: List[Dict] = [json.loads(p.read_text(encoding="utf-8")) for p in result_jsons]
    out_dir.mkdir(parents=True, exist_ok=True)

    _make_grouped_bar_chart(
        results, "by_view", f"Viewpoint Breakdown — trash_bag Mask F1 ({dataset_version})",
        out_dir / "chart_viewpoint_f1.png",
    )
    _make_grouped_bar_chart(
        results, "by_tier", f"Clutter Tier Breakdown — trash_bag Mask F1 ({dataset_version})",
        out_dir / "chart_tier_f1.png",
    )
    _make_speed_accuracy_chart(results, out_dir / "chart_speed_accuracy.png")
    _make_comparison_grid(results, out_dir / "grid_model_comparison.png", dataset_dir=dataset_dir)
    if runs_dir is not None:
        make_learning_curves_chart(runs_dir, out_dir / "chart_learning_curves.png", dataset_version)

    # Append to cumulative benchmark_history.csv
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp", "dataset_version", "model_name", "trash_bag_precision",
        "trash_bag_recall", "trash_bag_f1", "trash_bag_iou", "macro_f1",
        "scan_f1", "topdown_f1", "tilted_f1", "fallen_f1", "empty_fp",
        "latency_median_ms", "fps", "model_size_mb", "peak_vram_mb",
    ]
    write_hdr = not history_csv.is_file()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with history_csv.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_hdr:
            w.writeheader()
        for r in results:
            tb = r["test_metrics"]["trash_bag"]
            sl = r.get("slices", {})
            w.writerow({
                "timestamp": ts,
                "dataset_version": dataset_version,
                "model_name": r["model_name"],
                "trash_bag_precision": tb["precision"],
                "trash_bag_recall": tb["recall"],
                "trash_bag_f1": tb["f1"],
                "trash_bag_iou": tb["mean_iou"],
                "macro_f1": r["macro_f1"],
                "scan_f1": sl.get("by_view", {}).get("scan", {}).get("f1", ""),
                "topdown_f1": sl.get("by_view", {}).get("topdown", {}).get("f1", ""),
                "tilted_f1": sl.get("by_view", {}).get("tilted", {}).get("f1", ""),
                "fallen_f1": sl.get("by_pose", {}).get("fallen", {}).get("f1", ""),
                "empty_fp": sl.get("by_tier", {}).get("tier3_empty", {}).get("fp", ""),
                "latency_median_ms": r["latency_median_ms"],
                "fps": r["fps"],
                "model_size_mb": r["model_size_mb"],
                "peak_vram_mb": r["peak_vram_mb"],
            })

    # Write Markdown report
    lines = [
        f"# Echo Trash Perception Benchmark Report ({dataset_version})",
        "",
        f"- **Generated**: {ts}",
        f"- **Models Compared**: {', '.join(r['model_name'] for r in results)}",
        "",
        "## 1. Overall Performance & Efficiency (Test Split)",
        "",
        "| Model | `trash_bag` P | `trash_bag` R | `trash_bag` F1 | Mean IoU | 4-Class Macro F1 | Latency (med / p95 ms) | FPS | Size (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        tb = r["test_metrics"]["trash_bag"]
        lines.append(
            f"| **{r['model_name']}** | {tb['precision']:.2%} | {tb['recall']:.2%} | **{tb['f1']:.2%}** | "
            f"{tb['mean_iou']:.3f} | {r['macro_f1']:.2%} | {r['latency_median_ms']:.1f} / {r['latency_p95_ms']:.1f} | "
            f"{r['fps']:.1f} | {r['model_size_mb']:.1f} |"
        )

    lines += [
        "",
        "## 2. Viewpoint & Pose Breakdown (`trash_bag` Mask F1)",
        "",
        "| Model | `scan` (1st-stage) | `topdown` (2nd-stage) | `tilted` (close) | `fallen` (pose) | `tier3_empty` FP |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        sl = r.get("slices", {})
        f_scan = sl.get("by_view", {}).get("scan", {}).get("f1", 0.0)
        f_top = sl.get("by_view", {}).get("topdown", {}).get("f1", 0.0)
        f_tilt = sl.get("by_view", {}).get("tilted", {}).get("f1", 0.0)
        f_fall = sl.get("by_pose", {}).get("fallen", {}).get("f1", 0.0)
        e_fp = sl.get("by_tier", {}).get("tier3_empty", {}).get("fp", 0)
        lines.append(
            f"| **{r['model_name']}** | {f_scan:.2%} | **{f_top:.2%}** | {f_tilt:.2%} | {f_fall:.2%} | {e_fp} |"
        )

    lines += [
        "",
        "## 3. Visual Evidence",
        "",
        "- `chart_viewpoint_f1.png` — Viewpoint F1 comparison",
        "- `chart_tier_f1.png` — Clutter Tier F1 comparison",
        "- `chart_speed_accuracy.png` — Speed vs Accuracy Pareto",
        "- `grid_model_comparison.png` — Side-by-side predictions on identical test frames",
        "",
    ]

    report_md = out_dir / "BENCHMARK_REPORT.md"
    report_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[REPORT] Saved -> {report_md}", flush=True)
    return report_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark report & charts from model JSONs")
    parser.add_argument("--jsons", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--history-csv", type=Path, required=True)
    parser.add_argument("--version", type=str, default="v1")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=None)
    args = parser.parse_args()
    generate_benchmark_report(
        args.jsons, args.out_dir, args.history_csv, args.version,
        dataset_dir=args.dataset_dir, runs_dir=args.runs_dir,
    )


if __name__ == "__main__":
    main()
