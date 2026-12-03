#!/usr/bin/env python3
"""Train Ultralytics YOLO-Seg base models (yolov8n-seg, yolo11n-seg, yolo26n-seg)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def train_yolo_model(
    data_yaml: Path,
    base_model: str,
    out_dir: Path,
    run_name: str,
    epochs: int = 40,
    imgsz: int = 640,
    batch: int = 16,
    seed: int = 42,
    device: str = "0",
    save_period: int = -1,
    optimizer: str = "auto",
    lr0: float = 0.001,
    cos_lr: bool = False,
    patience: int = 12,
) -> Path:
    """Train a single YOLO-Seg model from its COCO pretrained base checkpoint."""
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = YOLO(base_model)
    train_kwargs = dict(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        device=device,
        project=str(out_dir.resolve()),
        name=run_name,
        exist_ok=True,
        degrees=180.0,       # Top-down wrist camera rotation invariance
        fliplr=0.5,
        flipud=0.5,
        hsv_v=0.35,          # Corridor lighting robustness
        erasing=0.2,
        optimizer=optimizer,
        cos_lr=cos_lr,
        patience=patience,
        save_period=save_period,
        workers=4,
        verbose=True,
    )
    if optimizer != "auto":
        train_kwargs["lr0"] = lr0
    model.train(**train_kwargs)
    elapsed_s = time.perf_counter() - t0
    best_pt = out_dir / run_name / "weights" / "best.pt"
    summary = {
        "base_model": base_model,
        "run_name": run_name,
        "data_yaml": str(data_yaml.resolve()),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "seed": seed,
        "elapsed_s": round(elapsed_s, 1),
        "best_weights": str(best_pt.resolve()),
    }
    (out_dir / run_name / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[TRAIN-YOLO] Done {run_name} in {elapsed_s:.1f}s -> {best_pt}", flush=True)
    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8n / YOLO11n / YOLO26n seg models")
    parser.add_argument("--data", type=Path, required=True, help="Path to dataset/yolo/data.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolov8n-seg.pt", "yolo11n-seg.pt", "yolo26n-seg.pt"],
        help="Base YOLO-Seg model names",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output runs directory")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--save-period", type=int, default=-1, help="Save checkpoint every N epochs (-1=disabled)")
    parser.add_argument("--optimizer", type=str, default="auto", help="Optimizer (auto|AdamW|SGD)")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate (used when optimizer != auto)")
    parser.add_argument("--cos-lr", action="store_true", help="Enable cosine LR schedule")
    parser.add_argument("--patience", type=int, default=12, help="EarlyStopping patience (0=disable)")
    args = parser.parse_args()

    for m in args.models:
        rname = Path(m).stem
        train_yolo_model(
            data_yaml=args.data,
            base_model=m,
            out_dir=args.out,
            run_name=rname,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            device=args.device,
            save_period=args.save_period,
            optimizer=args.optimizer,
            lr0=args.lr0,
            cos_lr=args.cos_lr,
            patience=args.patience,
        )


if __name__ == "__main__":
    main()
