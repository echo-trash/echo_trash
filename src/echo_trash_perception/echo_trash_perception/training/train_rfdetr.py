#!/usr/bin/env python3
"""Train RF-DETR-Seg base model (default: RFDETRSegNano) on COCO dataset."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional


def train_rfdetr_model(
    coco_dir: Path,
    out_dir: Path,
    variant: str = "nano",
    pretrain_weights: Optional[Path] = None,
    epochs: int = 20,
    batch_size: int = 2,
    grad_accum_steps: int = 4,
    seed: int = 42,
    checkpoint_interval: int = 10,
    early_stopping: bool = True,
    lr: float = 1e-4,
) -> Path:
    """Train RF-DETR-Seg from COCO pretrained base weights."""
    from rfdetr import (
        RFDETRSegLarge,
        RFDETRSegMedium,
        RFDETRSegNano,
        RFDETRSegSmall,
    )

    cls_map = {
        "nano": RFDETRSegNano,
        "small": RFDETRSegSmall,
        "medium": RFDETRSegMedium,
        "large": RFDETRSegLarge,
    }
    v = variant.lower()
    if v not in cls_map:
        raise ValueError(f"Unsupported RF-DETR-Seg variant: {variant}")

    for split in ("train", "valid"):
        if not (coco_dir / split / "_annotations.coco.json").is_file():
            raise FileNotFoundError(f"Missing COCO annotations: {coco_dir / split / '_annotations.coco.json'}")

    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs = {"gradient_checkpointing": True}
    if pretrain_weights is not None:
        kwargs["pretrain_weights"] = str(pretrain_weights.resolve())

    t0 = time.perf_counter()
    model = cls_map[v](**kwargs)
    model.train(
        dataset_dir=str(coco_dir.resolve()),
        output_dir=str(out_dir.resolve()),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        checkpoint_interval=checkpoint_interval,
        num_workers=2,
        early_stopping=early_stopping,
        early_stopping_patience=5,
        eval_backend="faster_coco_eval",
        tensorboard=False,
        run_test=False,
        seed=seed,
    )
    elapsed_s = time.perf_counter() - t0
    best_ckpt = out_dir / "checkpoint_best_ema.pth"
    if not best_ckpt.is_file():
        best_ckpt = out_dir / "checkpoint_best_total.pth"

    summary = {
        "variant": v,
        "coco_dir": str(coco_dir.resolve()),
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "seed": seed,
        "elapsed_s": round(elapsed_s, 1),
        "best_weights": str(best_ckpt.resolve()),
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[TRAIN-RFDETR] Done {v} in {elapsed_s:.1f}s -> {best_ckpt}", flush=True)
    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RF-DETR-Seg base model")
    parser.add_argument("--coco", type=Path, required=True, help="Path to dataset/coco directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--variant", type=str, default="nano", choices=["nano", "small", "medium", "large"])
    parser.add_argument("--pretrain", type=Path, default=None, help="Optional local pretrained .pt/.pth")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-interval", type=int, default=10, help="Save periodic checkpoint every N epochs")
    parser.add_argument("--no-early-stopping", action="store_true", help="Disable early stopping to run all epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate (default 1e-4)")
    args = parser.parse_args()

    train_rfdetr_model(
        coco_dir=args.coco,
        out_dir=args.out,
        variant=args.variant,
        pretrain_weights=args.pretrain,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        seed=args.seed,
        checkpoint_interval=args.checkpoint_interval,
        early_stopping=not args.no_early_stopping,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
