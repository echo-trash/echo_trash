# Echo Trash Perception Benchmark Report (v1)

- **Generated**: 2026-12-03 03:44:50
- **Models Compared**: baseline_rfdetr_L, yolov8n-seg, yolo11n-seg, yolo26n-seg, rfdetr-seg-nano

## 1. Overall Performance & Efficiency (Test Split)

| Model | `trash_bag` P | `trash_bag` R | `trash_bag` F1 | Mean IoU | 4-Class Macro F1 | Latency (med / p95 ms) | FPS | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **baseline_rfdetr_L** | 100.00% | 77.78% | **87.50%** | 0.961 | 62.26% | 23.2 / 26.8 | 43.1 | 136.0 |
| **yolov8n-seg** | 96.43% | 75.00% | **84.37%** | 0.948 | 67.09% | 9.1 / 13.1 | 109.6 | 6.7 |
| **yolo11n-seg** | 100.00% | 88.89% | **94.12%** | 0.932 | 70.15% | 10.4 / 15.1 | 96.0 | 5.8 |
| **yolo26n-seg** | 96.77% | 83.33% | **89.55%** | 0.943 | 76.61% | 10.6 / 14.7 | 94.2 | 6.3 |
| **rfdetr-seg-nano** | 94.44% | 94.44% | **94.44%** | 0.933 | 91.47% | 14.3 / 17.5 | 69.8 | 127.2 |

## 2. Viewpoint & Pose Breakdown (`trash_bag` Mask F1)

| Model | `scan` (1st-stage) | `topdown` (2nd-stage) | `tilted` (close) | `fallen` (pose) | `tier3_empty` FP |
|---|---:|---:|---:|---:|---:|
| **baseline_rfdetr_L** | 85.71% | **84.62%** | 91.67% | 92.86% | 0 |
| **yolov8n-seg** | 71.43% | **84.62%** | 91.67% | 85.71% | 0 |
| **yolo11n-seg** | 85.71% | **96.55%** | 96.00% | 92.86% | 0 |
| **yolo26n-seg** | 85.71% | **88.89%** | 92.31% | 85.71% | 0 |
| **rfdetr-seg-nano** | 85.71% | **96.77%** | 96.30% | 96.77% | 0 |

## 3. Visual Evidence

- `chart_viewpoint_f1.png` — Viewpoint F1 comparison
- `chart_tier_f1.png` — Clutter Tier F1 comparison
- `chart_speed_accuracy.png` — Speed vs Accuracy Pareto
- `grid_model_comparison.png` — Side-by-side predictions on identical test frames
