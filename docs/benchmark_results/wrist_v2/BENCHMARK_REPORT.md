# Echo Trash Perception Benchmark Report (wrist_v2)

- **Generated**: 2026-12-03 11:47:03
- **Models Compared**: rfdetr-seg-nano, yolo11n-seg, yolo26n-seg, yolov8n-seg

## 1. Overall Performance & Efficiency (Test Split)

| Model | `trash_bag` P | `trash_bag` R | `trash_bag` F1 | Mean IoU | 4-Class Macro F1 | Latency (med / p95 ms) | FPS | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **rfdetr-seg-nano** | 100.00% | 100.00% | **100.00%** | 0.971 | 73.71% | 21.5 / 25.0 | 46.4 | 127.2 |
| **yolo11n-seg** | 100.00% | 100.00% | **100.00%** | 0.966 | 94.52% | 14.1 / 17.8 | 71.0 | 5.8 |
| **yolo26n-seg** | 100.00% | 100.00% | **100.00%** | 0.972 | 86.58% | 14.9 / 17.6 | 67.1 | 6.3 |
| **yolov8n-seg** | 100.00% | 96.15% | **98.04%** | 0.977 | 92.70% | 13.6 / 18.3 | 73.5 | 6.7 |

## 2. Viewpoint & Pose Breakdown (`trash_bag` Mask F1)

| Model | `scan` (1st-stage) | `topdown` (2nd-stage) | `tilted` (close) | `fallen` (pose) | `tier3_empty` FP |
|---|---:|---:|---:|---:|---:|
| **rfdetr-seg-nano** | 100.00% | **100.00%** | 100.00% | 100.00% | 0 |
| **yolo11n-seg** | 100.00% | **100.00%** | 100.00% | 100.00% | 0 |
| **yolo26n-seg** | 100.00% | **100.00%** | 100.00% | 100.00% | 0 |
| **yolov8n-seg** | 100.00% | **100.00%** | 90.91% | 100.00% | 0 |

## 3. Visual Evidence

- `chart_viewpoint_f1.png` — Viewpoint F1 comparison
- `chart_tier_f1.png` — Clutter Tier F1 comparison
- `chart_speed_accuracy.png` — Speed vs Accuracy Pareto
- `grid_model_comparison.png` — Side-by-side predictions on identical test frames
