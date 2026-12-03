# Wrist v2 10-Epoch Checkpoint & OOD Visual Evaluation Report

- **실행일**: 2026-12-03
- **학습 설정 (`runs/wrist_v2_ckpt/`)**: `wrist_v2` (150 frames), `AdamW + lr0=0.001 + cos_lr + erasing=0.2`, `save_period=10`, `patience=0` (40 epochs)
- **평가 기준**:
  - **In-Distribution (ID)**: `datasets/wrist_v2` held-out test split (28 frames)
  - **Out-of-Distribution (OOD)**: `captures/e2e_frames/step_00..09_*_wrist_raw.png` (10 frames, **원거리 3.11~3.83 m 복도 접근 실프레임**, `conf_threshold = 0.45`)
    - *(주의: 본 OOD 10장은 학습 거리 `0.35~1.70 m`를 크게 벗어난 **원거리 소형 객체(3.1~3.8 m) 일반화** 검증용입니다. 현관문 앞 근접(`0.5~1.5 m`) + 신규 흰 벽/노란 점선 배경 OOD는 최신 `changro_map.usd` 반영 후 추가 캡처·평가 예정)*

---

## 1. 원 데이터 및 시각화 산출물 (직접 확인용)

- **원본 OOD 입력 이미지 (10장)**: [`raw/`](raw/)
- **프레임별 전체 원시 추론 결과 JSON (bbox, conf, mask_px)**: [`ood_predictions.json`](ood_predictions.json)
- **4개 모델 최종 OOD 비교 그리드 (5개 거리 구간)**: [`grid_ood_4models_comparison.png`](grid_ood_4models_comparison.png)
- **모델별 에포크 진행 시각화 (`ep10 → ep20 → ep30 → ep40`)**:
  - YOLO11n-seg: [`grid_ood_epochs_yolo11n.png`](grid_ood_epochs_yolo11n.png)
  - YOLOv8n-seg: [`grid_ood_epochs_yolov8n.png`](grid_ood_epochs_yolov8n.png)
  - YOLO26n-seg: [`grid_ood_epochs_yolo26n.png`](grid_ood_epochs_yolo26n.png)

---

## 2. 정량 요약표 (ID Test 28장 + OOD 원거리 10장)

| 모델 | 체크포인트 | Test `trash_bag` F1 | Mask IoU | Test 4-Class Macro F1 | Test FP / FN | OOD(10f, 3.1~3.8m) 검출 | OOD 오탐(`other`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **YOLO11n-seg** | `epoch10` | 14.7% | 0.851 | 16.5% | 284 / 35 | 23 (중복 폭주) | `fire_extinguisher`: 5 |
| | `epoch20` | 94.5% | 0.962 | 79.4% | 20 / 2 | 5 / 10 | 없음 |
| | **`epoch30`** | **100.0%** | **0.967** | **91.8%** | 11 / 0 | 5 / 10 | 없음 |
| | `epoch40(last)` | 100.0% | 0.969 | 79.9% | 4 / 4 | 4 / 10 | 없음 |
| **YOLOv8n-seg** | `epoch10` | 4.5% | 0.795 | 3.2% | 818 / 35 | 66 (폭주) | `fire_extinguisher`: 5 |
| | `epoch20` | 96.0% | 0.962 | 78.0% | 4 / 9 | 10 / 10 | `fire_extinguisher`: 1 |
| | `epoch30` | 98.0% | 0.965 | 88.7% | 5 / 4 | 9 / 10 | `bicycle`: 10 |
| | `epoch40(last)` | 96.2% | 0.977 | 90.5% | 5 / 3 | 2 / 10 | 없음 |
| **YOLO26n-seg** | `epoch10` | 84.2% | 0.952 | 57.4% | 25 / 13 | 0 / 10 | 없음 |
| | `epoch20` | 98.1% | 0.973 | 80.2% | 15 / 2 | 3 / 10 | 없음 |
| | `epoch30` | 100.0% | 0.975 | 80.8% | 3 / 6 | 9 / 10 | 없음 |
| | **`epoch40(last)`** | **100.0%** | **0.978** | **91.6%** | **1 / 4** | **9 / 10** | **없음 (0)** |
| **RF-DETR-Nano** | `best_ema` | 98.1% | 0.972 | 76.9% | 18 / 2 | **10 / 10** | **없음 (0)** |
| | **`last_ema(40ep)`** | **100.0%** | **0.970** | **82.0%** | 15 / 0 | **10 / 10** | **없음 (0)** |

---

## 3. 시각화 확인 결과 (육안 검증)

1. **`grid_ood_4models_comparison.png` 확인**:
   - `3.80 m` / `3.81 m` 극원거리 소형 봉투(약 20×30 px)에서 **YOLO11n(ep30)**과 **YOLOv8n(ep40)**은 미탐이지만, **YOLO26n(ep40)**(`0.58~0.77`)과 **RF-DETR-Nano(ep40)**(`0.76~0.83`)는 정확한 마스크로 검출.
   - `3.11 m` 프레임(봉투 표면 녹색 텍스처 아티팩트 포함)에서는 YOLO 3종 모두 미탐, **RF-DETR-Nano**만 `0.81`로 안정 검출.
2. **에포크별 과적합 확인 (`grid_ood_epochs_*.png`)**:
   - **YOLOv8n**: `ep20`까지 잘 잡다가 `ep30`에서 배경을 `bicycle`로 오탐 10건, `ep40`에서 OOD 재현율이 `2/10`로 급감.
   - **YOLO11n**: `ep30` 정점 후 `ep40`에서 Test Macro F1이 `-11.9%p` 하락.
   - **YOLO26n / RF-DETR-Nano**: `ep40`까지 OOD 성능 저하 없이 일관 상승.
