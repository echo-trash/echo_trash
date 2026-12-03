# Changro Map Live Scenario OOD Visual Evaluation Report (Method B)

- **실행일**: 2026-12-03
- **환경**: 최신 `assets/scenes/changro_map/changro_map.usd` (흰 벽 0.82 + 아파트 천장/다운라이트 + 안전 노란색 점선 구역) + `mobile_manipulator_m0609c.usd` (정면 홈 자세 + `tn__104110_` 정렬)
- **캡처 방식 (Method B)**: `setup_scene.py` + `nav_spawn_bag.py` 실씬에서 Arm AMR을 Door 1 / Door 2 / Door 3의 실제 `prestop (1.05 m)` 및 `approach (0.765 m)` 위치·스캔 자세로 배치해 손목 D455 원본 RGB 6장 캡처 (`conf_threshold = 0.45`)

---

## 1. 원 데이터 및 시각화 산출물

- **4개 모델 전체 비교 그리드 (6장 × 5열: RAW | v2_yolo11n | v2_yolov8n | v2_yolo26n | v2_rfdetr_nano)**:
  - [`grid_changro_live_4models.png`](grid_changro_live_4models.png)
- **원시 추론 결과 JSON (프레임별 bbox/conf)**: [`predictions.json`](predictions.json)
- **원본 입력 이미지 6장**: [`raw/`](raw/) (`door{1,2,3}_{prestop_1.05m,approach_0.76m}.png`)

---

## 2. 육안 검증 결과 요약

| 모델 | `trash_bag` 검출 | 실제 `fire_extinguisher` 검출 | 노란 점선 오탐 | 주요 오탐 (원인) |
| :--- | :---: | :---: | :---: | :--- |
| **`v2_yolo26n`** | **6 / 6 (0.96~0.97)** | **4 / 4 (0.91~0.97)** | **0** | `door1_approach` 1장에서 AMR 범퍼/핑거 끝을 `bicycle` 오탐 (갈색 문 오탐 **0건**) |
| **`v2_rfdetr_nano`** | **6 / 6 (0.92~0.93)** | **4 / 4 (0.97~0.98)** | **0** | 근접 `0.76m` 3장에서 하단 AMR 범퍼를 `bicycle` 오탐 (갈색 문 오탐 **0건**) |
| **`v2_yolo11n`** | **6 / 6 (0.57~0.93)** | **4 / 4 (0.82~0.94)** | **0** | 6/6 전 프레임에서 **갈색 현관문**을 `parcel_box` (`0.87~0.93`)로 오탐 |
| **`v2_yolov8n`** | **6 / 6 (0.93~0.99)** | **4 / 4 (0.86~0.96)** | **0** | 6/6 전 프레임에서 **갈색 현관문**을 `parcel_box` (`0.88~0.98`)로 오탐 |

### 핵심 결론
1. **노란 점선 구역 변경 효과 입증**: 4개 모델 모두 노란 점선 마커에서 **오탐 0건**.
2. **현재 실전 통합 테스트 1순위 추천**: **`v2_yolo26n`** (갈색 문 오탐 0건, 봉투 신뢰도 `0.96~0.97` 최고, 6.3 MB 경량) 또는 **`v2_rfdetr_nano`** (갈색 문 오탐 0건, 소화기·봉투 모두 최상).
3. **v3 데이터셋 개선 포인트 명확화**: 기존 `wrist_v2`는 `corridor_env.usd`(회색/흰 문, AMR 차체 없음)에서 수집되어 갈색 현관문(`parcel_box` 오탐)과 하단 AMR 범퍼(`bicycle` 오탐)가 발생. 추후 `changro_map.usd` 배경으로 v3를 수집하면 두 오탐 모두 근본 제거 가능.
