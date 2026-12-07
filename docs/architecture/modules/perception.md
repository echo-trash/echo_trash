# 인지 모듈 (`echo_trash_perception`) — 기능 아키텍처 & 의사결정 문서

> **대상 패키지**: `src/echo_trash_perception/`  
> **핵심 노드**: `echo_trash_perception_node` (단일 상주형 ROS 2 인지 서버)  
> **기본 모델**: `prod` → `v3_rfdetr_nano` (RF-DETR-Seg-Nano, FP16 64 MB, `conf >= 0.70`)

---

## 1. 모듈 역할 및 책임 경계

인지 모듈은 **손목 D455 RGB-D 카메라 영상으로부터 4개 클래스(`trash_bag`, `parcel_box`, `fire_extinguisher`, `bicycle`)를 세그멘테이션하고, `trash_bag`의 3D 월드좌표·점군 및 파지용 마스크를 제공하는 순수 인지 계층**입니다.

- **담당 범위**:
  - 모델 1회 로드 및 상주 추론 (`BaseSegPerceptor` 어댑터 기반 YOLO / RF-DETR 공용, CUDA 미지원 PC 자동 CPU 폴백)
  - `message_filters.ApproximateTimeSynchronizer` 기반 RGB(Raw/Compressed) + Depth + CameraInfo 동기화 링 버퍼 (`sync_buffer.py`)
  - `tf2_ros` 기반 카메라 광학 프레임 → `target_frame`(`map` 등) 순수 핀홀 3D 역투영
  - 표준 출력 발행: `/echo_trash/detections_3d` (`Detection3DArray`) + `/echo_trash/target_cloud` (`PointCloud2`) + `/echo_trash/yolo/image_annotated` (옵션)
- **비담당 범위 (경계 분리)**:
  - 파지 전용 편향 보정·2D PCA·IK(조작 모듈 `echo_trash_manipulation`), 로봇팔 이동, Nav2 주행, 시뮬레이터 정답(GT) 매칭

---

## 2. 입출력 인터페이스 계약

### 2.1 토픽 (Topics)
| 방향 | 토픽명 | 타입 | 용도 |
| :---: | :--- | :--- | :--- |
| **구독** | `/arm_robot/wrist_camera/rgb/image_raw` *(또는 `/compressed`)* | `sensor_msgs/Image` *(`CompressedImage`)* | 손목 D455 컬러 영상 (`use_compressed_rgb` 선택) |
| **구독** | `/arm_robot/wrist_camera/depth/image_rect_raw` | `sensor_msgs/Image` | 손목 D455 깊이 영상 (`32FC1`/`16UC1`) |
| **구독** | `/arm_robot/wrist_camera/camera_info` | `sensor_msgs/CameraInfo` | 카메라 내부 파라미터 `K(fx, fy, cx, cy)` |
| **구독** | `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | 카메라 프레임 → `target_frame` 3D 좌표 변환 |
| **발행** | `/echo_trash/detections_3d` | `vision_msgs/Detection3DArray` | 전 클래스 3D 바운딩 박스 요약 (`header.stamp` 동기) |
| **발행** | `/echo_trash/target_cloud` | `sensor_msgs/PointCloud2` | 타깃(`trash_bag`) 순수 3D 점군 (`detections_3d`와 동일 `stamp`) |
| **발행** | `/echo_trash/yolo/image_annotated` | `sensor_msgs/Image` (`bgr8`) | 4클래스 마스크·bbox·신뢰도 오버레이 (옵션, `5 Hz`) |

### 2.2 서비스 (Services)
| 서비스명 | 타입 | 설명 |
| :--- | :--- | :--- |
| `/echo_trash/perception/trigger` | `std_srvs/srv/Trigger` | **[표준]** 최신 동기 RGB-D 프레임 1회 추론 → `detections_3d` + `target_cloud` 발행 |
| `/echo_trash/perception/infer` | `common_interfaces/srv/InferPerception` | **[Legacy/Deprecated]** 기존 `isaac_sim_adapter` 하위 호환용 (`detect_3d`/`segment_frames`/`infer_image`) |

### 2.3 주요 ROS 2 파라미터
| 파라미터 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `model` | `prod` | `models/registry.yaml` 별칭 (`prod`, `v3_rfdetr_nano`, `v3_yolo26n`, `v3_yolo11n`, `v3_yolov8n`) 또는 `.pt`/`.pth` 경로 |
| `device` | `cuda` | 추론 장치 (`cuda` 지정 시 GPU 없으면 자동으로 `cpu` 폴백) |
| `target_frame` | `map` | 3D 변환 출력 기준 프레임 (`tf2_ros` 조회) |
| `sync_slop_s` | `0.05` | `ApproximateTimeSynchronizer` 허용 시각 오차 (초) |
| `use_compressed_rgb` | `false` | `true` 시 `/rgb/image_raw/compressed` 구독 |
| `conf_threshold` | `0.70` | `trash_bag` 채택 및 디버그 표시 최소 신뢰도 |
| `publish_debug_image` | `true` | rqt 디버그 오버레이 토픽 발행 여부 |
| `debug_hz` | `5.0` | 디버그 오버레이 발행 주기 |
| `save_viz_dir` | `""` | 지정 시 호출별 원본·오버레이·JSONL 증거 자동 저장 |

---

## 3. 기능 및 인터페이스 플로우차트

### 3.1 상주 인지 노드 전체 흐름
```mermaid
flowchart LR
    subgraph Sensors["손목 D455 센서 (Isaac Sim / 실기)"]
        RGB["rgb/image_raw"]
        DEP["depth/image_rect_raw"]
        INF["camera_info"]
    end

    subgraph Node["echo_trash_perception_node (GPU 모델 1회 로드)"]
        BUF["스레드 안전 최신 RGB-D 버퍼"]
        REG["models/registry.yaml\n+ BaseSegPerceptor 팩토리"]
        MODEL["상주 추론 엔진\n(RF-DETR-Nano / YOLO-Seg)"]
        M1["Mode: detect_3d\n(마스크→침식→Depth 3D→반사보정)"]
        M2["Mode: segment_frames\n(vision_pick 프레임 세그멘테이션)"]
        M3["Mode: infer_image\n(오프라인·단위테스트 직접 추론)"]
        DBG["디버그 오버레이 생성\n(5 Hz, 옵션)"]
    end

    subgraph Consumers["상위 소비 모듈"]
        ADP["isaac_sim_adapter\n(/echo_trash/detect_trash)"]
        VP["vision_pick\n(2D PCA 파지 계획)"]
        RQT["rqt_image_view\n(시연 모니터링)"]
        TEST["단독 테스트·시각화\n(test_perception_node)"]
    end

    RGB & DEP & INF --> BUF
    REG --> MODEL
    BUF --> M1 & DBG
    MODEL --> M1 & M2 & M3 & DBG

    ADP <-->|"InferPerception(detect_3d)"| M1
    VP <-->|"InferPerception(segment_frames)"| M2
    TEST <-->|"InferPerception(infer_image/detect_3d)"| M3
    DBG -->|"/echo_trash/yolo/image_annotated"| RQT
```

### 3.2 모델 백엔드 일반화 (어댑터 패턴)
```mermaid
flowchart TD
    SPEC["vision_model 파라미터\n(예: prod, v3_yolo11n, 경로)"] --> REG["models/registry.yaml 해석"]
    REG --> FAC["create_perceptor() 팩토리"]
    FAC -->|".pth / rfdetr"| RFD["RfDetrSegPerceptor\n(RF-DETR-Seg Nano/S/M/L)"]
    FAC -->|".pt / yolo"| YLO["YoloSegPerceptor\n(YOLOv8n / YOLO11n / YOLO26n)"]
    FAC -->|"신규 모델 확장"| NEW["신규 어댑터 1개 추가\n(상위 노드 수정 0줄)"]
    RFD & YLO & NEW --> BASE["BaseSegPerceptor 공통 인터페이스\npredict_raw(rgb) → List[RawDetection]"]
```

---

## 4. 설계 진화 & 의사결정 기록 (ADR)

| # | 문제 / 한계 | 검토 대안 | 정량·시각화 근거 | 최종 결정 | 개선 결과 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **ADR-P1** | AMR 전방 카메라와 손목 카메라 이원화로 시야 불일치·중복 연산 발생 | 전방+손목 병용 vs 손목 D455 일원화 | `5dca4c6`: Arm/Tray AMR 전방 카메라 제거, 홈 자세 `[0,-55,135,0,10,180]°` 정면 수평화 | **손목 D455 단일 센서 일원화** | 스캔·파지 시점 일치, 불필요한 센서 토픽/리소스 제거 |
| **ADR-P2** | 초기 YOLO v2/v6/v9(구 데이터)가 흰/회색 복도 벽·노란 점선·택배 상자를 봉투로 오인식 | 단순 conf 상향 vs 복도 실환경 배경 음예제 + 도메인 랜덤화 재학습 | `docs/benchmark_results/wrist_v3/` 실환경 37프레임 `v2 vs v3` 비교 그리드 (`grid_v2_vs_v3_*.png`) | **`wrist_v3` 데이터셋(360장, 4클래스, 노란 점선·조명/벽 DR, C-그리퍼 반영) 구축 및 4종 비교 학습** | `v3_yolo11n` 박스 오인식 `80→2 (-97.5%)`, `v3_rfdetr_nano` 초근접 봉투 신뢰도 `0.77→0.96`, 문/점선 FP `0` |
| **ADR-P3** | YOLO 계열 vs RF-DETR 계열 중 최종 기본 모델 선정 및 Git 배포 제약 (`git-lfs` 미설치, 100MB 제한) | YOLO11n 경량(.pt 6MB) vs RF-DETR-Nano(.pth 133MB) | `wrist_v3` 테스트셋 `trash_bag F1=100.0%`, `IoU=0.964`, `MacroF1=82.9%` (`411d894`) + 학습상태 제거 및 FP16 변환(`1c5ab24`) | **`v3_rfdetr_nano` FP16 경량화(64 MB) → `prod` 승격, `conf=0.70` 기본 적용** | 일반 Git 푸시 가능, 추론 결과 동일(`<0.001` diff), 최고 정확도 확보 |
| **ADR-P4** | 런타임 중 동일 모델이 3곳(`yolo_view`, `yolo_detect` subprocess, `nav_vision_bridge` subprocess)에서 중복 콜드 로드되어 호출마다 2~4초 지연 및 VRAM 낭비 | 프로세스별 로컬 로드 유지 vs 단일 상주 ROS 2 노드 통합 | `docs/evidence/perception/latency_before_vs_after.png`, `perception_node_report.md` (MSI RTX 5080 실측) | **`echo_trash_perception_node` 단일 상주 노드화 + `InferPerception.srv` 3모드 제공** | GPU 모델 로드 **`3회 → 1회`**, 호출당 추론 **`25.8 ms`** (서비스 RTT **`36.7 ms`**, 기존 대비 약 **92× 단축**), RF-DETR/YOLO 무수정 교체 검증 |

---

## 5. 단독 테스트 및 발표용 시각화·로그 산출

Isaac Sim 없이도 내장 Mock 손목 카메라 퍼블리셔로 전체 인지 인터페이스(`infer_image`, `detect_3d`, `/echo_trash/yolo/image_annotated`)를 검증하고 발표용 시각화·로그를 자동 생성할 수 있습니다.

```bash
# 1) 상주 인지 노드 단독 기동 (모델 자유 교체: prod | v3_yolo11n | v3_yolov8n | v3_yolo26n)
~/venvs/yolo/bin/python -m echo_trash_perception.nodes.perception_node \
    --ros-args -p model:=prod -p conf_threshold:=0.70 -p publish_debug_image:=true

# 2) Mock 카메라 + 3모드 단독 검증 및 발표용 시각화/리포트 생성
~/venvs/yolo/bin/python -m echo_trash_perception.tools.test_perception_node \
    --images-dir datasets/live_benchmark/corridor_test_data \
    --out-dir docs/evidence/perception --max-images 8 --conf 0.70
```

### 산출물 위치 (`docs/evidence/perception/`)
- `raw/` — 입력 원본 실프레임
- `vis/` — 프레임별 4클래스 마스크·신뢰도 오버레이
- `grid_perception_node.png` — 발표용 2×2 고해상도 오버레이 그리드
- `latency_before_vs_after.png` — Before(3중 subprocess 콜드 로드) vs After(단일 상주 노드) 지연 비교 차트
- `perception_node_report.json` / `perception_node_report.md` — 정량 검증 로그 및 요약 리포트
