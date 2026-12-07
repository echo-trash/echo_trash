# 04. Interface Control Document (ICD) — 모듈 간 ROS 2 통신 계약

> **단일 진실 소스(Single Source of Truth)**: 모든 ROS 2 노드 이름, 토픽/서비스/액션 이름, 메시지 타입, TF 프레임 이름은 본 문서와 100% 일치해야 합니다. (Phase 1~3 리팩터링 반영)

---

## 1. 좌표계 (TF Frames) 및 단위 기준

- **단위**: 길이/위치 `m` (미터), 회전/각도 `rad` (라디안), 힘 `N` (뉴턴), 질량 `kg`
- **공통 전역**: `map` (아파트 복도 전역 고정 좌표계)
- **팔+주행 로봇 (`Arm AMR`, 네임스페이스 `/arm_robot`)**:
  - `arm_robot/odom` → `arm_robot/base_link` → `arm_base_link` (조작·파지 기준 프레임) → `wrist_camera_optical_frame` (손목 D455 광학 프레임)
- **트레이+주행 로봇 (`Tray AMR`, 네임스페이스 `/tray_robot`)**:
  - `tray_robot/odom` → `tray_robot/base_link` → `tray_link` → `tray_drop_slot_1..3`

---

## 2. ROS 2 토픽 · 서비스 · 액션 명세표

### A. 시뮬레이터 / 하드웨어 브리지 (`isaac_sim/ros2_arm_bridge.py` & OmniGraph ↔ ROS 2)

> Isaac Sim 내부에서는 **ROS 2 표준 메시지만** 사용하여 Python 3.11(Isaac 내장) ↔ Python 3.12(시스템 ROS 2) ABI 충돌을 원천 차단합니다. 실기 두산 M0609(`dsr_robot2` / `ros2_control`) 전환 시 동일한 토픽 계약으로 연결됩니다.

| 이름 | 구분 | 타입 | 방향 | 설명 |
| :--- | :---: | :--- | :---: | :--- |
| `/clock` | Topic | `rosgraph_msgs/msg/Clock` | Sim → ROS 2 | 시뮬레이션 시간 (`use_sim_time:=true`) |
| `/tf`, `/tf_static` | Topic | `tf2_msgs/msg/TFMessage` | Sim → ROS 2 | 양 로봇 전체 좌표계 트리 |
| `/arm_robot/odom`, `/tray_robot/odom` | Topic | `nav_msgs/msg/Odometry` | Sim → Nav2 | 각 모바일 베이스 오도메트리 |
| `/arm_robot/scan`, `/tray_robot/scan` | Topic | `sensor_msgs/msg/LaserScan` | Sim → Nav2 | 각 로봇 2D LiDAR 스캔 |
| `/arm_robot/cmd_vel`, `/tray_robot/cmd_vel` | Topic | `geometry_msgs/msg/Twist` | Nav2 → Sim | 각 모바일 베이스 속도 명령 |
| `/arm_robot/wrist_camera/rgb/image_raw` | Topic | `sensor_msgs/msg/Image` | Sim → Perception | 손목 D455 컬러 영상 (Raw) |
| `/arm_robot/wrist_camera/rgb/image_raw/compressed` | Topic | `sensor_msgs/msg/CompressedImage` | Sim/Webcam → Perception | 손목 컬러 영상 (JPEG 압축 옵션, `use_compressed_rgb:=true`) |
| `/arm_robot/wrist_camera/depth/image_rect_raw` | Topic | `sensor_msgs/msg/Image` (`32FC1`) | Sim → Perception | 손목 D455 정렬 깊이 영상 (`m`) |
| `/arm_robot/wrist_camera/camera_info` | Topic | `sensor_msgs/msg/CameraInfo` | Sim → Perception | 손목 카메라 내부 파라미터 (`K`, `P`) |
| `/arm_robot/joint_states` | Topic | `sensor_msgs/msg/JointState` | Sim → Manipulation | `joint_1..6` + `FingerNegativeSlide`, `FingerPositiveSlide` 현재 위치 |
| `/arm_robot/gripper/contact_forces` | Topic | `std_msgs/msg/Float64MultiArray` | Sim → Manipulation | 양 손가락 패드 접촉력 `[f_neg_N, f_pos_N]` (촉각 조기 정지·`65 N` 힘 유지) |
| `/arm_robot/arm_controller/joint_trajectory` | Topic | `trajectory_msgs/msg/JointTrajectory` | Manipulation → Sim | M0609 6축 관절 궤적 명령 |
| `/arm_robot/gripper_controller/commands` | Topic | `std_msgs/msg/Float64MultiArray` | Manipulation → Sim | 2FGP20 양 손가락 슬라이드 목표 `[slide_neg_m, slide_pos_m]` |
| `/tray_robot/bin_weight` | Topic | `std_msgs/msg/Float32` | Sim → Mission | 트레이 순수 적재 무게 (`kg`) |
| `/tray_robot/bin_full` | Topic | `std_msgs/msg/Bool` | Sim → Mission | 만차 여부 (`≥ 14 kg`) |
| `/sim/reset_scene` | Service | `std_srvs/srv/Trigger` | ROS 2 → Sim | 시뮬레이션 씬·타임라인 초기화 (TCP `8226` 불필요) |

---

### B. 인지 모듈 표준 인터페이스 (`echo_trash_perception`)

| 이름 | 구분 | 타입 | 발행/요청 | 구독/응답 | 설명 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `/echo_trash/perception/trigger` | Service | `std_srvs/srv/Trigger` | Manipulation / Mission / CLI | **Perception** | 최신 동기 RGB-D 프레임 1회 추론 트리거 (`ApproximateTimeSynchronizer` + `tf2_ros`) |
| `/echo_trash/detections_3d` | Topic | `vision_msgs/msg/Detection3DArray` | **Perception** | Manipulation / Mission | 전 탐지 클래스(`trash_bag`, `parcel_box`, `fire_extinguisher`, `bicycle`) 3D 바운딩 박스 요약 |
| `/echo_trash/target_cloud` | Topic | `sensor_msgs/msg/PointCloud2` | **Perception** | Manipulation | `detections_3d`와 동일 `header.stamp`/`frame_id`의 타깃 객체 순수 3D 점군 |
| `/echo_trash/yolo/image_annotated` | Topic | `sensor_msgs/msg/Image` | **Perception** | `rqt_image_view` | 디버그·시연용 2D 마스크 오버레이 (`publish_debug_image:=true`) |
| `/echo_trash/perception/infer` | Service | `common_interfaces/srv/InferPerception` | *(Legacy)* | **Perception** | **[Deprecated]** 기존 `isaac_sim_adapter` 하위 호환용 |

---

### C. 미션 · 조작 · UI 모듈 간 인터페이스 (`echo_trash_mission`, `echo_trash_manipulation`, `echo_trash_ui`)

| 이름 | 구분 | 타입 | 발행/요청 | 구독/응답 | 설명 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `/echo_trash/call_room` | Topic | `std_msgs/msg/Int32` | **UI** (`call_button_ui`) / CLI | **Mission** | 수거 호출 호수 번호 (`101`, `102`, `103`) |
| `/echo_trash/arrival_alert` | Topic | `std_msgs/msg/String` | **Mission** | UI / 로그 | 대면 투입 요청 알림 |
| `/echo_trash/tray_item_added` | Topic | `std_msgs/msg/Bool` | Sim / CLI | **Mission** | 대면 투입 감지 이벤트 |
| `/echo_trash/detect_trash` | Service | `common_interfaces/srv/DetectTrash` | **Mission** | **Manipulation** | 관측 자세 이동 → 인지 `Trigger` → `trash_bag` 3D 좌표 + IK 도달성 사전 점검(`suggested_base_pose`) |
| `/echo_trash/pick_and_load` | Service | `common_interfaces/srv/PickTrash` | **Mission** | **Manipulation** | 2D PCA·DLS IK·촉각 파지·힘 유지 적재 실행 (불가 시 `need_reposition` + `suggested_base_pose` JSON 반환) |
| `/echo_trash/stow_arm` | Service | `std_srvs/srv/Trigger` | **Mission** | **Manipulation** | 그리퍼 개방 후 2구간 홈 자세 복귀 |
| `/echo_trash/unload_tray` | Service | `std_srvs/srv/Trigger` | **Mission** | Sim (`tray_unload_server`) | 집하장 도착 시 바구니 틸팅 배출 |
| `/echo_trash/press_button` | Action | `common_interfaces/action/PressButton` | **Mission** | Manipulation / Legacy Adapter | 엘리베이터 버튼(`hall_upper` / `hall_lower` / `car`) 누르기 |

---

## 3. `common_interfaces` 커스텀 정의 (`src/common_interfaces/`)

### `DetectTrash.srv`
```text
int32 room_number                  # 현재 탐색 중인 호수 번호
string target_frame                # 반환받을 기준 좌표계 (예: "map", "arm_base_link")
---
bool detected                      # 쓰레기봉투 감지 여부
geometry_msgs/PointStamped target  # 감지된 봉투 중심 3D 좌표 (header.frame_id == target_frame)
string message                     # JSON 요약 (conf, reachable, suggested_base_pose 등)
```

### `PickTrash.srv`
```text
geometry_msgs/PointStamped target  # 집어야 할 봉투 3D 좌표
int32 current_load_count           # 현재 트레이에 담긴 개수 (적재 슬롯 결정용)
---
bool success                       # 파지 및 트레이 적재 완료 여부
string message                     # JSON 결과 (slot_idx, forces, 실패 시 need_reposition / suggested_base_pose)
```

### `PressButton.action`
```text
string button      # "hall_upper" | "hall_lower" | "car"
---
bool success
string message
---
string phase       # 진행 단계 피드백
```
