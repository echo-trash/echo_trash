# 04. Interface Control Document (ICD) — 파트 간 통신 약속 (초안)

> **주의**: 이 문서는 4개 파트가 서로 연결되는 **유일한 기준서**입니다. 팀 킥오프 회의 직후 확정(Freeze)하며, 이후 이름이나 타입을 변경해야 할 때는 반드시 팀장 승인 후 전 파트에 공지합니다.

---

## 1. 좌표계 (TF Frames) 및 단위 기준

- **단위**: 길이/위치 `m` (미터), 회전/각도 `rad` (라디안)
- **로봇 2대 분리 구성에 따른 네임스페이스/프레임 구분 (초안 — 세부 프레임 확정 후 업데이트)**:
  - **공통 전역**: `map` (아파트 복도 전역 고정 좌표계)
  - **팔+주행 로봇 (`Arm AMR`, 네임스페이스 예: `/arm_robot`)**:
    - `arm_robot/odom` → `arm_robot/base_link` → `arm_base_link` (파지 목표 좌표 기준 프레임) → 팔 링크 → 손목 카메라 `wrist_camera_color_optical_frame` *(12-02 차체 전방 `camera_link` 제거, 손목 카메라 프레임은 아직 TF 미발행)*
  - **트레이+주행 로봇 (`Tray AMR`, 네임스페이스 예: `/tray_robot`)**:
    - `tray_robot/odom` → `tray_robot/base_link` → `tray_link` → `tray_drop_slot_1..3` (다중 적재 슬롯 기준 프레임 — Part 4가 실시간 TF로 조회해 적재 위치 보정)

---

## 2. ROS 2 토픽 & 서비스 명세표 (초안)

### A. 시뮬레이터 기본 브리지 (Part 1 OmniGraph ↔ ROS 2)

> **2대 분리 구성 주의**: 주행 토픽(`/odom`, `/scan`, `/cmd_vel`)은 각 로봇 네임스페이스(`/arm_robot/...`, `/tray_robot/...`)로 분리하여 발행/구독합니다.

| 이름 | 타입 | 방향 | 설명 |
| :--- | :--- | :---: | :--- |
| `/clock` | `rosgraph_msgs/msg/Clock` | Sim → ROS 2 | 시뮬레이션 시간 (`use_sim_time: true`) |
| `/tf`, `/tf_static` | `tf2_msgs/msg/TFMessage` | Sim → ROS 2 | 양 로봇 전체 좌표계 트리 |
| `/arm_robot/odom`, `/tray_robot/odom` | `nav_msgs/msg/Odometry` | Sim → ROS 2 | 각 모바일 베이스 주행 오도메트리 |
| `/arm_robot/scan`, `/tray_robot/scan` | `sensor_msgs/msg/LaserScan` | Sim → ROS 2 | 각 로봇 2D LiDAR 스캔 (Nav2 주행용) |
| `/arm_robot/cmd_vel`, `/tray_robot/cmd_vel` | `geometry_msgs/msg/Twist` | Part 2 → Sim | 각 모바일 베이스 속도 명령 |
| `/arm_robot/joint_states`, `/tray_robot/joint_states` | `sensor_msgs/msg/JointState` | Sim → Part 4 | 로봇팔·그리퍼 및 트레이 틸트 관절 현재 상태 |
| `/arm_robot/joint_command`, `/tray_robot/joint_command` | `sensor_msgs/msg/JointState` | Part 4 → Sim | 로봇팔·그리퍼 제어 및 2차 트레이 틸트 구동 명령 |
| `/arm_robot/wrist_camera/rgb/image_raw` | `sensor_msgs/msg/Image` | Sim → Part 3 | `Arm AMR` 손목 D455 컬러 영상 |
| `/arm_robot/wrist_camera/depth/image_rect_raw` | `sensor_msgs/msg/Image` | Sim → Part 3 | `Arm AMR` 손목 D455 깊이(Depth) 영상 |
| `/arm_robot/wrist_camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Sim → Part 3 | `Arm AMR` 손목 D455 내부 파라미터 (`fx, fy, cx, cy`) |

> **12-02 변경**: 차체 전방 카메라(`/camera/*`, `/tray_robot/camera/*`)는 Arm·Tray AMR 모두에서 제거. 비전 입력은 손목 D455 토픽만 사용.

### B. 시나리오 총괄 및 모듈 간 인터페이스 (Part 1 ~ Part 4 협업 약속)

| 이름 | 구분 | 타입 (표준 또는 `common_interfaces`) | 요청/발행 | 응답/구독 | 설명 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `/echo_trash/call_room` | Topic | `std_msgs/msg/Int32` (예: `101`, `102`) | 사용자/CLI | **Part 2** | 수거 호출 호수 번호 입력 |
| `/echo_trash/arrival_alert` | Topic | `std_msgs/msg/String` | **Part 2** | 화면/로그 | 대면 투입 요청 알림 발행 (예: `"102호 도착: 쓰레기를 투입해주세요"`) |
| `/echo_trash/tray_item_added` | Topic | `std_msgs/msg/Bool` | **Part 1** (또는 CLI) | **Part 2** | 트레이 적재 센서에 새 쓰레기 감지 시 `true` 1회 발행 |
| `/echo_trash/detect_trash` | Service | 커스텀 `DetectTrash.srv` *(아래 참조)* | **Part 2** | **Part 3** | Pre-Stop 정차 후 봉투 유무 및 3D 좌표 요청 |
| `/echo_trash/pick_and_load` | Service | 커스텀 `PickTrash.srv` *(아래 참조)* | **Part 2** | **Part 4** | 봉투 3D 좌표를 전달해 파지 후 트레이 적재 실행 요청 |
| `/echo_trash/unload_tray` | Service | `std_srvs/srv/Trigger` | **Part 2** | **Part 1 / 4** | 집하장 도착 시 하차 실행 (1차: P1 디스폰 / 2차: P4 트레이 틸팅) |
| `/echo_trash/press_button` | Action | `common_interfaces/action/PressButton` *(아래 참조)* | **Part 2** | **Part 4** | 엘리베이터 버튼(`hall_upper` / `hall_lower` / `car`)을 로봇팔로 누름. 엘리베이터는 버튼이 눌리면 스스로 호출·이동 (ROS 연결 없음), 도착은 `Arm AMR` 라이다로 문 열림 판단 *(12-01 추가)* |
| `/tray_robot/bin_weight` | Topic | `std_msgs/msg/Float32` (kg) | **Part 1** (무게 센서) | **Part 2** | 트레이 순수 쓰레기 무게 (파지 성공 판정·만차 판단) *(12-01 등록, 기존 사용 중)* |
| `/tray_robot/bin_full` | Topic | `std_msgs/msg/Bool` | **Part 1** (무게 센서) | **Part 2** | 적재 한도 초과 시 `true` (만차 → 집하장 직행) *(12-01 등록, 기존 사용 중)* |

---

## 3. `common_interfaces` 커스텀 서비스 초안

팀 회의 확정 후 `src/common_interfaces/srv/` 아래에 생성할 서비스 구조입니다.

### `DetectTrash.srv` (Part 2 → Part 3)
```text
int32 room_number                  # 현재 탐색 중인 호수 번호 (ROI 필터링용, 2차 근접 재스캔 시 0 또는 동일 호수)
string target_frame                # 반환받을 기준 좌표계 (1차 스캔: "map" / 2차 파지 스캔: "arm_base_link")
---
bool detected                      # 쓰레기봉투 감지 여부
geometry_msgs/PointStamped target  # 감지된 봉투 매듭/중심 3D 좌표 (header.frame_id == target_frame)
string message                     # 디버그 메시지
```

### `PickTrash.srv` (Part 2 → Part 4)
```text
geometry_msgs/PointStamped target  # 집어야 할 봉투 3D 좌표
int32 current_load_count           # 현재 트레이에 담긴 개수 (다중 적재 슬롯 결정용)
---
bool success                       # 파지 및 트레이 이동 동작 완료 여부
string message                     # 실패 사유 또는 상태 메시지
```

### `PressButton.action` (Part 2 → Part 4) *(12-01 추가)*
```text
string button      # "hall_upper" (2층 호출) | "hall_lower" (B1 호출) | "car" (카 안 버튼)
---
bool success
string message
---
string phase       # 진행 단계 (feedback)
```

> **구현 상태 (12-01)**: `src/common_interfaces/`에 `DetectTrash.srv`, `PickTrash.srv`, `PressButton.action` 생성 완료.
> 시뮬레이션에서는 `isaac_sim/nav2_test/isaac_sim_adapter.py`(Isaac PC에서 시스템 ROS로 실행)가 `detect_trash`(정답 위치 대역) / `pick_and_load` / `press_button` 서버를 맡고,
> `unload_tray`는 Isaac 내부 노드(`tray_unload_server`)가 제공합니다. Isaac 내부 rclpy(Python 3.11)는 시스템 빌드(3.12) 커스텀 타입을 읽지 못하므로 커스텀 타입 서버는 어댑터에 둡니다.
> `PickTrash` 응답 `message`는 시뮬에서 JSON(`need_reposition`, `suggested_base_pose`, `reposition_reason`, `arm_not_stowed` 포함)으로 확장 사용 중.
