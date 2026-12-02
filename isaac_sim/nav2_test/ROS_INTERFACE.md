# Echo Trash — ROS 2 연결 명세 (실제 구현 기준, 12-02 jhk)

`ros2 launch isaac_sim/nav2_test/echo_trash.launch.py` 로 띄웠을 때 **실제로 오가는** 노드·토픽·서비스·액션·TF·소켓 연결을 정리한 문서.
출처: 코드(`isaac_sim/nav2_test/*.py`, `assets/robot/**`), Isaac 장면의 OmniGraph ROS 노드(실행 중 장면에서 직접 읽음),
`ros2 topic/service/action list` (12-02 launch 실행 중) 대조.

> 이 문서는 Part 1 폴더 안의 **구현 현황표**입니다. 공용 약속은 `docs/04_ICD_TEMPLATE.md` 가 기준이며,
> 둘이 다른 곳은 [8. ICD 와 다른 점](#8-icd-와-다른-점-팀장-공유용) 에 모아 두었습니다 (ICD 수정은 팀장 합의 후).

---

## 0. 실행 환경

| 항목 | 값 | 비고 |
|---|---|---|
| ROS 2 | Jazzy | Isaac 쪽은 Isaac 내장 `isaac_ros` (Python 3.11), 나머지는 `/opt/ros/jazzy` (Python 3.12) |
| `ROS_DOMAIN_ID` | `123` (혼자 작업 시) | Isaac 터미널과 launch 터미널이 같아야 함 |
| RMW | `rmw_fastrtps_cpp` | `FASTRTPS_DEFAULT_PROFILES_FILE=~/.ros/fastdds_whitelist.xml` (유선 IP 고정, `scripts/ros_net_env.sh`) |
| 시간 | `/clock` (Isaac) + 모든 Nav2 노드 `use_sim_time: true` | |
| Isaac 코드 소켓 | `127.0.0.1:8226` (`ECHO_ISAAC_PORT`) | **ROS 가 아님** — 7절 참고 |

---

## 1. 전체 구성

```
 ┌──────────────────────── Isaac Sim 5.1 (한 프로세스) ────────────────────────┐
 │ OmniGraph ROS 브리지                         Isaac 안 Python (rclpy)          │
 │  /clock, /tf, /tf_static                      lidar_scan_assembler ×2         │
 │  /<robot>/odom, joint_states, scan_points     weight_sensor (Tray)            │
 │  /<robot>/cmd_vel 구독 → 조향·바퀴           tray_unload_server (엘리베이터)  │
 │  카메라: /camera/*, /tray_robot/camera/*,                                     │
 │          /arm_robot/wrist_camera/*                                            │
 │  ※ 팔·그리퍼·파지·엘리베이터·버튼 = 코드 소켓 8226 으로 실행 (ROS 아님)       │
 └───────────────▲──────────────────────────────────────────▲───────────────────┘
       ROS 2 (DDS, domain 123)                     코드 소켓 8226 (TCP, Python 문자열)
 ┌─────────────────┴──────────────────────────────────────────┴───────────────────┐
 │ echo_trash.launch.py                                                            │
 │  ① scene_prepare (1회)  ──소켓──▶ 장면 만들기·Play·손목 카메라 그래프           │
 │  ② Nav2 ×2 (/arm_robot, /tray_robot)  ◀── odom·scan·tf / ──▶ cmd_vel            │
 │     isaac_sim_adapter  ◀── detect/pick 서비스, press 액션 ──  mission_runner     │
 │        └──소켓──▶ YOLO 스캔·파지·버튼 (Isaac 안 스크립트)                         │
 │     mission_runner ── NavigateToPose ──▶ Nav2 / cmd_vel 직접(정렬·엘리베이터)    │
 │     yolo_view → rqt_image_view,  call_button_ui → /echo_trash/call_room         │
 │     arm_load_monitor (monitor:=true) ──소켓──▶ 팔 부하 기록                       │
 └─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 노드 목록

### 2-1. 우리가 만든 노드 (launch 가 실행)

| 노드 이름 | 파일 | 실행 | 하는 일 |
|---|---|---|---|
| `/mission_runner` | `isaac_sim/nav2_test/mission_runner.py` | 항상 | 총괄 상태머신: 호출 → 출동 → 인식 → 파지 → (다시 인식) → 복귀 → 엘리베이터·B1 배출 → 2층 |
| `/isaac_sim_adapter` | `isaac_sim/nav2_test/isaac_sim_adapter.py` | 항상 | Part 3·4 대역: 인식·파지 서비스, 버튼 액션 서버. 실제 동작은 소켓으로 Isaac 에 시킴 |
| `/yolo_view` | `isaac_sim/nav2_test/yolo_view.py` (YOLO venv) | `detect:=yolo` + `yolo_view:=true` | 손목 영상에 YOLO 박스 그려 다시 발행 (시연 화면) |
| `rqt_image_view` | (ROS 패키지) | 위와 같이 | `/echo_trash/yolo/image_annotated` 표시 |
| `/call_button_ui` | `isaac_sim/nav2_test/call_button_ui.py` | `ui:=true` | 101/102/103호 호출 버튼 창 |
| (ROS 노드 아님) `scene_prepare` | `isaac_sim/nav2_test/scene_prepare.py` | 맨 처음 1회 | 소켓으로 장면 준비. 실패하면 launch 전체 종료 |
| (ROS 노드 아님) `arm_load_monitor` | `isaac_sim/nav2_test/arm_load_monitor.py` | `monitor:=true` | 소켓으로 팔 부하 기록 → `logs/arm_load/*.csv·png` |

### 2-2. Isaac 안에서 도는 rclpy 노드

| 노드 이름 | 만든 곳 | 하는 일 |
|---|---|---|
| `/arm_robot/lidar_scan_assembler`, `/tray_robot/lidar_scan_assembler` | `assets/robot/mobile_manipulator/lidar_scan_assembler_script.py` (OmniGraph 스크립트 노드) | RTX 라이다 점군 `scan_points` → 2D `scan` (10 Hz) |
| `/tray_robot/weight_sensor` | `assets/robot/tray_amr/weight_sensor_script.py` | 바구니 무게 → `bin_weight`·`bin_full`·`tray_item_added` (10 Hz) |
| `/tray_unload_server` | `assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py` | `/echo_trash/unload_tray` 서비스 (B1 덤프 배출) |

OmniGraph ROS 노드(퍼블리셔·구독자)는 ROS 노드 이름이 따로 안 보이고 토픽만 보입니다 (3절).

### 2-3. Nav2 두 벌 (`nav2_dual.launch.py`, 네임스페이스 `/arm_robot`, `/tray_robot`)

로봇마다 같은 구성 (Jazzy `nav2_bringup`, `use_composition: False`):

| 묶음 | 노드 |
|---|---|
| 위치 추정 | `map_server`, `amcl`, `lifecycle_manager_localization` |
| 주행 | `controller_server`, `planner_server`, `smoother_server`, `behavior_server`, `bt_navigator`, `waypoint_follower`, `velocity_smoother`, `collision_monitor`, `route_server`, `docking_server`, `lifecycle_manager_navigation` |

- 파라미터: `nav2_params.yaml` (Arm 기준, Tray 는 launch 가 프레임·토픽 이름만 바꿔 임시 파일 생성), AMCL 은 `amcl_params.yaml`
- 지도: `maps/` (changro_map, 엘리베이터 포함). `map` 프레임 = Arm 시작 자세 기준
- ⚠ `/tf`, `/tf_static` 은 네임스페이스 없이 Isaac 것을 그대로 씀 (`SetRemap('/tf'→'/tf')`)

---

## 3. 토픽

QoS 표기: **S** = sensor_data (Best Effort, Volatile), **R** = Reliable 기본 (depth 10), **R-TL** = Reliable + Transient Local (늦게 켠 쪽도 마지막 값 받음)

### 3-1. Isaac → ROS (센서·상태)

| 토픽 | 타입 | 발행 (Isaac) | 구독 | 주기·QoS | ICD |
|---|---|---|---|---|---|
| `/clock` | `rosgraph_msgs/Clock` | OmniGraph `PublishClock` (arm_amr) | 모든 Nav2 노드 | 매 프레임 | ✅ |
| `/tf` | `tf2_msgs/TFMessage` | OmniGraph: `<robot>/odom→<robot>/base_link`, 팔 링크·트레이 링크 | Nav2, RViz | 매 프레임 | ✅ |
| `/tf_static` | `tf2_msgs/TFMessage` | OmniGraph: `base_link→lidar_link / camera_link / camera_color_optical_frame` | Nav2, RViz | | ✅ |
| `/arm_robot/odom`, `/tray_robot/odom` | `nav_msgs/Odometry` | OmniGraph `PublishOdometry` (frame `<robot>/odom` → `<robot>/base_link`) | Nav2(controller·velocity_smoother·collision_monitor), **mission_runner** (S) | 매 프레임 | ✅ |
| `/arm_robot/scan_points`, `/tray_robot/scan_points` | `sensor_msgs/PointCloud2` | OmniGraph `RtxLidarHelper` (frame `<robot>/lidar_link`) | lidar_scan_assembler | | ❌ 미기재 (중간 단계) |
| `/arm_robot/scan`, `/tray_robot/scan` | `sensor_msgs/LaserScan` | `lidar_scan_assembler` (Isaac 안 rclpy) | Nav2(amcl·costmap·collision_monitor), **mission_runner** (Arm 만, 엘리베이터 문 열림 판단, S) | 10 Hz | ✅ |
| `/arm_robot/joint_states`, `/tray_robot/joint_states` | `sensor_msgs/JointState` | OmniGraph `PublishJointState` | (지금 구독하는 노드 없음) | 매 프레임 | ✅ |
| `/camera/rgb/image_raw` | `sensor_msgs/Image` | OmniGraph (Arm **차체 앞** 카메라, frame `camera_color_optical_frame`) | (지금 안 씀) | | ✅ |
| `/camera/depth/image_rect_raw`, `/camera/depth/points`, `/camera/camera_info` | Image / PointCloud2 / CameraInfo | 위와 같음 | (지금 안 씀) | | ✅ (points 는 ❌) |
| `/tray_robot/camera/{rgb/image_raw, depth/image_rect_raw, depth/points, camera_info}` | Image / PointCloud2 / CameraInfo | OmniGraph (Tray 앞 카메라, frame `tray_robot/camera_color_optical_frame`) | (지금 안 씀) | | ❌ 미기재 |
| `/arm_robot/wrist_camera/rgb/image_raw` | `sensor_msgs/Image` | OmniGraph `WristCamGraph` (손목 D455, `wrist_cam_ros.py` 가 장면 준비 때 만듦, frame `wrist_camera_color_optical_frame`) | `yolo_detect`(어댑터가 실행), `yolo_view` (S) | 렌더 3장에 1장 (~15 Hz) | ❌ 미기재 |
| `/arm_robot/wrist_camera/depth/image_rect_raw` | `sensor_msgs/Image` | 위와 같음 | `yolo_detect` (S) | 위와 같음 | ❌ 미기재 |
| `/arm_robot/wrist_camera/camera_info` | `sensor_msgs/CameraInfo` | 위와 같음 | `yolo_detect` (S) | 위와 같음 | ❌ 미기재 |
| `/tray_robot/bin_weight` | `std_msgs/Float32` (kg, 바구니 무게 뺀 순수 쓰레기) | `weight_sensor` | **mission_runner** (파지 성공·만재 판단), call_button_ui | 10 Hz, R | ✅ (12-01 등록) |
| `/tray_robot/bin_full` | `std_msgs/Bool` | `weight_sensor` (14.0 kg 이상, 히스테리시스 0.5 kg) | **mission_runner**, call_button_ui | 바뀔 때, R-TL | ✅ (12-01 등록) |
| `/echo_trash/tray_item_added` | `std_msgs/Bool` | `weight_sensor` (안정 무게가 1.0 kg 이상 늘면 true 1회) | (지금 구독하는 노드 없음 — 미션은 bin_weight 로 판단) | 이벤트 | ✅ |

### 3-2. ROS → Isaac (구동 명령)

| 토픽 | 타입 | 발행 | 구독 (Isaac) | 비고 | ICD |
|---|---|---|---|---|---|
| `/arm_robot/cmd_vel` | `geometry_msgs/Twist` | ① Nav2 `collision_monitor` (최종 출력) ② **mission_runner** 직접 (Tray 옆 정렬, 재배치, 엘리베이터 탑승·하차·B1 이동) | OmniGraph `SubscribeTwist` → 4륜 조향 제어 (`steering_wheel_controller`) | ①② 는 동시에 안 보냄 (미션이 Nav2 목표 취소 후 직접) | ✅ |
| `/tray_robot/cmd_vel` | `geometry_msgs/Twist` | 위와 같음 (Tray) | 위와 같음 | | ✅ |

Nav2 안쪽 속도 흐름 (로봇마다): `controller_server` → `cmd_vel_nav` → `velocity_smoother` → `cmd_vel_smoothed` → `collision_monitor` → `/<robot>/cmd_vel`

### 3-3. 미션·화면 (우리 노드끼리)

| 토픽 | 타입 | 발행 | 구독 | QoS | ICD |
|---|---|---|---|---|---|
| `/echo_trash/call_room` | `std_msgs/Int32` (호수 101~103 또는 문 번호 1~3) | `call_button_ui` (또는 CLI `ros2 topic pub`) | **mission_runner** | R | ✅ |
| `/echo_trash/arrival_alert` | `std_msgs/String` | ⚠ **지금 발행하는 노드 없음** | call_button_ui (있으면 표시) | | ✅ (Part 2 발행 예정) |
| `/echo_trash/follow_mode` | `std_msgs/String` | mission_runner | (예전 `tray_follower.py` — 지금은 안 띄움) | | ❌ 내부 검증용 |
| `/echo_trash/yolo/image_annotated` | `sensor_msgs/Image` | `yolo_view` | `rqt_image_view` | depth 2 | ❌ 미기재 |
| `/arm_robot/initialpose`, `/tray_robot/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` | mission_runner (B1 다녀온 뒤 AMCL 위치 다시 알려 줌) | 각 로봇 `amcl` | | ❌ (Nav2 표준) |

---

## 4. 서비스

| 서비스 | 타입 | 서버 | 클라이언트 | 언제 | ICD |
|---|---|---|---|---|---|
| `/echo_trash/detect_trash` | `common_interfaces/srv/DetectTrash` | `isaac_sim_adapter` | mission_runner | 문 앞 도착 후, **파지 후 다시 인식** (봉투 더 있나) | ✅ |
| `/echo_trash/pick_and_load` | `common_interfaces/srv/PickTrash` | `isaac_sim_adapter` | mission_runner | Tray 붙은 뒤 파지 → 바구니 투입 | ✅ |
| `/echo_trash/unload_tray` | `std_srvs/srv/Trigger` | `tray_unload_server` (Isaac 안) | mission_runner | B1 쓰레기통 앞 덤프 배출 | ✅ |
| `/<robot>/lifecycle_manager_localization/is_active`, `/<robot>/lifecycle_manager_navigation/is_active` | `std_srvs/srv/Trigger` | Nav2 | mission_runner | 출동 전 Nav2 '정말 활성' 확인 | (Nav2 표준) |

**DetectTrash** (요청 `room_number`, `target_frame`="map" → 응답 `detected`, `target`(PointStamped), `message`)
- `message` 는 JSON: `source`(yolo/truth), `conf`, `world_xy`, `err_cm`, `plan`(ok_here / reposition / no_pose), `suggested_base_pose`, `left_in_zone`(기록용), `arm_not_stowed`(봉투 없음 뒤 팔 접기 실패 시, 12-02)

**PickTrash** (요청 `target`, `current_load_count` → 응답 `success`, `message`)
- `message` 는 JSON: `need_reposition`, `suggested_base_pose`, `reposition_reason`, `arm_not_stowed` (팔 못 접음 → 미션 정지)

---

## 5. 액션

| 액션 | 타입 | 서버 | 클라이언트 | 언제 | ICD |
|---|---|---|---|---|---|
| `/arm_robot/navigate_to_pose`, `/tray_robot/navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | Nav2 `bt_navigator` | mission_runner | 문 앞 이동, Tray 따라가기, 복귀 (먼 길은 Nav2) | (Nav2 표준) |
| `/echo_trash/press_button` | `common_interfaces/action/PressButton` | `isaac_sim_adapter` | mission_runner | 엘리베이터 버튼 `hall_upper` / `hall_lower` / `car` (피드백 `phase`) | ✅ |

---

## 6. TF 트리

```
map ──(AMCL, 로봇마다)──▶ arm_robot/odom ──(Isaac)──▶ arm_robot/base_link ─┬─(static)─▶ arm_robot/lidar_link
                                                                        ├─(static)─▶ camera_link → camera_color_optical_frame
                                                                        └─(Isaac /tf)─▶ arm_mount_link → arm_base_link → link_1 … link_6 …
map ──(AMCL)──▶ tray_robot/odom ──(Isaac)──▶ tray_robot/base_link ─┬─(static)─▶ tray_robot/lidar_link
                                                                  ├─(static)─▶ camera_link → tray_robot/camera_color_optical_frame
                                                                  └─(Isaac /tf)─▶ tray_mount_link, tray_link
```
- Isaac 의 `world → odom` 발행 노드(`TFWorld2Odom`)는 연결이 끊겨 있어 **발행 안 함** (AMCL 의 `map → odom` 과 안 겹침, 12-02 장면에서 확인)
- 손목 카메라 프레임 `wrist_camera_color_optical_frame` 은 **TF 에 없음**. YOLO 는 카메라 월드 자세를 소켓으로 읽어 좌표 변환 (`yolo_detect.cam_world_matrix`)
- 단위: m, rad

---

## 7. ROS 가 아닌 연결 — Isaac 코드 소켓 (`127.0.0.1:8226`)

Isaac 안에서 Python 코드를 실행시키는 TCP 소켓 (Isaac VS Code 확장 방식). **팔·그리퍼·파지·엘리베이터는 ROS 토픽이 아니라 이 길로 움직입니다.**
(ICD 의 `/arm_robot/joint_command` 는 아직 안 씀)

| 보내는 쪽 | 무엇을 | Isaac 안 스크립트 |
|---|---|---|
| scene_prepare | 장면 만들기·봉투 배치·Play, 남은 콜백 해제, 손목 카메라 ROS 그래프 | `setup_scene.py`, `nav_spawn_bag.py`, `wrist_cam_ros.py` |
| isaac_sim_adapter (detect) | 팔을 손목 스캔 자세로, (봉투 없으면) 홈으로 접기, 파지 계획만 | `yolo_detect.scan_door` → `wrist_scan.py`, `nav_pick_bag.py`(plan_only) |
| isaac_sim_adapter (pick) | 손목 카메라 점군 촬영 → 파지·투입 | `pc_scan.py`, `nav_pick_bag.py` → `pick_place_bags.py` |
| isaac_sim_adapter (press) | 팔로 엘리베이터 버튼 누르기 | `elevator_robot.press()` |
| mission_runner | 엘리베이터 제어기 설치·해제, 적재 인터록 | `elevator_robot.py` |
| arm_load_monitor | 관절 오차·토크 % 기록 (읽기만) | (코드 문자열) |

---

## 8. ICD 와 다른 점 (팀장 공유용)

ICD(`docs/04_ICD_TEMPLATE.md`)는 공용 구역이라 여기서 고치지 않았습니다. 합의가 필요한 항목:

| # | 항목 | 지금 구현 | ICD | 제안 |
|---|---|---|---|---|
| 1 | 손목 카메라 | `/arm_robot/wrist_camera/{rgb/image_raw, depth/image_rect_raw, camera_info}` 로 봉투 인식 | 없음 (`/camera/*` 차체 앞 카메라만) | 손목 카메라 토픽 추가 (Part 3 인식 입력) |
| 2 | YOLO 시연 영상 | `/echo_trash/yolo/image_annotated` | 없음 | 추가 (화면용) |
| 3 | 팔 제어 | 코드 소켓 8226 (ROS 아님) | `/arm_robot/joint_command` (JointState) | 당분간 소켓 유지, 실로봇 이식 시 joint_command 로 |
| 4 | 도착 알림 | `/echo_trash/arrival_alert` 발행자 없음 | Part 2 발행 | mission_runner 에서 발행 추가 여부 결정 |
| 5 | 투입 감지 | `/echo_trash/tray_item_added` 발행만, 미션은 `bin_weight` 로 판단 | Part 2 구독 | 둘 중 하나로 통일 |
| 6 | 라이다 점군 | `/<robot>/scan_points` (PointCloud2, scan 만드는 중간 단계) | 없음 | 내부용으로 표기만 |
| 7 | Tray 앞 카메라 | `/tray_robot/camera/*` | 없음 | 쓸 계획 없으면 끄기 (렌더 부하) |
| 8 | 프레임 이름 | Arm 카메라 `camera_color_optical_frame` (접두어 없음), Tray 는 `tray_robot/…` 접두어 | Arm 예시 `arm_base_link` 등 접두어 없음 | Arm 쪽도 `arm_robot/` 접두어로 통일할지 |
| 9 | DetectTrash 응답 | `message` JSON 에 `plan`, `suggested_base_pose`, `arm_not_stowed` 등 | `message` = 디버그 문자열 | JSON 필드 목록을 ICD 에 적기 |

---

## 9. 확인 명령 (저장소 루트, `ros_set && source install/setup.bash`, 도메인 123)

```bash
ros2 topic list -t                       # 토픽 + 타입
ros2 topic info -v /arm_robot/cmd_vel    # 누가 발행·구독하는지 (QoS 포함)
ros2 service list -t | grep echo_trash
ros2 action list -t
ros2 run tf2_tools view_frames           # TF 트리 PDF
ros2 topic hz /arm_robot/wrist_camera/rgb/image_raw
ros2 topic pub --once /echo_trash/call_room std_msgs/msg/Int32 "{data: 103}"    # 호출 (단독 시험)
```
⚠ `ros2 node list` / `topic list` 는 DDS 탐색이 덜 끝나면 일부가 빠져 보임 (12-02 확인: 우리 노드 토픽 일부 누락). 몇 초 뒤 다시 보거나 `ros2 daemon stop` 후 재시도.
