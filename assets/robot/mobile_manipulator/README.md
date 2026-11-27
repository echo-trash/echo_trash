# Arm AMR — 모바일 매니퓰레이터 (Isaac Sim 5.1 / ROS 2 Jazzy)

Ranger Mini(4륜 독립 조향 AMR) 위에 받침대를 세우고 Doosan M0609 + OnRobot RG2(+ 손목 D455)를 얹은 **팔+주행 로봇(`Arm AMR`)** 입니다.
쓰레기 카트는 별도의 `Tray AMR` 이 담당하며 이 로봇과 물리적으로 연결하지 않습니다 (`docs/04_ICD_TEMPLATE.md` 2대 분리형).

작업 과정·문제 해결 기록은 [`WORKLOG.md`](WORKLOG.md) 에 있습니다 (발표 자료용).

---

## 1. 폴더 구성

| 파일 | 역할 |
|---|---|
| `mobile_manipulator.usd` | **완성 로봇** (ASCII USD). 다른 씬에 Reference 로 넣어 사용 |
| `build_robot.py` | 위 USD 를 처음부터 다시 만드는 빌드 스크립트 (headless) |
| `mm_config.py` | 모든 치수·토픽·프레임·임계값 설정 (여기만 고치고 다시 빌드) |
| `mm_scene.py` | 테스트용 Task (ground + 로봇 로드, 관측값) |
| `drive_control.py` | 주행 모듈: 정지 판정(`BaseMotionMonitor`), `cmd_vel` 발행기 |
| `arm_control.py` | 팔 모듈: Lula IK/FK(`ArmKinematics`), 관절 보간·그리퍼·주행 인터록(`ArmController`) |
| `wheel_brake_script.py` | 정지 브레이크 (USD 안 ScriptNode 로 들어감) |
| `cmd_watchdog_script.py` | `cmd_vel` 0.5초 타임아웃 (USD 안 ScriptNode) |
| `lidar_scan_assembler_script.py` | LiDAR 점군 → 360° LaserScan 조립 (USD 안 ScriptNode) |
| `test_drive.py` / `test_arm.py` / `test_sensors.py` | 자동 검증 (결과: `test_results/*.json`) |
| `build_report.json` | 빌드 시 측정값 (질량·무게중심·겹침 검사 등) |
| `third_party/` | 원본 에셋 복사본 (원본 파일은 수정하지 않음) |

USD 안의 모든 참조는 **상대 경로**입니다. 폴더째 복사하면 다른 PC 에서도 동작합니다.
예외: RTX LiDAR(S2E) 모델은 NVIDIA 에셋 서버(인터넷) 에서 불러옵니다.

## 2. 로봇 구성

```
mobile_manipulator            (Ranger Mini 참조)
├─ base_link                  ← Articulation Root (차체, 42 kg)
│  ├─ lidar_link/rplidar_s2e  ← RTX 2D LiDAR (SLAMTEC RPLIDAR S2E), 스캔 높이 0.37 m
│  └─ camera_link             ← 전방 하향 RGB-D (0.385, 0, 0.30) m, 30° 아래로
├─ 4 × 조향 링크 + 4 × 바퀴   ← 원본 관절·Drive 그대로
├─ arm_mount_link             ← 받침대 (상판 0.35×0.35×0.02 m, 높이 0.35 m, 기둥 4개 0.03×0.03 m)
│  └─ arm_base_link           ← 팔 장착 기준 (파지 좌표 기준 프레임, ICD)
├─ m0609_rg2                  ← 팔 6축 + RG2 (Mimic) + 손목 D455, 원본 스케일·한계·Drive 유지
└─ joints/arm_mount_joint, arm_base_joint   ← Fixed Joint (차체 ↔ 받침대 ↔ 팔)
```

- 전체 질량 92.16 kg, 무게중심 높이 0.61 m, 정지 시 전복 한계 가속도 횡 2.63 / 종 3.8 m/s²
- Ranger 정확한 세대는 USD 에 표기가 없어 확정 불가 (외형은 Ranger Mini 2.0/3.0 치수와 일치) — `WORKLOG.md` 1번

## 3. ROS 2 인터페이스 (ICD 기준)

| 토픽 | 타입 | 방향 |
|---|---|---|
| `/arm_robot/cmd_vel` | `geometry_msgs/msg/Twist` | → Sim (vx, vy, wz 모두 사용: 전후·좌우·제자리 회전) |
| `/arm_robot/odom` | `nav_msgs/msg/Odometry` | Sim → |
| `/arm_robot/scan` | `sensor_msgs/msg/LaserScan` | Sim → (10 Hz, 3200빔, 0.26~30 m) |
| `/arm_robot/scan_points` | `sensor_msgs/msg/PointCloud2` | Sim → (LiDAR 프레임별 원시 점군, ICD 미기재) |
| `/arm_robot/joint_states` | `sensor_msgs/msg/JointState` | Sim → (20 관절, ICD 미기재) |
| `/camera/rgb/image_raw` | `sensor_msgs/msg/Image` | Sim → (640×360) |
| `/camera/depth/image_rect_raw` | `sensor_msgs/msg/Image` | Sim → (32FC1, m) |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Sim → |
| `/camera/depth/points` | `sensor_msgs/msg/PointCloud2` | Sim → (ICD 미기재) |
| `/tf`, `/tf_static`, `/clock` | | Sim → |

TF: `arm_robot/odom → arm_robot/base_link → { arm_robot/lidar_link, camera_link → camera_color_optical_frame, arm_mount_link → arm_base_link, link_1 … link_6, gripper_center … }`
- `map → arm_robot/odom` 은 SLAM/AMCL 이 담당 (원본의 `world → odom` 발행은 끔)
- 이름은 모두 `mm_config.py` 5번 섹션 상수

## 4. 안전 기능 (원본 Ranger 그래프에 노드 추가)

| 기능 | 동작 | 설정 |
|---|---|---|
| cmd_vel 타임아웃 | 마지막 명령 후 0.5초 동안 새 메시지가 없으면 속도 0 | `CMD_VEL_TIMEOUT_*` |
| 정지 브레이크 | 속도 0 이 0.5초 유지되면 바퀴를 현재 각도에 고정, 명령이 오면 즉시 해제 | `WHEEL_BRAKE_*` |
| 팔 주행 인터록 | 차체가 움직이면 팔은 접힘 자세만 허용, 진행 중 동작은 취소 후 접힘 | `BASE_STOP_*`, `BASE_MOVE_*` |

## 5. 실행 방법

**Isaac 터미널** (Isaac Sim 을 띄우는 터미널만 — Python 3.11 브리지):
```bash
cd ~/echo_trash
source scripts/isaac_sim_env.sh <ROS_DOMAIN_ID>      # isaac_ros + 도메인 + FastDDS 유선 설정
isaac                                                 # GUI. 이미 다른 Isaac 이 떠 있으면 --/exts/isaacsim.code_editor.vscode/port=8227
```
GUI 에서: `File > New` → `Create > Physics > Ground Plane` → `Create > Physics > Physics Scene`
(→ `Time Steps Per Second` 120, `Enable GPU Dynamics` 끔, `Broadphase Type` MBP — 자동 테스트와 같은 조건)
→ `File > Add Reference` 로 `mobile_manipulator.usd` → ▶ Play.
`mobile_manipulator.usd` 를 `File > Open` 으로 직접 열어 저장하면 빌드 결과물이 덮어써지니 Reference 로 넣으세요.

**ROS 터미널** (시스템 ROS 2 Jazzy, Python 3.12):
```bash
cd ~/echo_trash
source scripts/ros_net_env.sh <ROS_DOMAIN_ID>
ros2 topic list
```

### 단독(Mock) 테스트 명령
```bash
# 전진 0.2 m/s (Ctrl+C 로 끊으면 0.5초 후 자동 정지 + 브레이크)
ros2 topic pub -r 30 /arm_robot/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"
# 왼쪽 옆으로 / 제자리 회전
ros2 topic pub -r 30 /arm_robot/cmd_vel geometry_msgs/msg/Twist "{linear: {y: 0.2}}"
ros2 topic pub -r 30 /arm_robot/cmd_vel geometry_msgs/msg/Twist "{angular: {z: 0.5}}"
# 즉시 정지
ros2 topic pub --once /arm_robot/cmd_vel geometry_msgs/msg/Twist "{}"
# 확인
ros2 topic hz /arm_robot/scan
ros2 run tf2_ros tf2_echo arm_robot/base_link arm_base_link
rviz2    # Fixed Frame: arm_robot/base_link, LaserScan: /arm_robot/scan
```

### 다시 빌드 / 자동 테스트 (headless)
```bash
source scripts/isaac_sim_env.sh 87
isaac_python assets/robot/mobile_manipulator/build_robot.py
isaac_python assets/robot/mobile_manipulator/test_drive.py
isaac_python assets/robot/mobile_manipulator/test_arm.py
isaac_python assets/robot/mobile_manipulator/test_sensors.py
```
GUI Isaac 과 같은 GPU 를 쓰므로 GUI 로 작업 중일 때는 자동 테스트를 동시에 돌리지 않는 것을 권장합니다.

### 팔 제어 (코드에서)
`ArmController` 는 `request_joints(q, base_stationary)`, `request_pose(pos, quat, current_q, base_stationary)`,
`request_gripper("open"|"close")` 와 `status`/`done` 만 노출합니다. 추후 ROS 2 Action Server(`pick_and_load` 등)는 이 메서드를 감싸면 됩니다.
IK 전에는 매번 `ArmKinematics.set_base_pose()` 로 움직이는 팔 base 자세를 갱신합니다 (`test_arm.py` 참고).

## 6. 설계 결정과 알려진 한계

- **Articulation Root 를 `base_link` 로 이동**: 최상위 Xform 에 두면 PhysX 가 팔 `link_3` 을 기준으로 잡아 Play 시 뒤집힘 (`WORKLOG.md` 3번)
- **joint_1 실행 중 게인 덮어쓰기** (`ARM_GAIN_OVERRIDES`, USD 원본 불변): 원본 Drive 가 토크 한계에서 bang-bang → 차체 밀림 22.8 → 4~5 mm. 끄려면 `ARM_GAIN_OVERRIDES = {}`
- **joint_2 중력 처짐**: 바닥 근처 목표에서 IK 오차 11.7 mm. `ARM_GAIN_OVERRIDES` 에 `"joint_2": (1.0e6, 4300.0)` 추가 시 0.1 mm 로 개선되나 팔 동작 시 차체 밀림 7.8 → 11.1 mm 증가 (기본값은 원본 유지)
- **LiDAR 사각지대**: 받침대 기둥 4개 뒤 45°·135°·225°·315° 방향 각 10.7° (합 42.8°). 기둥 자체는 최소 거리(0.26 m) 안쪽이라 장애물로 잡히지 않음. 사각지대 칸은 `inf` → Nav2 obstacle layer `inf_is_valid: false`(기본값) 유지 필요
- **LiDAR 스캔 조립**: Isaac 5.1 내장 FlatScan 이 S2E 에서 빔을 빠뜨려 프레임별 점군을 직접 조립 (`WORKLOG.md` 8번)
- **낮은 장애물**: 높이 0.1 m 상자는 LiDAR 평면(0.37 m) 아래라 안 보임 → 전방 카메라 점군으로 감지 (검증됨)
- **self-collision 꺼짐**: 두 원본 모두 꺼져 있었고 Ranger 바퀴 충돌체가 차체 박스와 겹쳐 켜면 폭주

## 7. 라이선스

| 에셋 | 출처 | 라이선스 |
|---|---|---|
| Ranger Mini USD | fiveages-sim/robot_usds | Apache-2.0 (`third_party/ranger_mini/LICENSE` 동봉) |
| Doosan M0609 메시 | 수업 자료 (원 출처 doosan-robot2 로 추정) | **미확인** — 외부 재배포 전 확인 필요 |
| OnRobot RG2 메시 | 수업 자료 | **미확인** |
| RealSense D455 (rsd455) | NVIDIA Isaac Sim 에셋 | NVIDIA Isaac Sim 에셋 약관 |
| RPLIDAR S2E 센서 모델 | NVIDIA 에셋 서버 (참조만, 복사 안 함) | NVIDIA Isaac Sim 에셋 약관 |

팀 내부 사용은 문제없으나, 저장소를 외부 공개할 경우 M0609/RG2 메시 출처를 먼저 확인하세요.

## 8. 검증 결과 (2026-11-26, headless, 브레이크·타임아웃·스캔 조립기·ICD 이름 반영)

| 요구 검증 항목 | 결과 | 근거 (`test_results/*.json`) |
|---|---|---|
| 1. Play 시 튐·전복 없음 | PASS | 3초 정지 z 변화 0, roll/pitch 0.00°, 수평 drift 0.1 mm |
| 2. 전진·후진·좌우·회전·대각·정지 | PASS | 0.9 m 명령에 0.905~0.911 m (좌우 0.79 m), 회전 86° 명령에 82~84°, odom 오차 1 mm 이내 |
| 3. 받침대·팔이 차체와 함께 이동 | PASS | 주행 중 상대 위치 변화 0.00 mm, 각도 0.056° |
| 4. 정지 상태 6축 동작 | 이전 결과만 | 19/20 (이름 변경 전). 팔은 다른 팀 담당이라 이번 재검증 제외 |
| 5. 그리퍼 열기/닫기 | 이전 결과만 | 위와 동일 |
| 6. LiDAR 감지·사각지대 | PASS | 장애물 7개 1.36~1.39 m (예상 1.40), 225° 사각지대 미감지 = 예측대로, 사각지대 43.2° (예측 42.8°), 차체 자기 반사 0개 |
| 7. RGB·Depth·PointCloud | PASS | 640×360, 중앙 depth 0.599 m (기하 0.600), fx 337.2, 높이 0.1 m 상자 카메라 점군 감지 |
| 8. ROS 2 토픽·TF | PASS | 토픽 10종 수신, 필수 TF 8/8, 부모 중복 없음, `world` 프레임 없음 |
| 9. 주행·팔 독립 제어 | PASS (주행 측) | 주행 중 팔 동작 요청 거부, 접힘 자세 유지 (편차 0.30°) |
| 10. Stop → Play 초기화 | PASS | 원점 복귀 후 재주행 0.910 m |

- 센서 `test_sensors.py` **34/34**, 주행 `test_drive.py` **17/17**
- GUI 수동 확인: 정지 브레이크 (정지 중 밀림 0 mm), cmd_vel 타임아웃 (Ctrl+C 후 0.5초 내 정지)
- headless 실행은 실시간 대비 약 0.75배 속도 (토픽 wall-clock 약 4.8 Hz, 시뮬레이션 시간 기준은 정상 주기)

### 검증하지 않은 것
- 팔 테스트(`test_arm.py`) 재실행 — 팔은 다른 팀 담당이라 장착·관절 구동까지만 이 폴더 범위. 마지막 결과(19/20, 바닥 근처 IK 오차 11.7 mm)는 ICD 이름 변경·브레이크 추가 **이전** 값
- 실제 Nav2 / SLAM 연동, 복도 맵 주행
- `Tray AMR` 과 함께 띄운 2대 동시 실행 (TF·토픽 충돌 여부)
- 다른 팀원 PC 에서의 실행 (상대 경로로 구성했으나 직접 확인 안 함)
