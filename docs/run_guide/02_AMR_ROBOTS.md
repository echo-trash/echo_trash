# 02. AMR 로봇 (Arm AMR / Tray AMR)

두 로봇 모두 차체는 **AgileX Ranger Mini** (`assets/robot/mobile_manipulator/third_party/ranger_mini/Ranger Mini.usda`, Isaac ROS 2 그래프 포함).
설정값은 각 폴더의 `*_config.py` 한 곳에서만 관리하며, 이 파일들은 pxr 없이 일반 `python3` 로도 읽힙니다.

## 1. Arm AMR — `/World/arm_amr`

| 항목 | 값 |
|:---|:---|
| USD | `assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd` (기본, `ECHO_ARM=m0609c`) |
| 팔 prim | `/World/arm_amr/m0609_2fgp20` (= `builtins._arm_prim`) |
| 팔 / 그리퍼 | Doosan **M0609C** (6축) + OnRobot **2FG-P20** 곡면 핑거 |
| 손목 카메라 | RealSense **D455**, `Tool_2FGP20/Housing` 기준 (0.10, 0, 0.115) m, pitch 10° |
| 설정 파일 | `assets/robot/mobile_manipulator/mm_config.py` |
| 시작 위치 | `SPAWN_ELEVATOR = (-7.5, 2.3, 180°)` — 엘리베이터 앞 |
| 홈(접힘) 자세 | `[0, -65, 135, 0, 60, 180]°` (범퍼 안쪽 수납) |
| 엘리베이터 승하차 자세 | 팔을 세움 `[0, 0, 0, 0, 0, 180]°` → 내린 뒤 다시 접음 |
| 대체 팔 | `ECHO_ARM=m1013a` → `mobile_manipulator.usd` (M1013 + 2FG-P20), 비교용 |

ROS 토픽 (네임스페이스 `arm_robot`, TF 접두어 `arm_robot/`):
| 토픽 | 타입 | 발행 |
|:---|:---|:---|
| `/arm_robot/cmd_vel` | `geometry_msgs/Twist` | Nav2 / 미션 → Isaac (0.5 s 끊기면 정지, 정지 0.5 s 후 바퀴 브레이크) |
| `/arm_robot/odom`, `/tf` | `nav_msgs/Odometry` | Isaac (`arm_robot/odom → arm_robot/base_link`) |
| `/arm_robot/scan` | `sensor_msgs/LaserScan` | Isaac 2D 라이다 (`arm_robot/lidar_link`) |
| `/arm_robot/joint_states` | `sensor_msgs/JointState` | Isaac |
| `/arm_robot/wrist_camera/rgb/image_raw`, `/depth/image_rect_raw`, `/camera_info` | `Image`, `CameraInfo` | `wrist_cam_ros.py` (scene_prepare 가 인식 모드에서 켬) |
| `/clock` | | **Arm AMR 만** 발행 (두 대 중복 방지) |

안전/물리 요점:
- 팔이 움직이기 전 차체 정지 판정(0.01 m/s, 0.5 s 유지) 필요
- 자기 충돌 켬, 팔·그리퍼 강체 전부 접촉 보고(`PhysxContactReportAPI`) 켬 → `pick_guard` 가 "팔이 벽·문을 누르면 즉시 정지"
- 물리 120 Hz (`/physicsScene` timeStepsPerSecond 120), 렌더 60 Hz

## 2. Tray AMR — `/World/tray_amr`

| 항목 | 값 |
|:---|:---|
| USD | `assets/robot/tray_amr/tray_amr.usd` (+ `trash_basket.usd`, `weight_sensor.usd`) |
| 설정 파일 | `assets/robot/tray_amr/tray_config.py` |
| 시작 위치 | `SPAWN_ELEVATOR = (-7.5, 3.05, 180°)` — Arm 왼쪽 0.75 m |
| 구조 | 낮은 받침대 → 무게 센서(로드셀 Fixed Joint `load_cell_joint`) → 바구니(3 kg) |
| 적재 | 20 L 봉투 5 kg × 3개 = 15 kg 만재 |
| 만재 판정 | 순수 쓰레기 **14.0 kg 이상** → `bin_full = True` (해제는 13.5 kg 미만) |

ROS 토픽 (네임스페이스 `tray_robot`): `/tray_robot/cmd_vel`, `/tray_robot/odom`, `/tray_robot/scan`,
`/tray_robot/bin_weight` (`Float32`, 10 Hz), `/tray_robot/bin_full` (`Bool`), `/echo_trash/tray_item_added` (1 kg 이상 늘면 1회).

### B1 덤프 배출용 바구니 경첩 (런타임에 추가)
`setup_scene.py` 가 Play 전에 세션 레이어에서:
- 바구니 고정 관절 `joints/basket_joint` 를 끄고 **`joints/basket_tilt_joint`** (뒤쪽 아래 모서리, Y축 회전, -70°~1°, 강성 1000 N·m/deg) 를 만듦
- B1 쓰레기통 3개의 서쪽 벽을 0.30 m 로 낮춤
→ B1 에서 `elevator_robot.TrayDump` 가 바구니 앞을 들어 봉투를 쏟음 (덤프트럭 방식).

## 3. 로봇 배치 스크립트만 따로 돌리기

```bash
# Isaac GUI 가 떠 있고 코드 소켓($ECHO_ISAAC_PORT)이 켜진 상태, source scripts/echo_env.sh 한 터미널
python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/setup_scene.py
```
- 맵(changro_map) 열기 + 두 로봇 배치 + 덤프 경첩 + 카메라 뷰. `scene ready` 가 찍히면 성공
- Play 는 자동으로 하지 않음 (전체 런치에서는 scene_prepare 가 봉투 배치 후 Play)

옵션 (Isaac 쪽 `builtins` 또는 Isaac 을 켠 터미널의 환경변수):
| 값 | 의미 |
|:---|:---|
| `ECHO_SCENE=corridor` | 예전 복도 맵 |
| `ECHO_ARM=m1013a` | M1013 팔 |
| `builtins._with_tray = False` | Arm 만 (지도 만들 때 — Tray 가 라이다에 박히는 것 방지) |
| `builtins._with_arm = False` | Tray 만 (이때는 `/World/ClockGraph` 로 `/clock` 따로 발행) |

## 4. 로봇 USD 를 다시 빌드하고 싶을 때 (선택)
`mm_config.py` / `tray_config.py` 의 치수·센서·토픽을 바꾼 뒤 빌드 스크립트
(`assets/robot/mobile_manipulator/build_robot.py`, `assets/robot/tray_amr/build_tray_amr.py`)를 Isaac python 으로 실행하면 USD 가 재생성됩니다.
단독 점검 스크립트: `test_drive.py`, `test_arm.py`, `test_sensors.py`, `tray_amr/test_weight.py`.
상세 이력은 `assets/robot/mobile_manipulator/README.md`, `WORKLOG.md`.

다음: [03_NAVIGATION.md](03_NAVIGATION.md)
