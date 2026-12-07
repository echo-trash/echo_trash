# Echo Trash 실행 가이드 (main 기준, 2026-12-04)

Isaac Sim이 깔린 PC라면 누구든 **main 브랜치의 쓰레기 수거 시나리오 전체**를 실행할 수 있도록, 파트별로 나눈 문서입니다.
각 문서는 따로 읽어도 되지만, 처음이라면 번호 순서대로 보세요.

> 시나리오 한 줄 요약: 엘리베이터 앞에서 출발한 **Arm AMR(M0609C + 2FG-P20 + 손목 D455)**과 **Tray AMR(무게 센서 + 바구니)**가
> 2층 복도의 **현관문 3곳(101·102·103호)** 앞 봉투를 인식·파지해 Tray에 싣고, **엘리베이터로 B1에 내려가 쓰레기통에 쏟은 뒤** 2층으로 돌아옵니다.

> 📁 문서의 `~/echo_trash` 는 **저장소(ZIP 을 압축 푼) 폴더**입니다. 이름이 다르면(예: `~/Downloads/echo_trash-main`) 그 경로로 바꿔서 치세요.

## 문서 목록

| # | 문서 | 내용 |
|:-:|:---|:---|
| 0 | [00_ENV_SETUP.md](00_ENV_SETUP.md) | Isaac Sim 5.1 · ROS 2 Jazzy · colcon 빌드 · 내 PC 값 파일(`echo_env.local.sh`) · 인식용 venv · Isaac 코드 소켓 |
| 1 | [01_MAP_ENVIRONMENT.md](01_MAP_ENVIRONMENT.md) | 맵 환경: 복도, 현관문 3개, 엘리베이터, B1 쓰레기실(쓰레기통 3개), 가벽 벽화(트릭아트), 천장, 장애물 |
| 2 | [02_AMR_ROBOTS.md](02_AMR_ROBOTS.md) | Arm AMR / Tray AMR 에셋, 스폰 위치, 센서·토픽, 덤프용 바구니 경첩 |
| 3 | [03_NAVIGATION.md](03_NAVIGATION.md) | Nav2 두 벌(`/arm_robot`, `/tray_robot`), 지도, 편대 주행 |
| 4 | [04_DETECTION.md](04_DETECTION.md) | 손목 D455 + 상주 인지 노드(RF-DETR / YOLO), 서비스 모드, 단독 테스트 |
| 5 | [05_MODELS.md](05_MODELS.md) | 인식 모델 가져오기: `models/registry.yaml` 별칭, 포함된 가중치, 없는 가중치 처리 |
| 6 | [06_GRASP.md](06_GRASP.md) | 파지: 외부 표준 `manipulation_node` + `vision_pick`(2D PCA + IK + 재배치), 다른 플래너 |
| 7 | [07_MISSION_ELEVATOR.md](07_MISSION_ELEVATOR.md) | 미션 FSM, 호출 UI, 엘리베이터 승하차, B1 덤프 배출 |
| 8 | [08_RUN_FULL_SCENARIO.md](08_RUN_FULL_SCENARIO.md) | **실행 절차서** — 어느 터미널에서 무엇을 치고 무엇이 보여야 하는지, 파트별로 하나씩 켜기, 런치 인자 |
| 9 | [09_TROUBLESHOOTING.md](09_TROUBLESHOOTING.md) | 자주 겪는 문제와 해결 |
| 10 | [10_REMOTE_AND_CONFIG.md](10_REMOTE_AND_CONFIG.md) | **포트·IP·경로 바꾸기, 원격 GPU PC 에서 돌리기** (`scripts/echo_env.local.sh`) |

> **한 부분만 시험하고 싶다면** (팔만 / 주행만 / UI만 / 엘리베이터만 …) → [`docs/module_tests/README.md`](../module_tests/README.md)

## 빠른 시작 (환경이 이미 갖춰진 경우)

```bash
# 처음 한 번: 내 PC 값(포트·IP·경로·도메인)을 한 파일에
cp scripts/echo_env.example.sh scripts/echo_env.local.sh && nano scripts/echo_env.local.sh

# [터미널 A] Isaac Sim + 표준 ROS 2 브리지 (TCP 8226 없음, Python 3.11 자동 격리)
cd ~/echo_trash
source scripts/echo_env.sh
source scripts/ros_net_env.sh                 # 멀티 PC 유선 스위치망일 때
~/isaacsim/python.sh isaac_sim/run_echo_trash_sim.py

# [터미널 B] ROS 2 (Python 3.12)
cd ~/echo_trash
source scripts/echo_env.sh
source scripts/ros_net_env.sh
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install              # 처음 한 번 (저장소 루트에서만!)
source install/setup.bash
ros2 launch echo_trash_mission echo_trash.launch.py backend:=ros2
```

런치 한 줄이 Isaac 장면 준비(맵 열기 → 로봇·봉투 배치 → Play) → Nav2 두 벌 → 인지 노드 → 파지 어댑터 → 미션까지 차례로 모두 띄웁니다.

## 노드 / 프로세스 한눈에 보기

```text
[Isaac PC]  ~/isaacsim/python.sh isaac_sim/run_echo_trash_sim.py
              └─ 씬·로봇·손목카메라 + isaac_sim/ros2_arm_bridge.py (/joint_states, /contact_forces, /joint_trajectory, /sim/reset_scene)

[ROS PC]    ros2 launch echo_trash_mission echo_trash.launch.py backend:=ros2
              ├─ Nav2 × 2 (echo_trash_navigation/nav2_dual.launch.py)  /arm_robot, /tray_robot    → 03
              ├─ perception_node          /echo_trash/perception/trigger, /detections_3d, /target_cloud  → 04, 05
              ├─ manipulation_node        /echo_trash/detect_trash, /pick_and_load, /stow_arm     → 06
              ├─ mission_runner           수거 FSM + 엘리베이터 + B1 배출                           → 07
              ├─ rqt_image_view           /echo_trash/yolo/image_annotated (시연 화면)
              └─ (ui:=true) call_button_ui (echo_trash_ui) /echo_trash/call_room 101~103호 호출
```

## 원본 상세 문서 (main 에 이미 있음)

- 모듈별 설계·ADR: `docs/architecture/modules/{mission,navigation,perception,manipulation,simulation_ui}.md`
- 시스템 구조·시나리오: `docs/architecture/01_SYSTEM_ARCHITECTURE.md`, `02_SCENARIO_FLOWCHART.md`
- ROS 인터페이스(ICD): `docs/04_ICD_TEMPLATE.md`
- 네트워크(두 PC로 나눠 쓸 때): `docs/05_DEV_ENV_AND_NETWORK.md`
- 작업 기록(왜 이렇게 했는지): `assets/robot/mobile_manipulator/WORKLOG.md`
