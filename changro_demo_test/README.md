# changro_demo_test

`changro_world` 복도 환경(흰색 바닥·현관문 1~3호실·20L 쓰레기 봉투 3개)에 **낮은 받침대(height 0.22 m) M0609c Arm AMR**과 **Tray AMR**을 엘리베이터 앞에 복도 정면(`-Y`) 방향으로 배치한 즉시 테스트용 Isaac Sim 스테이지입니다.

## 포함 파일
- `changro_demo_test.usd`: 상대 경로(`../assets/...`) 참조로 저장된 테스트 스테이지
- `load_changro_demo_test.py`: ScriptNode opt-in 및 스테이지 오픈을 자동 수행하는 로더 스크립트
- 로봇 에셋 참조:
  - `../assets/robot/mobile_manipulator/mobile_manipulator_m0609c_low.usd` (받침대 높이 `0.22 m`, `top_z = 0.55 m`)
  - `../assets/robot/tray_amr/tray_amr_demo.usd`

## 초기 배치 (`arm_tray_amr_testing` 기본 좌표 정합)
- **Arm AMR (`/World/arm_amr`, 엘베 오른쪽)**: `(-5.97, 2.90, 0.015)`, `yaw = -90°` (`-Y` 복도 진행 방향)
- **Tray AMR (`/World/tray_amr`, 엘베 왼쪽)**: `(-7.81, 2.90, 0.015)`, `yaw = -90°` (`-Y` 복도 진행 방향)
- **20L 쓰레기 봉투 (`/World/TrashBags/TrashBag_20L_1~3`)**:
  - 1호실: `(-8.17, -1.41, 0.01)` / `4.2 kg`
  - 2호실: `(-3.13, -2.97, 0.01)` / `4.8 kg`
  - 3호실: `(-2.93, -0.47, 0.01)` / `5.0 kg`

## 실행 방법

### 1. Isaac Sim에서 스테이지 열기
- Isaac Sim에서 `changro_demo_test/changro_demo_test.usd`를 직접 열거나,
- Script Editor / VS Code Isaac Sim 확장에서 `changro_demo_test/load_changro_demo_test.py` 실행 후 **Play(▶)**

### 2. ROS 2 주행 테스트 (RViz 없이 1~3번 방 호출)
```bash
# 터미널 1: 주행 노드 실행
cd ~/echo_trash
source scripts/ros_net_env.sh 123
source install/setup.bash
ros2 run arm_tray_amr_testing arm_tray_amr_testing

# 터미널 2: 1번 방 쓰레기로 호출 (2·3번 방: data 2/3, 엘베 복귀: data 0)
cd ~/echo_trash
source scripts/ros_net_env.sh 123
ros2 topic pub --once /echo_trash/call_room std_msgs/msg/Int32 "{data: 1}"
```
