# 04. 엘리베이터 테스트 (카만 / 팔로 버튼 누르기 / 타고 B1 다녀오기)

엘리베이터 구조·좌표는 [`docs/run_guide/01_MAP_ENVIRONMENT.md`](../run_guide/01_MAP_ENVIRONMENT.md) 3.4.
런타임 제어기: `assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py` (Isaac 안에서 실행, `builtins._elev_robot`)
— 카·문·LED 구동은 `second_floor/elevator_controller.py`, 팔 IK 는 `second_floor/nov_30_B1_pick.py` 를 불러 씀 (둘 다 main 에 포함).

공통: [베이스 장면](README.md#베이스-장면-띄우기-복도--로봇-2대--봉투--play) (Play 중) + 🅡 에서 `isx` 별칭.

## A. 카만 오르내리기 (로봇 없이, 버튼 없이)
```bash
python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py   # ✅ [ElevRobot] 준비 (카 lower …)
isx "import builtins; builtins._elev_robot.call('upper')"     # 카를 2층으로 불러 문 열기 (로봇 전용 운행 시작)
isx "import builtins; print(builtins._elev_state)"           # phase / floor / door_open / car_z_rel / plane_on
isx "import builtins; builtins._elev_robot.go('lower')"       # 문 닫고 B1 으로
isx "import builtins; builtins._elev_robot.go('upper')"       # 다시 2층
isx "import builtins; builtins._elev_robot.release()"         # 문 닫고 로봇 전용 운행 끝
```
- 카 0.45 m/s, 문 0.40 m/s. 층간 3.31 m
- 로봇 전용 운행 중에는 호출 버튼 눌림을 무시합니다 (`release()` 후 다시 반응)
- B1 문이 열리는지 보려면 Isaac 뷰포트를 B1(z -3.3) 쪽으로 옮겨 보세요

## B. Arm 팔로 2층 호출 버튼 누르기
1) 엘리베이터 제어기 붙이기 (A 의 첫 줄)
2) Nav2 + Arm 을 버튼 앞으로:
```bash
ros2 launch echo_trash_navigation nav2_dual.launch.py            # 🅡-1
python3 scripts/nav_goal_cmd.py arm hall_button --send   # 🅡-2  → 월드 (-6.60, 3.06, 180°)
```
3) 버튼 누르기 — 둘 중 하나
```bash
# (a) Isaac 에 직접
isx "import builtins; builtins._elev_robot.press('hall_upper')"
isx "import builtins; print(builtins._elev_press)"          # phase: moving → done / failed(msg)
# (b) ROS 액션 (미션이 쓰는 방식) — 어댑터 필요
ECHO_VP_MODEL=prod python3 src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py   # 🅡-3
ros2 action send_goal --feedback /echo_trash/press_button common_interfaces/action/PressButton "{button: hall_upper}"
```
✅ 버튼이 4 mm 이상 눌리면 카가 2층으로 올라와 문이 열림 (`_elev_state` 의 `door_open` 증가).
`failed` 면 Arm 위치가 버튼에서 멀거나 팔이 닿지 않는 자세 — 2) 를 다시.
버튼 종류: `hall_upper`(2층 호출), `hall_lower`(B1 호출), `car`(카 안 — Arm 이 카 안 x -6.12, y 4.56 에 있어야 함).

## C. 로봇 두 대가 타고 B1 다녀오기 (수거 없이 엘리베이터 순서만)
미션의 엘리베이터 순서표를 그대로 실행합니다: 버튼 → 탑승(Tray 먼저) → 카 안 버튼 → B1 하차 → **덤프 배출** → 재탑승 → 2층 → 시작 자리.
```bash
# 🅡-1  Nav2
ros2 launch echo_trash_navigation nav2_dual.launch.py
# 🅡-2  어댑터 (버튼 누르기 액션)
ECHO_VP_MODEL=prod python3 src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py
# 🅡-3  미션 — 엘리베이터만
python3 src/echo_trash_mission/echo_trash_mission/mission_runner.py --detect truth --elevator-only
```
(베이스 장면은 `--detect truth` 로 띄워도 충분)
✅ 로그가 단계별로 진행되고, 끝나면 두 로봇이 2층 시작 자리로 돌아와 미션 종료.

중간 단계부터 다시: `--elevator-only --elev-from N` (N = 순서표 번호, 로그의 단계 번호).
엘리베이터 문 열림은 엘리베이터와 통신하지 않고 **Arm 라이다(`/arm_robot/scan`)로 직접 판단**합니다 — 라이다가 안 나오면 여기서 멈춤.

## 관련 파일
`demo_bag_pick/elevator_robot.py`, `src/echo_trash_mission/echo_trash_mission/mission_runner.py` (`_start_elevator`), `second_floor/elevator_controller.py`
