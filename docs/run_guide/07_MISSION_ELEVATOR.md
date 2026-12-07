# 07. 미션 · 호출 UI · 엘리베이터 · B1 배출

## 1. 미션 노드 `mission_runner`

파일: `src/echo_trash_mission/echo_trash_mission/mission_runner.py` (런치가 `python3 <이 파일>` 로 실행)
※ `isaac_sim/nav2_test/mission_runner.py` 는 예전 사본입니다. **표준 런치는 src 쪽**을 씁니다.

### FSM
```text
IDLE (엘리베이터 앞) ─ 호출 /echo_trash/call_room ─▶ 큐 정렬 (문 번호 내림차순 3→2→1 = 엘리베이터에서 가까운 순)
  ▶ NAV_PRE_STOP   Arm·Tray 동시 Nav2 출발, 문 앞 사전 정차 (Tray 는 Arm 뒤 0.85 m 일렬)
  ▶ DETECT_SCAN    /echo_trash/detect_trash
       ├ 미감지(첫 방문) → 팔 접기 + [ADMIN_ALERT] 기록 → 다음 호수
       └ 감지 → PICK_AND_LOAD  /echo_trash/pick_and_load
             ├ 성공 → 무게 확인 → 같은 문 재스캔 (한 방문 최대 4봉투)
             ├ 실패 + suggested_base_pose → REPOSITION (cmd_vel 미세 이동, 최대 3회) → 재시도
             └ 최종 실패 → 팔 접기 + [ADMIN_ALERT] → 다음 호수
  ▶ 만차(Tray ≥ 14.0 kg) 또는 큐 소진 → 시작 자리 복귀 → 엘리베이터 → B1 배출 → 2층 시작 자리
  ▶ 만차로 내려갔다면 남은 큐 재개
```
- 이동 중 더 가까운(번호 큰) 문이 호출되면 목표를 바꿔 그 문부터 (집는 중이면 마저 끝냄)
- Arm 은 복귀 시 시작 자리보다 0.25 m 남쪽(`ARM_RETURN_Y_OFFSET_M`)에 서서 Tray 와 간격 확보

### 구독/호출하는 것
| 인터페이스 | 타입 |
|:---|:---|
| `/echo_trash/call_room` (구독) | `std_msgs/Int32` — `1~3` 또는 `101~103` |
| `/tray_robot/bin_weight`, `/tray_robot/bin_full` (구독) | `Float32`, `Bool` |
| `/arm_robot/navigate_to_pose`, `/tray_robot/navigate_to_pose` | `nav2_msgs/action/NavigateToPose` |
| `/arm_robot/cmd_vel`, `/tray_robot/cmd_vel` | 재배치·엘리베이터 승하차 정렬용 직접 주행 |
| `/arm_robot/scan` | 엘리베이터 문이 열렸는지 **라이다로 직접 판단** (문 면 y 3.995 안쪽 빔 90% 이상이 0.15 m 넘게 뚫리면 열림) |
| `/echo_trash/detect_trash`, `/echo_trash/pick_and_load`, `/echo_trash/press_button` | 06 참고 |
| `/echo_trash/unload_tray` | `std_srvs/Trigger` — B1 덤프 배출 |

### 직접 실행 옵션 (런치를 거치지 않을 때)
```bash
python3 src/echo_trash_mission/echo_trash_mission/mission_runner.py --detect yolo --doors 3 2 1
```
| 옵션 | 의미 |
|:---|:---|
| `--doors 3 2 1` | 시작하자마자 이 호출들 (순서는 자동 정렬) |
| `--wait-calls` | 한 바퀴 끝나도 호출 대기 (UI 모드) |
| `--detect yolo\|truth` | 인식 / 정답 |
| `--no-elevator` | B1 배출 없이 시작 자리에서 끝 |
| `--elevator-only` | 수거 없이 엘리베이터 → B1 → 2층만 |
| `--elev-from N` | 엘리베이터 순서표 N 번째 단계부터 (디버그) |
| `--resume-dump` | 이미 B1 쓰레기통 앞이면 배출부터 이어서 |
| `--arm-dump` | (예전 방식) 팔로 바구니 봉투를 하나씩 쓰레기통에 |
| `--teleport-dump` | (예비) 봉투를 순간이동시켜 배출 |

## 2. 호출 UI `call_button_ui`

파일: `src/echo_trash_ui/echo_trash_ui/call_button_ui.py` (`ros2 run echo_trash_ui call_button_ui`) — 101/102/103호 버튼 + 종료 버튼, `/echo_trash/call_room` 발행만 함.
```bash
ros2 launch echo_trash_mission echo_trash.launch.py ui:=true     # 문 미리 안 정함, 버튼으로 호출, 계속 대기
# UI 없이 손으로 호출:
ros2 topic pub --once /echo_trash/call_room std_msgs/msg/Int32 "{data: 101}"
```

## 3. 엘리베이터 운행 `elevator_robot.py` (Isaac 안에서 실행)

파일: `assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py`
미션이 엘리베이터 단계에 들어가면 코드 소켓으로 이 파일을 Isaac 에 보내 `builtins._elev_robot` 를 만듭니다.
카·문·LED 구동부는 `second_floor/elevator_controller.py` 의 `ElevatorRuntimeTask` 를 불러 쓰고,
순서는 "로봇 전용 운행"으로 미션 명령에 따릅니다 (원본 FSM 은 문을 3.5 s 뒤 자동으로 닫아 로봇이 끼어서 안 씀).

| 항목 | 값 |
|:---|:---|
| 카 속도 / 문 속도 | 0.45 m/s / 0.40 m/s (로봇 태울 때) |
| 2층 호출 버튼 | Arm 이 (-6.60, 3.06) 에 서서 팔로 누름 (4 mm 이상 눌리면 호출) |
| 카 안 자리 | x -5.967, Arm y 4.56 / Tray y 5.30 (방향 180°, 옆으로 들어감). 카 안 버튼은 Arm 이 x -6.12 로 옆걸음 후 누름 |
| B1 하차 | 카에서 y 3.40 까지 직진 후 각자 자리로 |
| B1 정차 (기본 덤프 방식) | Tray (-3.80, 1.85, 180°) — 뒤를 `Bin_General` 서쪽 벽에 붙임 / Arm (-3.80, 3.05, 180°) 대기 |
| 바닥 처리 | 탑승해 내려가기 직전 2층 무한 바닥 평면 충돌을 끄고, 2층에 돌아와 카 바닥이 맞으면 다시 켬 (그동안 2층에 남은 봉투는 잠깐 kinematic) |

엘리베이터 순서표 (미션 `_start_elevator`):
1. Tray 를 시작 자리에 cmd_vel 로 정렬 (2 cm / 2°)
2. Arm → 2층 호출 버튼 앞 → **팔로 `hall_upper` 누름** → 물러남
3. 2층 문 열림 대기 (Arm 라이다로 판단)
4. **Tray 먼저 탑승**(안쪽) → Arm 팔 세움 → Arm 탑승 → **카 안 버튼(`car`)** 누름 → 문 닫히고 B1 로
5. B1 문 열림 대기 → Arm 먼저 하차(대기 자리) → 팔 접음 → Tray 하차 → 쓰레기통 앞
6. **배출** `/echo_trash/unload_tray` → Tray 바구니를 뒤 경첩으로 기울여 `Bin_General` 에 쏟음
7. Tray → Arm 순으로 재탑승 → 카 안 버튼 → 2층
8. Arm → Tray 순으로 하차 → 시작 자리 → `release()` (로봇 전용 운행 끝) → AMCL 위치 다시 잡기

Isaac 안에서 직접 시험 (Script Editor 또는 `scripts/isaac_exec.py run -c`):
```python
import builtins
e = builtins._elev_robot
e.call("upper")      # 버튼 없이 카 호출 (시험용)
e.go("lower")        # 문 닫고 B1 로
e.release()          # 로봇 전용 끝
print(builtins._elev_state)   # {"phase", "floor", "reserved", "car_z_rel", "door_open", "plane_on"}
```
엘리베이터만 처음부터: `ros2 launch echo_trash_mission echo_trash.launch.py` 대신
`python3 src/echo_trash_mission/echo_trash_mission/mission_runner.py --elevator-only` (Isaac Play + Nav2 + 어댑터가 떠 있어야 함).

## 4. 단독 FSM 테스트 (Isaac 없이)
```bash
python3 src/echo_trash_mission/echo_trash_mission/tools/test_mission_fsm.py
# → docs/evidence/mission/mission_fsm_timeline.png, mission_fsm_report.{json,md}
```

## 5. 참고
- `docs/architecture/modules/mission.md`, `docs/architecture/02_SCENARIO_FLOWCHART.md`
- 엘리베이터 구동부: `second_floor/elevator_controller.py` (`elevator_robot.py` 가 불러 씀), 팔 IK(`ArmKinematics`): `second_floor/nov_30_B1_pick.py` (버튼 누르기·`--arm-dump` 에서 불러 씀. 두 파일 다 main 에 포함, 지우거나 옮기면 엘리베이터가 안 움직임)

다음: [08_RUN_FULL_SCENARIO.md](08_RUN_FULL_SCENARIO.md)
