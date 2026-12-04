# 01. 팔만 테스트 (Arm AMR: M0609C + 2FG-P20)

## A. 단독 시험 — 작은 시험 장면에서 6축·IK·그리퍼·차체 안정성 (Isaac GUI 끄고)

🅘
```bash
isaac_python assets/robot/mobile_manipulator/test_arm.py --gui      # 화면 보며 (빼면 headless)
isaac_python assets/robot/mobile_manipulator/test_arm.py --search-fold   # 접힘 자세 후보만 계산 출력
```
검사 항목: 정지 상태 6축 동작, 차체가 움직인 뒤 FK/IK, 그리퍼 열기/닫기, 팔 동작 중 차체 밀림, 팔↔주행 개별 제어.
✅ 결과 `assets/robot/mobile_manipulator/test_results/test_arm.json` (항목별 PASS/FAIL·수치)
팔 종류 바꾸기: 🅘 에서 `export ECHO_ARM=m1013a` 후 실행 (기본 `m0609c`).

## B. 복도 장면에서 팔 자세 바꾸기

먼저 [README 의 베이스 장면](README.md#베이스-장면-띄우기-복도--로봇-2대--봉투--play) (`scene_prepare.py`) 을 띄우고, 🅡 에서 `isx` 별칭을 만들어 둡니다.

### B-1. 주행용 "앞바닥 내려다보기" 자세
```bash
python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/drive_look_pose.py
isx "import builtins; builtins._look_pan_deg = 30"     # 몸통(1축)만 30° 돌림 → 다시 0 으로
```
자세 `[0, -30, 50, 0, 110, 180]°`, 3 s 동안 이동. 이 스크립트는 자세를 계속 붙잡고 있으므로 다른 팔 동작 전에 풀어 줍니다:
```bash
isx "import builtins; s=getattr(builtins,'_look_sub',None); s and s.unsubscribe(); builtins._look_sub=None; print('released')"
```

### B-2. 팔 세우기 / 접기 (엘리베이터 승하차 자세)
엘리베이터 제어기를 한 번 붙이면 팔 자세 함수도 같이 쓸 수 있습니다:
```bash
python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py   # ✅ [ElevRobot] 준비
isx "import builtins; builtins._elev_robot.set_arm_travel_pose(True)"    # 수직으로 세움 [0,0,0,0,0,180]°
isx "import builtins; builtins._elev_robot.set_arm_travel_pose(False)"   # 홈(접힘) [0,-65,135,0,60,180]°
```

### B-3. 문 앞 봉투 구역을 손목 카메라로 바라보기 (스캔 자세)
Arm 이 문 앞에 있어야 의미가 있습니다 → [02_DRIVE.md](02_DRIVE.md) 로 `door3` 까지 보낸 뒤:
```bash
isx "import builtins; builtins._scan_door = 'Door_3_West'"      # Door_1_North / Door_2_South / Door_3_West
python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/wrist_scan.py
isx "import builtins; print(getattr(builtins, '_m13_state', None))"   # ✅ {'phase': 'scan_look', 'done': True}
```
(Play 중이 아니면 `Play 중에 실행하세요` 에러)

### B-4. ROS 로 팔 접기 / 버튼 누르기 (어댑터 경유 — 실제 미션이 쓰는 방식)
🅡 (새 창) 어댑터 실행:
```bash
ECHO_VP_MODEL=prod python3 src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py
```
🅡 (다른 창):
```bash
ros2 service call /echo_trash/stow_arm std_srvs/srv/Trigger "{}"            # 팔 안전 접기
ros2 action send_goal --feedback /echo_trash/press_button common_interfaces/action/PressButton "{button: hall_upper}"
```
버튼 누르기는 Arm 이 버튼 앞에 있고 엘리베이터 제어기가 붙어 있어야 함 → [04_ELEVATOR.md](04_ELEVATOR.md) B.

### 팔 상태 보기
```bash
ros2 topic echo /arm_robot/joint_states --once
isx "import builtins; print(getattr(builtins,'_elev_press',None))"   # 버튼 누르기 진행 상태
```

## C. Isaac 없이 — 팔 IK·파지 계산만 (노트북에서)
🅡
```bash
python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_manipulation_viz.py
```
M0609 IK + 충돌 검사, 접근각 90→75→60°, 재배치 제안을 3가지 경우로 계산 → `docs/evidence/manipulation/` 에 PNG·JSON·MD.

## 관련 파일
`assets/robot/mobile_manipulator/{mm_config.py, arm_control.py, test_arm.py}`, `demo_bag_pick/{drive_look_pose.py, wrist_scan.py, elevator_robot.py}`
