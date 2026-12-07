# 02. 주행만 테스트 (Arm AMR / Tray AMR, Ranger Mini 차체)

## A. 단독 시험 — 전진·후진·좌우·회전·정지·odom (Isaac GUI 끄고)

🅘
```bash
isaac_python assets/robot/mobile_manipulator/test_drive.py --gui
isaac_python assets/robot/mobile_manipulator/test_drive.py --speed 0.3 --yaw-rate 0.5 --duration 3
```
스크립트 안의 rclpy 노드가 실제 `/arm_robot/cmd_vel` 을 발행 → USD 안 Ranger 그래프가 바퀴를 물리로 굴림 (순간이동 없음).
✅ `assets/robot/mobile_manipulator/test_results/test_drive.json`

## B. 복도 장면에서 직접 몰기 (cmd_vel)

[베이스 장면](README.md#베이스-장면-띄우기-복도--로봇-2대--봉투--play) 을 띄운 뒤 🅡:

```bash
# 0.2 m/s 로 앞으로 — 20 Hz 로 계속 보내야 함 (0.5 s 끊기면 자동 정지, Ctrl+C 로 멈춤)
ros2 topic pub -r 20 /arm_robot/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"
# 제자리 회전
ros2 topic pub -r 20 /arm_robot/cmd_vel geometry_msgs/msg/Twist "{angular: {z: 0.4}}"
# 옆으로 (4륜 조향이라 가능)
ros2 topic pub -r 20 /arm_robot/cmd_vel geometry_msgs/msg/Twist "{linear: {y: 0.15}}"
# Tray 는 토픽만 바꿈
ros2 topic pub -r 20 /tray_robot/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"
```
키보드로: `sudo apt install ros-jazzy-teleop-twist-keyboard` 후
```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/arm_robot/cmd_vel
```
확인: `ros2 topic echo /arm_robot/odom --field pose.pose.position`

급출발·급정지 흔들림 비교용 정해진 순서: `python3 assets/robot/mobile_manipulator/demo_bag_pick/drive_sway_cmd.py`

> 시작 자리는 엘리베이터 앞이라 좁습니다. 처음엔 0.1~0.2 m/s 로.

## C. Nav2 로 목표 보내기

🅡-1 (베이스 장면 Play 중)
```bash
ros2 launch echo_trash_navigation nav2_dual.launch.py rviz:=combined
```
✅ RViz 에 지도 + 주황 Arm / 파랑 Tray. `ros2 action list | grep navigate_to_pose` 두 개.

🅡-2 목표 전송 (도우미가 월드 좌표 → map 좌표 변환):
```bash
python3 scripts/nav_goal_cmd.py --list                          # 지점 이름 보기
python3 scripts/nav_goal_cmd.py arm corridor_mid --send         # Arm 을 가로 복도 가운데로
python3 scripts/nav_goal_cmd.py arm door3 --send                # 103호 앞
python3 scripts/nav_goal_cmd.py arm arm_start --send            # 시작 자리로 복귀
python3 scripts/nav_goal_cmd.py tray -4.5 -1.70 0 --send        # 월드 x y yaw 직접
```
RViz 에서 `2D Goal Pose` 로 찍어도 됩니다 (패널에서 어느 로봇인지 확인).

⚠ 같은 터미널에서 Nav2 를 끄지 않고 다시 띄우면 이름이 겹쳐 목표가 전부 실패 → 끄고 `ros2 node list` 로 남은 노드 없는지 확인.

## D. 두 대 편대 주행 (미션 없이)
Nav2 두 벌이 떠 있으면 위 명령을 arm / tray 로 각각 보내면 됩니다.
미션이 하는 "Arm 앞장 + Tray 1.0~1.3 m 간격 유지" 를 그대로 보려면 미션을 문 하나로 짧게 → [09_MISSION.md](09_MISSION.md) B.

## E. Isaac 없이 — 주행 궤적·편대 간격 그림
```bash
ros2 run echo_trash_navigation viz_nav_trajectory                  # 지도 위 경로·정차점 → docs/evidence/navigation/
ros2 run echo_trash_navigation viz_nav_trajectory --record-s 60    # (시뮬 주행 중) 실제 odom 60 s 녹화해서 그림
```

## 관련 파일
`src/echo_trash_navigation/{launch/nav2_dual.launch.py, config/nav2_params_omni.yaml, config/amcl_params.yaml, maps/corridor.yaml, echo_trash_navigation/go_to_bag.py}`,
`assets/robot/mobile_manipulator/{drive_control.py, test_drive.py, cmd_watchdog_script.py, wheel_brake_script.py}`, `scripts/nav_goal_cmd.py`
