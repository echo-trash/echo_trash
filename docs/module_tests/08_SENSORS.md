# 08. 센서 테스트 (라이다 · 카메라 · TF · clock · joint_states)

## A. 단독 시험 (Isaac GUI 끄고)
🅘
```bash
isaac_python assets/robot/mobile_manipulator/test_sensors.py --gui          # 빼면 headless
isaac_python assets/robot/mobile_manipulator/test_sensors.py --hold 60      # 검증 후 60 s 계속 발행 → 🅡 에서 직접 확인
```
시험 장면: 6×6 m 벽 + 라이다 둘레 1.5 m 기둥 8개 + 카메라 앞 낮은 상자(라이다 평면 아래 — 라이다는 못 보고 카메라만 봐야 정상).
✅ `assets/robot/mobile_manipulator/test_results/test_sensors.json`

`--hold` 중 🅡:
```bash
ros2 topic list | grep arm_robot
ros2 topic hz /arm_robot/scan
ros2 topic echo /arm_robot/joint_states --once
ros2 run tf2_ros tf2_echo odom base_link       # (프레임 이름은 topic list / TF 트리로 확인)
ros2 run rqt_image_view rqt_image_view          # 카메라 영상 고르기
```

## B. 복도 장면에서 (베이스 장면 Play 중)
```bash
ros2 topic hz /clock
ros2 topic hz /arm_robot/scan ; ros2 topic hz /tray_robot/scan
ros2 topic hz /arm_robot/wrist_camera/rgb/image_raw          # --detect yolo 로 띄웠을 때만
ros2 topic echo /tray_robot/bin_weight
```
RViz 로 한 번에: `ros2 launch echo_trash_navigation nav2_dual.launch.py rviz:=combined` (라이다 점이 벽에 겹치면 위치 추정 OK).

토픽이 안 보이면: Isaac 터미널을 `isaac_sim_env.sh "$ROS_DOMAIN_ID"` 로 열었는지, 🅡 와 `ROS_DOMAIN_ID` 가 같은지 → [`docs/run_guide/09_TROUBLESHOOTING.md`](../run_guide/09_TROUBLESHOOTING.md)

## 관련 파일
`assets/robot/mobile_manipulator/{test_sensors.py, mm_config.py}`, `demo_bag_pick/wrist_cam_ros.py`
