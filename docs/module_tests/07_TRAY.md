# 07. Tray AMR 테스트 (무게 센서·만재 / 바구니 덤프 배출)

## A. 단독 시험 — 무게 센서 (Isaac GUI 끄고)
🅘
```bash
isaac_python assets/robot/tray_amr/test_weight.py --gui        # 빼면 headless
isaac_python assets/robot/tray_amr/test_weight.py --tol 0.3    # 허용 오차 kg
```
검사: 영점, 5 kg 봉투 1~4개 측정, 3개(≥14 kg) 만재 판정, 적재 감지 토픽, 주행 중·후 측정, 재시작 시 영점, 제거 후 0 kg.
ROS 토픽(`/tray_robot/bin_weight`, `/tray_robot/bin_full`, `/echo_trash/tray_item_added`)까지 확인.
✅ 결과 `assets/robot/tray_amr/test_results/test_weight.json`

실행 중 다른 🅡 에서:
```bash
ros2 topic echo /tray_robot/bin_weight
ros2 topic echo /tray_robot/bin_full
ros2 topic echo /echo_trash/tray_item_added
```

## B. 복도 장면에서 무게 보기
베이스 장면 + 파지 한 번([06_GRASP.md](06_GRASP.md) B) 하면서 🅡 `ros2 topic echo /tray_robot/bin_weight` — 봉투가 들어갈 때마다 `bag_kg`(기본 2.5) 만큼 증가.
만재(14 kg) 시나리오: `ros2 launch echo_trash_mission echo_trash.launch.py bags:="3:3" bag_kg:=5` → 103호에서 3개 싣고 만재 → 중간 배출 → 나머지 문.

## C. 바구니 덤프 배출 (B1 쓰레기통에 쏟기)
덤프는 **바구니에 봉투가 있을 때만** 움직입니다 (비어 있으면 바로 `done`).
`setup_scene.py` 가 바구니 고정 관절을 뒤쪽 아래 경첩(`/World/tray_amr/joints/basket_tilt_joint`, -70°~1°)으로 바꿔 둔 상태여야 합니다 — 베이스 장면이면 자동.

가장 확실한 방법 — 봉투 하나 싣고 B1 까지 전부:
```bash
ros2 launch echo_trash_mission echo_trash.launch.py doors:="3"
```
✅ B1 에서 Tray 가 `Bin_General`(초록 통) 서쪽 벽에 뒤를 붙이고 앞을 들어 쏟음 → 응답 로그 `unload_tray 응답: success=True (1/1)`.

이미 B1 쓰레기통 앞에 서 있는 상태에서 배출만 다시:
```bash
ros2 service call /echo_trash/unload_tray std_srvs/srv/Trigger "{}"     # Isaac 안 elevator_robot 이 제공 (Play 중이어야)
python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" run -c "import builtins; print(builtins._elev_dump)"
```
또는 미션으로: `python3 src/echo_trash_mission/echo_trash_mission/mission_runner.py --detect truth --resume-dump` (B1 쓰레기통 앞에서 배출부터 이어서 2층 복귀까지).

## 관련 파일
`assets/robot/tray_amr/{tray_config.py, weight_sensor_script.py, load_interlock_script.py, test_weight.py}`,
`demo_bag_pick/setup_scene.py` (`_prepare_tray_dump`), `demo_bag_pick/elevator_robot.py` (`TrayDump`, `/echo_trash/unload_tray`)
