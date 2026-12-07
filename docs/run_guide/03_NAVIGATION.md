# 03. 주행 (Nav2 두 벌 + 편대 주행)

## 1. 구성

| 파일 (`src/echo_trash_navigation/`) | 역할 |
|:---|:---|
| `launch/nav2_dual.launch.py` | 로봇마다 네임스페이스를 붙여 Nav2 한 벌씩 (`/arm_robot`, `/tray_robot`) — 전체 런치가 include |
| `config/nav2_params_omni.yaml` | MPPI 제어기, 옆 이동·후진 허용 (좁은 복도 문 앞 정렬용) |
| `config/amcl_params.yaml` | AMCL (로봇 이름은 런치가 치환) |
| `maps/corridor.{pgm,yaml}` | 복도 점유 격자 지도 (해상도 0.05 m, origin (-7.065, -1.803)) |
| `echo_trash_navigation/coords.py` · `go_to_bag.py` | 월드 좌표 ↔ 지도 좌표 변환 `world_to_map` 및 단건 목표 이동 |
| `echo_trash_navigation/tools/viz_nav_trajectory.py` | 궤적·편대 간격 시각화 (`ros2 run echo_trash_navigation viz_nav_trajectory`) |

전체 런치는 ROS 2 표준 패키지 **`echo_trash_navigation`** (`src/echo_trash_navigation/`)을 사용합니다.

## 2. 좌표계 주의

- **`map` 프레임 = Arm 시작 자세(-7.5, 2.3, 180°) 기준** — 지도를 그 자세에서 만들었기 때문. 월드 좌표와 다릅니다.
- 미션 코드는 월드 좌표로 목표를 정하고 `world_to_map` 으로 바꿔 Nav2 에 보냅니다.
- Tray AMCL 초기 위치는 Tray 시작 자세를 Arm 기준으로 바꾼 값으로 자동 계산.
- Isaac 은 `/tf` 하나로 내보내므로 런치가 `SetRemap('/tf' → '/tf')` 로 nav2_bringup 의 `/<ns>/tf` 변경을 되돌림.

## 3. 편대 주행

- 앞장 = Arm, 뒤 = Tray. 둘 다 각자 Nav2 로 목표를 받음 (예전 `tray_follower.py` 의 cmd_vel 추종은 코너에서 벽에 부딪혀 폐기 — **같이 켜지 말 것**)
- `mission_runner` 가 두 로봇 중심 거리를 보고: **1.30 m 넘으면 Tray 출발, 1.00 m 미만이면 Tray 일시정지**
- 호수 앞 사전 정차(Pre-Stop) 후 일렬 도킹 간격 0.85 m
- 수 cm 단위 재배치(REPOSITION)는 Nav2 허용오차(8 cm) 안이라 Nav2 가 안 움직임 → 미션이 `cmd_vel` 로 직접

## 4. Nav2 만 따로 띄우기

```bash
# Isaac 에서 장면이 Play 중이어야 함 (/clock, /tf, /scan 이 나와야 AMCL 이 뜸)
ros2 launch echo_trash_navigation nav2_dual.launch.py                     # map 기본 = maps/corridor.yaml
ros2 launch echo_trash_navigation nav2_dual.launch.py rviz:=combined      # RViz 한 창 (주황 Arm / 파랑 Tray)
```
그 다음 전체 런치를 `nav2_running:=true` 로 실행하면 Nav2 를 다시 띄우지 않습니다.

확인:
```bash
ros2 topic hz /arm_robot/scan
ros2 topic echo /arm_robot/amcl_pose --once
ros2 action list | grep navigate_to_pose        # /arm_robot/navigate_to_pose, /tray_robot/navigate_to_pose
```

## 5. 자동 복구
런치 직후 Nav2 lifecycle 이 활성화되지 않으면 미션이 `lifecycle_manager_localization` → `lifecycle_manager_navigation` 순서로
RESET → STARTUP 을 보내 복구합니다 (정상 기동을 방해하지 않게 25 s 이상 비활성일 때만).

## 6. 지도를 다시 만들 때 (맵 구조를 바꾼 경우만)
- 장면을 Arm 만(`builtins._with_tray = False`) 시작 자세에 띄우고 SLAM(`isaac_sim/nav2_test/slam_mapping_params.yaml`)으로 작성 → `src/echo_trash_navigation/maps/` 에 저장
- 시작 자세를 바꾸지 말 것 (map 프레임 기준이 바뀜)

다음: [04_DETECTION.md](04_DETECTION.md)
