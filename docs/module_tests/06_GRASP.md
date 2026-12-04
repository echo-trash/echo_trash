# 06. 파지만 테스트 (봉투 집어 Tray 에 싣기)

## A. Isaac 없이 — 파지 계산만 (노트북에서)
🅡
```bash
python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_manipulation_viz.py   # vision_pick: 2D PCA → IK·충돌 → 접근각 90/75/60° → 재배치 제안
python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_grasp_planners.py     # 3종 플래너(vision_pick / depth_3d_pca / pointcloud_surface) 공통 인터페이스
```
✅ `docs/evidence/manipulation/` 에 `manipulation_pca_ik_reposition.png`, `*_report.{json,md}`
(저장소의 발표 자료를 덮어쓰기 싫으면 `--out-dir captures/manip_test`)

## B. 복도 장면에서 문 하나만 수거 (가장 쉬운 실제 파지 시험)
전체 런치를 짧게 — 103호 하나, 엘리베이터 없이:
```bash
ros2 launch echo_trash_mission echo_trash.launch.py doors:="3" elevator:=false
ros2 launch echo_trash_mission echo_trash.launch.py doors:="2" elevator:=false vision_model:=truth   # 인식 대신 정답 위치로 파지만 확인
ros2 launch echo_trash_mission echo_trash.launch.py doors:="1" elevator:=false bag_kg:=5 monitor:=true   # 5 kg 봉투 + 팔 부하 기록(logs/arm_load/)
```
✅ Arm 이 문 앞 정차 → 손목 스캔 → 봉투 집어 Tray 바구니에 → 시작 자리 복귀. `ros2 topic echo /tray_robot/bin_weight` 가 봉투 무게만큼 증가.

파지 방식·접근 모드 바꾸기:
| 인자 | 값 |
|:---|:---|
| `pick:=` | `vision_pick`(기본) · `camera` · `pointcloud` · `classic` |
| `vp_mode:=` | `pitch_fallback`(기본, 90→75→60°) · `pitch_rescan` · `vertical_repos` |
| `bag_offset:="3:0.12,0"` | 봉투를 구역 가장자리로 → 재배치(REPOSITION) 동작 시험 |
| `bags:="3:2"` | 한 구역에 봉투 2개 → 재스캔 루프 시험 |
| `ik_markers:=true` | IK 목표점 표시 |

## C. 서비스로 한 번만 집기 (단계별로 보고 싶을 때)
1) 베이스 장면 (`--detect yolo`) + Nav2 + 인지 노드([05](05_PERCEPTION.md) 🅡-1) + 어댑터:
```bash
ros2 launch navigation/nav2_dual.launch.py
ECHO_DETECT=yolo ECHO_PICK=vision_pick ECHO_VP_MODEL=prod \
  python3 src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py
```
2) Arm 을 103호 앞으로, Tray 를 그 뒤로:
```bash
python3 scripts/nav_goal_cmd.py arm door3 --send
python3 scripts/nav_goal_cmd.py tray -6.57 -2.353 180 --send     # Arm 뒤 0.85 m (복도 쪽, 같은 방향)
```
3) 찾기 → 집기:
```bash
ros2 service call /echo_trash/detect_trash common_interfaces/srv/DetectTrash "{room_number: 3, target_frame: map}"
#   응답의 target 좌표를 아래에 넣음
ros2 service call /echo_trash/pick_and_load common_interfaces/srv/PickTrash \
  "{target: {header: {frame_id: map}, point: {x: <x>, y: <y>, z: <z>}}, current_load_count: 0}"
```
✅ `success: true` 또는 `message` JSON 에 `need_reposition` + `suggested_base_pose` (그 자리로 옮겨 다시 호출).
팔 접기: `ros2 service call /echo_trash/stow_arm std_srvs/srv/Trigger "{}"`

> Tray 위치가 바구니 적재에 맞지 않으면 실패할 수 있습니다. 정확한 일렬 도킹은 미션이 해 주므로, 실패 원인을 따로 보려는 게 아니면 B 를 권장합니다.

## 관련 파일
`src/echo_trash_manipulation/echo_trash_manipulation/{isaac_sim_adapter.py, vision_pick/, planners/, tools/}`,
`assets/robot/mobile_manipulator/demo_bag_pick/{nav_pick_bag.py, pick_place_bags.py, pick_guard.py}`
