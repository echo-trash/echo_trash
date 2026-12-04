# 08. 실행 절차서 — 어느 터미널에서 무엇을 치는가

이 문서만 위에서부터 따라 치면 시나리오가 돌아가게 정리했습니다.
포트·IP·경로는 전부 `scripts/echo_env.local.sh` 의 변수로 씁니다 (→ [00_ENV_SETUP.md](00_ENV_SETUP.md) 2-1).
**명령은 전부 저장소 루트(`cd ~/echo_trash`)에서** 칩니다.

| 표시 | 의미 |
|:---|:---|
| 🅐 | Isaac 터미널 (Python 3.11 전용, `ros2` 금지) |
| 🅑 🅒 🅓 | ROS 터미널 (각 창에서 아래 "ROS 터미널 준비" 먼저) |
| ✅ | 치고 나서 보여야 하는 것 |

**ROS 터미널 준비** (🅑🅒🅓 새 창마다):
```bash
cd ~/echo_trash
source scripts/echo_env.sh
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

---

## STEP 0. 처음 한 번만

```bash
git clone <echo_trash 저장소 URL> ~/echo_trash && cd ~/echo_trash
git checkout main                                   # 또는 이 가이드가 있는 브랜치
cp scripts/echo_env.example.sh scripts/echo_env.local.sh && nano scripts/echo_env.local.sh   # 내 PC 값
source scripts/echo_env.sh
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install                      # 저장소 루트에서만
python3 -m venv --system-site-packages "$(dirname "$(dirname "$ECHO_YOLO_PY")")"
"$ECHO_YOLO_PY" -m pip install torch torchvision ultralytics rfdetr "numpy<2"
```
✅ `ls install/common_interfaces` 가 있음, `"$ECHO_YOLO_PY" -c "import torch, ultralytics, rfdetr, rclpy"` 에러 없음

---

## STEP 1. 🅐 Isaac Sim 켜기

```bash
cd ~/echo_trash
source scripts/echo_env.sh
source scripts/isaac_sim_env.sh "$ROS_DOMAIN_ID" "$ECHO_SUBNET"
isaac_gui
```
Isaac 창이 뜰 때까지 기다립니다. 코드 소켓 익스텐션(`isaacsim.code_editor.vscode`)은 `isaac_gui` 가 자동으로 켭니다 (포트 = `ECHO_ISAAC_PORT`).
맵을 열거나 Play 를 누르지 **않습니다** (다음 단계 스크립트가 함).

✅ 🅑 에서:
```bash
python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" status
```
응답이 오면 소켓 OK. `연결 실패` 면 익스텐션·포트 확인.

---

## STEP 2-A. 🅑 전체 한 번에 (평소에는 이것만)

```bash
ros2 launch echo_trash_mission echo_trash.launch.py \
    isaac_host:="$ECHO_ISAAC_HOST" isaac_port:="$ECHO_ISAAC_PORT"
```
(`isaac_host`/`isaac_port` 는 환경변수에서 기본값을 읽으므로 생략해도 같음)

✅ 순서대로 보여야 하는 것
1. `[전체 시나리오] Isaac: setup_scene.py 실행 …` → `scene ready`
2. `Isaac: nav_spawn_bag.py 실행 …` → 봉투·노란 점선 구역 생성 → `Isaac: Play`
3. `Isaac: 손목 카메라 ROS 발행` → `Isaac 촬영 화면 준비 → 왼쪽 천장 뷰 / 오른쪽 AMR 추적 뷰`
4. Nav2 두 벌 활성, rqt 창에 손목 영상 + 봉투 마스크
5. Arm·Tray 가 103호 → 102호 → 101호 수거 → 엘리베이터 → B1 덤프 → 2층 복귀 후 런치 종료

자주 쓰는 변형:
```bash
ros2 launch echo_trash_mission echo_trash.launch.py ui:=true                      # 호출 버튼 창으로 101~103호 호출
ros2 launch echo_trash_mission echo_trash.launch.py vision_model:=truth           # 인식 끔(정답 좌표) — GPU 모델·venv 없이
ros2 launch echo_trash_mission echo_trash.launch.py doors:="2" elevator:=false    # 102호 하나만, B1 생략 (빠른 파지 확인)
ros2 launch echo_trash_mission echo_trash.launch.py bags:="3:3" bag_kg:=5         # 만재 → 중간 배출 시나리오
ros2 launch echo_trash_mission echo_trash.launch.py rviz:=combined                # RViz
```
`ui:=true` 일 때 손으로 호출: 🅒 `ros2 topic pub --once /echo_trash/call_room std_msgs/msg/Int32 "{data: 103}"`

---

## STEP 2-B. 파트별로 하나씩 켜기 (문제 찾을 때 / 내 파트만 볼 때)

런치가 내부에서 하는 일을 그대로 손으로 나눈 것입니다. 앞 단계가 ✅ 여야 다음으로.

### ① 🅑 장면 준비 (맵 + 로봇 + 봉투 + Play + 손목 카메라)
```bash
python3 isaac_sim/nav2_test/scene_prepare.py --pick vision_pick --detect yolo
```
✅ 끝에 촬영 화면 준비 메시지, 종료 코드 0. Isaac 에 복도·로봇 2대·봉투 3개, 시간이 흐름(Play)
✅ 🅒 `ros2 topic hz /clock` , `ros2 topic hz /arm_robot/scan` , `ros2 topic hz /arm_robot/wrist_camera/rgb/image_raw`

> 장면만 한 단계씩 보고 싶으면 (Play 는 안 함):
> ```bash
> python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/setup_scene.py   # ✅ scene ready
> python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/nav_spawn_bag.py # ✅ 봉투 3개
> python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" \
>     run -c "import omni.timeline; omni.timeline.get_timeline_interface().play()"
> ```

### ② 🅒 Nav2 두 벌
```bash
ros2 launch navigation/nav2_dual.launch.py rviz:=combined
```
✅ RViz 에 지도 + 주황(Arm)·파랑(Tray) 로봇, `ros2 action list | grep navigate_to_pose` 에 두 개

### ③ 🅓 인지 노드
```bash
"$ECHO_YOLO_PY" src/echo_trash_perception/echo_trash_perception/nodes/perception_node.py \
    --ros-args -p model:=prod -p conf_threshold:=0.70 -p publish_debug_image:=true
```
✅ 모델 로드 로그, `ros2 run rqt_image_view rqt_image_view /echo_trash/yolo/image_annotated` 에 마스크

### ④ 🅔(새 ROS 터미널) 파지 어댑터
```bash
ECHO_DETECT=yolo ECHO_PICK=vision_pick ECHO_VP_MODEL=prod \
python3 src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py
```
✅ `준비: /echo_trash/detect_trash, /echo_trash/pick_and_load (Service), /echo_trash/press_button (Action) → Isaac <host>:<port>`
시험 (Arm 이 문 앞에 있어야 의미 있음):
```bash
ros2 service call /echo_trash/detect_trash common_interfaces/srv/DetectTrash "{room_number: 3, target_frame: map}"
ros2 action send_goal --feedback /echo_trash/press_button common_interfaces/action/PressButton "{button: hall_upper}"
```

### ⑤ 🅕(새 ROS 터미널) 미션
```bash
ECHO_DETECT=yolo ECHO_PICK=vision_pick ECHO_VP_MODEL=prod \
python3 src/echo_trash_mission/echo_trash_mission/mission_runner.py --detect yolo --doors 3 --no-elevator
```
✅ 103호 하나 수거 후 시작 자리 복귀. 엘리베이터만: `--elevator-only`, 전체: `--doors 3 2 1`

> ①~⑤ 대신 장면·Nav2 를 이미 띄워 둔 상태에서 나머지만 런치로:
> `ros2 launch echo_trash_mission echo_trash.launch.py setup:=false nav2_running:=true`

---

## STEP 3. Isaac 없이 파트별 단독 검증 (발표 그림 포함)

```bash
python3 src/echo_trash_mission/echo_trash_mission/tools/test_mission_fsm.py                 # 미션 FSM → docs/evidence/mission/
python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_manipulation_viz.py  # PCA·IK·재배치 → docs/evidence/manipulation/
python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_grasp_planners.py    # 파지 플래너 3종
python3 navigation/tools/viz_nav_trajectory.py                                              # 주행 궤적 → docs/evidence/navigation/
PYTHONPATH=src/echo_trash_perception "$ECHO_YOLO_PY" -m echo_trash_perception.tools.test_perception_node \
    --images-dir <이미지 폴더> --out-dir docs/evidence/perception --max-images 8 --conf 0.70
```

---

## 끝낼 때
- 🅑 런치: `Ctrl+C` (미션이 끝나면 자동 종료)
- 파트별로 켰다면 각 터미널 `Ctrl+C` — **Nav2 를 남겨 두면 다음 실행에서 이름이 겹쳐 목표가 전부 실패**합니다 (`ros2 node list` 로 확인)
- Isaac 은 그대로 둬도 됨. 다음 실행 때 장면을 새로 엽니다 (`setup:=true` 기본)

## 런치 인자 전체

| 인자 | 기본 | 설명 |
|:---|:---|:---|
| `isaac_host` | `$ECHO_ISAAC_HOST` → 127.0.0.1 | Isaac 코드 소켓 주소 |
| `isaac_port` | `$ECHO_ISAAC_PORT` → 8226 | Isaac 코드 소켓 포트 |
| `ui` | false | 호출 버튼 창, 문 미리 안 정함, 계속 대기 |
| `doors` | auto (`3 2 1`, ui 면 없음) | 수거 문 순서 |
| `vision_model` | prod | 모델 별칭/경로, `truth`/`gt` = 정답 모드 (05) |
| `vision_conf` | 0.70 | 인식 임계값 |
| `detect` | (비움) | 하위호환. 비우면 vision_model 로 결정 |
| `pick` | vision_pick | `vision_pick` · `camera` · `pointcloud` · `classic` |
| `vp_mode` | pitch_fallback | `pitch_fallback` · `pitch_rescan` · `vertical_repos` |
| `elevator` | true | false = B1 배출 없이 끝 |
| `bags` | (문마다 1개) | `"문:개수;…"` |
| `bag_kg` | 2.5 | 봉투 질량 |
| `bag_offset` | | `"문:dx,dy;…"` 구역 중심에서 옮김 |
| `bag_gap` | 0.05 | 한 구역 2개일 때 틈 |
| `setup` | true | false = 장면 재생성 안 함 |
| `nav2_running` | false | true = Nav2 따로 띄워 둠 |
| `nav2_log` | error | Nav2 로그 레벨 |
| `rviz` | none | `combined` · `arm` · `tray` · `both` |
| `yolo_view` | true | rqt 시연 창 |
| `recording_views` | true | Isaac 천장·AMR 추적 분할 화면 |
| `wrist_cam` | false | Isaac 화면을 손목 카메라로 |
| `ik_markers` | false | IK 목표점 마커 |
| `save_frames` | false | 손목 프레임 저장 → `captures/live_scenario/` |
| `monitor` | false | 팔 부하 감시 → `logs/arm_load/` |

문제가 있으면: [09_TROUBLESHOOTING.md](09_TROUBLESHOOTING.md) · 원격 PC 구성: [10_REMOTE_AND_CONFIG.md](10_REMOTE_AND_CONFIG.md)
