# 08. 전체 시나리오 실행

전제: [00_ENV_SETUP.md](00_ENV_SETUP.md) 의 체크리스트를 모두 통과.

## 1. 실행 순서

### 터미널 A — Isaac Sim
```bash
cd ~/echo_trash
source scripts/isaac_sim_env.sh 87
isaac_gui
```
- 뜨면 `Window → Extensions → isaacsim.code_editor.vscode` 켜기 (포트 8226)
- 맵을 직접 열 필요 없음 (런치가 `changro_map.usd` 를 염)
- Play 도 누르지 말 것 (런치가 봉투를 놓은 뒤 Play)

### 터미널 B — ROS 2 전체 런치
```bash
cd ~/echo_trash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=87
ros2 launch echo_trash_mission echo_trash.launch.py
# (같은 것) ros2 launch isaac_sim/nav2_test/echo_trash.launch.py   ← 하위호환 래퍼
```

### 진행되는 일
1. `scene_prepare` — 소켓·도메인 확인 → 남은 Nav2 노드 검사 → `setup_scene.py`(맵+로봇) → `nav_spawn_bag.py`(문 3곳 봉투+노란 점선 구역) → Play(8 s 안정화) → 손목 카메라 발행 → 천장/AMR 추적 분할 화면
2. 성공하면 Nav2 ×2, 인지 노드, 어댑터, 미션, rqt 시연 창이 동시에 뜸
3. 미션: 103호 → 102호 → 101호 수거 → 시작 자리 → 엘리베이터 → B1 덤프 → 2층 복귀
4. 미션이 끝나면 런치 전체 종료 (Isaac 은 그대로 — 화면 확인용). `ui:=true` 면 계속 대기, Ctrl+C 로 종료

## 2. 자주 쓰는 실행 예

```bash
ros2 launch echo_trash_mission echo_trash.launch.py                                 # 기본: 3→2→1, RF-DETR prod, vision_pick
ros2 launch echo_trash_mission echo_trash.launch.py ui:=true                        # 호출 버튼 창으로 101~103호 호출
ros2 launch echo_trash_mission echo_trash.launch.py vision_model:=truth             # 인식 없이 정답 좌표 (venv·GPU 모델 불필요)
ros2 launch echo_trash_mission echo_trash.launch.py doors:="2" elevator:=false      # 102호 하나만, B1 안 내려감 (파지만 빨리 확인)
ros2 launch echo_trash_mission echo_trash.launch.py bags:="3:3" bag_kg:=5           # 103호에 5 kg 봉투 3개 → 만재 → 중간 배출 → 나머지
ros2 launch echo_trash_mission echo_trash.launch.py bag_offset:="3:0.12,0"          # 봉투를 구역 가장자리로 옮겨 놓고
ros2 launch echo_trash_mission echo_trash.launch.py rviz:=combined                  # RViz 한 창
ros2 launch echo_trash_mission echo_trash.launch.py setup:=false                    # 장면 다시 안 만들고 지금 Play 상태에서
ros2 launch echo_trash_mission echo_trash.launch.py vision_model:=v3_yolo11n vision_conf:=0.6
```

## 3. 런치 인자 전체

| 인자 | 기본 | 설명 |
|:---|:---|:---|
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
| `bag_offset` | | `"문:dx,dy;…"` 구역 중심에서 옮김 (±구역 안) |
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
| `isaac_port` | 8226 | Isaac 코드 소켓 |

## 4. 파트별로 끊어서 띄우기 (디버깅)

| 하고 싶은 것 | 방법 |
|:---|:---|
| 맵만 보기 | Isaac `File → Open` → `assets/scenes/changro_map/changro_map.usd` |
| 맵 + 로봇 | `python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/setup_scene.py` |
| + 봉투 | `python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/nav_spawn_bag.py` → Isaac 에서 Play |
| Nav2 만 | `ros2 launch navigation/nav2_dual.launch.py rviz:=combined` |
| 인식만 | `~/venvs/yolo/bin/python -m echo_trash_perception.nodes.perception_node --ros-args -p model:=prod` |
| 어댑터만 | `python3 src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py` |
| 미션만 | `python3 src/echo_trash_mission/echo_trash_mission/mission_runner.py --detect truth --doors 3` |
| 엘리베이터만 | 위 미션에 `--elevator-only` |
| 예비 실행기 | `python3 isaac_sim/nav2_test/run_full_scenario.py` (Nav2 기동 실패 시 자동 재시도 포함, 옵션은 파일 상단 참고) |

## 5. 정상 동작 확인 포인트
- 런치 로그에 `scene ready` → `Isaac 촬영 화면 준비` → Nav2 활성 → 미션 출동 로그
- `ros2 topic hz /arm_robot/scan /tray_robot/scan /clock` 이 모두 나옴
- rqt 창에 손목 영상 + 봉투 마스크(초록 `trash_bag`)
- `ros2 topic echo /tray_robot/bin_weight` 가 적재마다 약 2.5 kg(또는 `bag_kg`)씩 증가
- B1 에서 바구니가 기울어 `Bin_General`(초록 통)으로 봉투가 떨어진 뒤 2층 시작 자리로 복귀

문제가 있으면: [09_TROUBLESHOOTING.md](09_TROUBLESHOOTING.md)
