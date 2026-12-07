# 09. 미션 (FSM) 테스트

## A. Isaac 없이 — 미션 두뇌만 (노트북에서)
```bash
python3 src/echo_trash_mission/echo_trash_mission/tools/test_mission_fsm.py --out-dir captures/mission_test
```
가짜 응답으로 시나리오를 돌림: 호출 큐 병합, 한 구역 다중 봉투 재스캔, 재배치(REPOSITION), 만재 → 집하장 배출, 봉투 미감지 → 대면 수거 전환.
✅ `captures/mission_test/` 에 FSM 타임라인 그림 + JSON + MD (기본 `--out-dir` 은 `docs/evidence/mission` — 저장소 자료 덮어씀)

## B. 미션을 짧게 (Isaac 필요) — 런치 인자로 범위 줄이기
| 하고 싶은 것 | 명령 |
|:---|:---|
| 문 하나, 엘리베이터 없이 | `ros2 launch echo_trash_mission echo_trash.launch.py doors:="3" elevator:=false` |
| 문 하나 + B1 배출까지 | `ros2 launch echo_trash_mission echo_trash.launch.py doors:="3"` |
| 인식 대신 정답 위치 | `... vision_model:=truth` |
| 호출 버튼으로만 출동 | `... ui:=true` |
| 장면 이미 떠 있음 (다시 열지 않기) | `... setup:=false` |
| 다른 Isaac 포트/주소 | `... isaac_host:=<IP> isaac_port:=<포트>` |

인자 전체: `ros2 launch echo_trash_mission echo_trash.launch.py --show-args`

## C. 노드를 하나씩 띄워 미션만 따로 (어디서 멈추는지 보기)
런치가 하는 일을 손으로 나눈 것 — 각각 다른 🅡 창:
```bash
python3 isaac_sim/nav2_test/scene_prepare.py --pick vision_pick --detect yolo         # 1 장면
ros2 launch echo_trash_navigation nav2_dual.launch.py                                             # 2 Nav2 ×2
"$ECHO_YOLO_PY" src/echo_trash_perception/echo_trash_perception/nodes/perception_node.py --ros-args -p model:=prod   # 3 인식
ECHO_DETECT=yolo ECHO_PICK=vision_pick ECHO_VP_MODEL=prod \
  python3 src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py     # 4 어댑터
python3 src/echo_trash_mission/echo_trash_mission/mission_runner.py --detect yolo --doors 3 2 1   # 5 미션
```
`mission_runner.py` 옵션 (`--doors` 는 **맨 끝**에 — 뒤의 숫자를 모두 문 번호로 읽음):
| 옵션 | 뜻 |
|:---|:---|
| `--detect yolo` / `truth` | 인식 사용 / 정답 위치 |
| `--no-elevator` | 2층 수거만 |
| `--elevator-only` | 수거 없이 엘리베이터 왕복만 ([04](04_ELEVATOR.md) C) |
| `--elev-from N` | 엘리베이터 순서표 N 단계부터 |
| `--resume-dump` | B1 쓰레기통 앞에서 배출부터 이어서 |
| `--dump-continue` | 못 넣은 봉투가 있어도 2층으로 |
| `--wait-calls` | `/echo_trash/call_room` 호출 대기 모드 |

미션 상태 보기: 미션 터미널 로그 + Isaac 콘솔의 `[ElevRobot]` 로그.

## 관련 파일
`src/echo_trash_mission/{launch/echo_trash.launch.py, echo_trash_mission/mission_runner.py, echo_trash_mission/tools/test_mission_fsm.py}`
