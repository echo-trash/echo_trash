# changro_last_world — 복도 수거 미션(jhk) + changro 점군 파지 통합

jhk 브랜치(`fc7fb21`, Nav2 2대 수거 · 엘리베이터 · B1 덤프 배출) 위에 **파지·적재 단계만 changro 손목 뎁스카메라 점군 파지로 바꾼** 실행 환경.

```
엘리베이터 2층 대기 → 문 3 → 2 → 1 : (Nav2 일렬 정차) → 점군 파지 → Tray 바구니 적재 → 팔 접기
→ 시작 자리 복귀 (Tray 앞장) → 호출 버튼(팔) → Tray·Arm 탑승 → 카 버튼 → B1 → 큰 쓰레기통에 바구니 기울여 투하 → 2층
```

## 준비 (한 번)
- **원격 Isaac Sim 5.1** (예: 10.10.0.1): VS Code 확장 코드 소켓 8226, ROS2 브리지 켬. 이 브랜치를 원격에도 받아 둠
  ```bash
  # 원격 PC 에서 (또는 원격 소켓으로 실행)
  git -C ~/echo_trash fetch origin changro_last_world
  git -C ~/echo_trash worktree add --detach ~/echo_trash_jhk_pc origin/changro_last_world
  ```
  다른 경로면 로컬에서 `export ECHO_REMOTE_ROOT=<원격 저장소 경로>`
- **로컬**: ROS 2 Jazzy + Nav2, 원격 Isaac 과 같은 `ROS_DOMAIN_ID` (기본 123, 다르면 `export ROS_DOMAIN_ID=..`)

## 실행 (로컬, 저장소 루트)
```bash
pkill -f isaac_proxy.py                         # 예전 중계기 정리 (없으면 무시)
./changro_integration/run_pc_mission.sh         # 장면 새로 만들기부터 끝까지 한 번에
```
| 옵션 | 뜻 |
|---|---|
| `--skip-setup` | 지금 장면(재생 중) 그대로 |
| `--doors 1` / `--doors 1 2` | 그 문만 (순서는 큰 번호부터 자동) |
| `--no-elevator` | 수거·복귀까지만 |
| `--elevator-only` | 수거 없이 엘리베이터 → B1 투하만 (로봇이 2층 시작 자리에 있을 때) |

화면: `python3 changro_integration/isaac_live_view.py --host 10.10.0.1` → Firefox http://127.0.0.1:8765

## 구성 (`changro_integration/`)
| 파일 | 하는 일 |
|---|---|
| `run_pc_mission.sh` | 중계기 켜고 `ECHO_PICK=pointcloud` 로 jhk `run_full_scenario.py` 실행 (엘리베이터 기본 포함) |
| `isaac_proxy.py` | jhk 코드의 127.0.0.1:8227 → 원격 Isaac 중계. 로컬 경로를 원격 경로로 바꿔 전송, 장면 생성 때 엘리베이터 2층·봉투 설정 자동 적용, `nav_bag_target.json` 로컬 복사 |
| `pc_pick.py` | 문 앞 파지 단계: 1축 봉투 방향 관측 → 대기·좌·우 점군 → 표면 분석 → 벽·문·장애물 회피 IK(후보 최대 3개) → 파지·들기 → 1축 회전 적재 → 팔 접기 → 바퀴 브레이크 해제. 상태는 `builtins._m13_state` (jhk 형식) |
| `closed_loop_grasp/` | changro 점군 파지 패키지 (`wrist_surface_grasp.grasp_place`, `isaac_adapter`) |
| `bags_like_test.py` | 봉투 3개 = 점군 시험 봉투 설정 (균일 스케일 0.216×0.216×0.36 m, 2.5 kg, 유연 접촉 강성 5000 N/m) |
| `make_bags_soft.py` | 봉투 유연 접촉 재질만 |
| `elevator_start_upper.py` | 엘리베이터 카를 처음부터 2층에 (Stop 상태에서) |
| `isaac_exec.py`, `isaac_live_view.py` | 원격 코드 실행 도구, 브라우저 화면 보기 |
| `README_point_cloud_grasp.html` | 점군 파지 원리 설명 (비전공자용) |

`isaac_sim/nav2_test/mission_runner.py` 변경 (jhk 파일, 이 브랜치에서만):
- `ECHO_PICK=pointcloud` 면 파지 단계를 `pc_pick.py` 로 (시간 한도 240 → 900 s)
- 엘리베이터 버튼: 팔은 눌렀는데 엘리베이터가 눌림을 못 받으면 같은 명령(`call` / `go`)을 직접 넣음

## 참고 / 한계
- 봉투 영역은 Isaac 시맨틱 분할(시뮬 정답) 사용 — YOLO 아님. 실제 로봇은 마스크를 YOLO 분할로 바꾸고 경계·배경 제거 보완 필요
- 차체 재배치(팔이 안 닿을 때 AMR 이동) 요청은 아직 안 보냄
- 엘리베이터 호출 버튼이 물리적으로 4 mm 안 들어가는 원인은 미확정 (보완 명령으로 진행)
