# 09. 트러블슈팅

| 증상 | 원인 / 확인 | 해결 |
|:---|:---|:---|
| 런치가 `장면 준비 실패` 로 바로 끝남 | Isaac 코드 소켓 연결 안 됨 | Isaac 을 `isaac`/`isaac_gui` 로 켰는지 (자동으로 익스텐션을 켬 — 다른 방법으로 켰으면 `Window → Extensions` 에서 `isaacsim.code_editor.vscode` 켜기), `python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" status` 확인. Isaac 을 켠 터미널과 이 터미널의 `ECHO_ISAAC_PORT` 가 같은지 (10) |
| 토픽이 하나도 안 보임 | Isaac 과 ROS 터미널의 `ROS_DOMAIN_ID` 다름 | 모든 터미널에서 `source scripts/echo_env.sh` 후 `echo $ROS_DOMAIN_ID` 비교. Isaac 은 `isaac_sim_env.sh "$ROS_DOMAIN_ID"` 로 켰는지 |
| Isaac 터미널에서 `ros2` 가 막힘 | 의도된 가드 (Python 3.11 ↔ 3.12 충돌 방지) | ROS 명령은 다른 터미널에서 |
| `ImportError: common_interfaces` | 빌드/source 안 함 | 저장소 루트에서 `colcon build --symlink-install && source install/setup.bash` |
| `⚠ 인지 venv 파이썬 없음` | `$ECHO_YOLO_PY` 경로에 파이썬 없음 | 00 의 4번대로 만들거나 `echo_env.local.sh` 의 `ECHO_YOLO_PY` 수정. 급하면 `vision_model:=truth` |
| 인지 노드가 모델을 못 찾음 | 별칭의 파일이 없음 (`legacy_v9`, `v1_*` 등은 git 에 없음) | `prod`/`v3_*`/`v2_*` 사용, 또는 파일을 registry 경로에 둠 (05) |
| Nav2 목표가 전부 실패 | 이전 실행의 Nav2 노드가 남아 이름이 겹침 | 남은 `ros2 launch` 프로세스 종료 후 재실행 (scene_prepare 가 검사함). `ros2 node list` 로 확인 |
| Nav2 가 활성화 안 됨 | Play 직후 Tray TF 가 늦음 | 미션이 25 s 후 RESET→STARTUP 자동 복구. 계속 안 되면 `nav2_log:=info` 로 원인 확인 |
| AMCL 위치가 안 잡힘 / `/arm_robot/scan` 없음 | 예전 데모 스크립트의 Play 구독이 라이다 그래프를 끔 | `setup:=true` 로 장면을 새로 열면 `setup_scene.py` 가 남은 구독을 정리함. Isaac 재시작도 방법 |
| Tray 가 Nav2 와 따로 움직이며 싸움 | `tray_follower.py` 를 같이 켬 | 끄기 (Tray 는 Nav2 가 몲) |
| 문 3 에서 파지 실패: `Annotator rgb is not attached` | 이전 장면의 손목 카메라 캐시 | `setup:=true` 로 장면 재생성 (setup_scene 이 `_clg` 캐시 정리) |
| 문 근처에서 차체가 혼자 밀림 | 문짝이 강체이거나 바닥이 상자 충돌 | main 맵은 이미 해결(문 kinematic, 무한 평면 바닥). 맵을 다른 원본에서 다시 뽑았다면 `fix_doors_kinematic.py` 실행 (01) |
| 엘리베이터 문 앞이 막힘 / 문이 반만 열림 | 복도 메시의 옛 "그림 엘리베이터" 벽, 문짝↔벽 충돌 | main 맵은 해결됨. 맵을 새로 만들었다면 `add_elevator.py` (01) |
| Play 순간 카·B1 문이 위로 튐 | 2층 무한 평면이 평면 아래 강체를 밀어냄 | 평면 ↔ 그 강체 FilteredPairs 확인 (`add_elevator.py`) |
| 엘리베이터 대기에서 시간 초과(120 s) | Arm 라이다로 문 열림을 못 봄, 또는 버튼이 4 mm 안 눌림 | Isaac 에서 `print(builtins._elev_state)`, `builtins._elev_press` 확인. 단계별 재개 `--elev-from N` |
| B1 배출에서 `[ADMIN_ALERT] /echo_trash/unload_tray 서비스가 안 보임` | Isaac 안 `elevator_robot` ROS 서비스가 안 뜸 | 엘리베이터 스크립트 로드 로그 확인, `ros2 service list | grep unload` |
| 가벽 벽화 경계 밝기가 어긋남 | 벽 색·천장 조명을 바꿈 | `render_corridor_photo.py` 로 사진 재촬영 후 `PHOTO_K`·`CALIB` 갱신 (01) |
| 인식이 벽·상자를 봉투로 오인 | v2 이하 모델 | `prod`(v3 RF-DETR) 또는 `v3_*` 사용, `vision_conf` 상향 |
| 저장소를 `~/echo_trash` 가 아닌 곳에 둠 → Isaac 스크립트가 루트를 못 찾음 | `setup_scene.py` 의 루트 탐색 실패 | Isaac 을 켜기 전에 `source scripts/echo_env.sh` (저장소 경로를 자동으로 `ECHO_TRASH_ROOT` 에 넣음), 또는 `export ECHO_TRASH_ROOT=<저장소 경로>` |
| `ECHO_ISAAC_HOST` 를 다른 PC 로 바꿨더니 장면 스크립트가 `FileNotFoundError` | Isaac 에 파일 '경로'를 보내는 구조라 그 PC 에 같은 경로의 파일이 없음 | 런치·미션·어댑터를 Isaac 과 같은 PC 에서 실행 (10 의 2·3번) |
| 어댑터를 손으로 띄웠더니 모델을 못 찾음 | 어댑터 기본 모델이 `v9`(git 에 없음) | `ECHO_VP_MODEL=prod` 를 붙여 실행 (08 STEP 2-B ④) — 런치로 띄우면 자동 |
| 복도 바닥·문 색이 이상함(텍스처 없음) | 맵의 텍스처 경로가 저장소 밖을 가리킴 (예전 맵) | 이 브랜치 맵은 `../corridor_wo_roof/model/` 로 수정됨. Isaac 콘솔에 `Could not open asset` 이 나오면 경로 확인 |
| 라이다(`/arm_robot/scan`)가 아예 없음, Nav2 안 뜸 | 라이다 USD 를 NVIDIA 에셋 서버에서 못 받음 (오프라인) | 인터넷 연결 후 장면 다시 열기, 또는 Isaac 로컬 에셋 팩 설정 |

더 자세한 원인 분석: `docs/troubleshooting/`, `assets/robot/mobile_manipulator/WORKLOG.md` (번호별 기록).
