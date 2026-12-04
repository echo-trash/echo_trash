# 모듈별 테스트 모음 (main 최종본 기준, 다른 PC 에서도 그대로)

"전체 시나리오 말고 **이것만** 해 보고 싶다" 할 때 보는 문서입니다. 모든 명령은 main 에 있는 코드만 씁니다.
환경 설치·설정 파일(`scripts/echo_env.local.sh`)은 [`docs/run_guide/00_ENV_SETUP.md`](../run_guide/00_ENV_SETUP.md) 를 먼저 끝내 두세요.

> 📁 문서의 `~/echo_trash` 는 **저장소(ZIP 을 압축 푼) 폴더**입니다. 이름이 다르면(예: `~/Downloads/echo_trash-main`) 그 경로로 바꿔서 치세요.

## 하고 싶은 것 → 문서

| 하고 싶은 것 | Isaac 필요? | 문서 |
|:---|:---:|:---|
| 팔만 움직여 보기 (관절·IK·그리퍼, 세우기/접기, 내려다보기 자세) | ○ / 일부 ✕ | [01_ARM.md](01_ARM.md) |
| 주행만 (키보드·cmd_vel, Nav2 목표, 두 대 같이) | ○ | [02_DRIVE.md](02_DRIVE.md) |
| 호출 UI 만 (101~103호 버튼) | ✕ | [03_UI.md](03_UI.md) |
| 엘리베이터 (카만 오르내리기 / 팔로 버튼 누르기 / 타고 B1 다녀오기) | ○ | [04_ELEVATOR.md](04_ELEVATOR.md) |
| 인식만 (봉투 마스크·3D 위치) | ○ / ✕ | [05_PERCEPTION.md](05_PERCEPTION.md) |
| 파지만 (봉투 하나 집어 Tray 에 싣기) | ○ / ✕ | [06_GRASP.md](06_GRASP.md) |
| Tray 무게 센서·만재, B1 덤프 배출 | ○ | [07_TRAY.md](07_TRAY.md) |
| 센서(라이다·카메라·TF) 확인 | ○ | [08_SENSORS.md](08_SENSORS.md) |
| 미션 두뇌(FSM)만 / 미션을 짧게 | ✕ / ○ | [09_MISSION.md](09_MISSION.md) |

**Isaac 필요 ✕** 인 테스트는 노트북(ROS 2 + 파이썬)만 있으면 됩니다.

## 공통 준비

### 터미널 기호
| 기호 | 터미널 | 여는 법 |
|:---|:---|:---|
| 🅘 | Isaac 터미널 (Python 3.11, `ros2` 금지) | `cd ~/echo_trash && source scripts/echo_env.sh && source scripts/isaac_sim_env.sh "$ROS_DOMAIN_ID" "$ECHO_SUBNET"` |
| 🅡 | ROS 터미널 (여러 개 열어도 됨) | `cd ~/echo_trash && source scripts/echo_env.sh && source /opt/ros/jazzy/setup.bash && source install/setup.bash` |

### Isaac 을 쓰는 테스트는 두 종류
1. **단독 시험 스크립트** (`isaac_python <파일>`): 스크립트가 Isaac 을 직접 켜고 작은 시험 장면을 만들어 검사 후 종료. 결과는 `assets/robot/mobile_manipulator/test_results/*.json`.
   → 이미 켜 둔 Isaac GUI 가 있으면 닫고 실행하세요 (GPU·ROS 토픽이 겹침).
2. **복도 장면에서 시험**: Isaac GUI 를 켜 두고(🅘 `isaac_gui` — 코드 소켓 익스텐션 자동), 아래 "베이스 장면"을 띄운 뒤 시험.

### 베이스 장면 띄우기 (복도 + 로봇 2대 + 봉투 + Play)
🅡
```bash
python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" status          # ✅ 응답
python3 isaac_sim/nav2_test/scene_prepare.py --pick vision_pick --detect yolo                     # 손목 카메라까지
#  (인식 안 쓸 거면) python3 isaac_sim/nav2_test/scene_prepare.py --pick vision_pick --detect truth
```
✅ Isaac 에 복도·Arm·Tray·봉투 3개, 시간이 흐름(Play). `ros2 topic hz /clock` 이 나옴.

장면을 처음 상태로 되돌리기: 위 명령을 다시 실행 (맵을 새로 엶).

### Isaac 안에 파이썬 한 줄 보내기
```bash
python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" run -c "<파이썬 코드>"
python3 isaac_sim/send_isaac.py <파일.py>          # 파일을 Isaac 안에서 실행
```
이하 문서에서는 짧게 쓰려고 별칭을 씁니다 (🅡 에서 한 번):
```bash
isx() { python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" run -c "$1"; }
```

### 주행 목표 도우미
`python3 scripts/nav_goal_cmd.py --list` — 이름 붙은 지점(시작 자리, 버튼 앞, 문 앞 …)을 Nav2 map 좌표로 바꿔 `ros2 action send_goal` 명령을 만들어 줌 (`--send` 면 바로 전송).
