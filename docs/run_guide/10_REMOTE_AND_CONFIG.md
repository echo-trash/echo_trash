# 10. 원격 PC 에서 돌리기 · 환경값 바꾸기

포트·IP·경로가 바뀌어도 **`scripts/echo_env.local.sh` 한 파일만 고치면** 되도록 맞춰 두었습니다.
이 문서는 (1) 어떤 값을 어디서 바꾸는지, (2) Isaac 이 다른 PC(원격 GPU PC)에 있을 때 어떻게 구성하는지를 정리합니다.

## 1. 바뀔 수 있는 값과 바꾸는 곳

| 바뀌는 것 | 바꾸는 곳 | 같이 맞춰야 하는 것 |
|:---|:---|:---|
| Isaac 코드 소켓 **포트** | `echo_env.local.sh` 의 `ECHO_ISAAC_PORT` | Isaac `Window → Extensions → isaacsim.code_editor.vscode` 설정의 포트 |
| Isaac 코드 소켓 **주소** | `ECHO_ISAAC_HOST` | 아래 2번의 제약 확인 |
| ROS 도메인 | `ROS_DOMAIN_ID` | Isaac 터미널과 모든 ROS 터미널, 같이 쓰는 PC 전부 |
| 유선 대역 | `ECHO_SUBNET` (예 `10.10.0.`, 집 공유기면 `192.168.0.`) | 여러 PC 가 같은 대역 |
| Isaac 설치 경로 | `ISAAC_PATH` | — |
| 저장소 경로 | `ECHO_TRASH_ROOT` | Isaac 을 켜기 **전에** source 해야 Isaac 안 스크립트가 봄 |
| 인식 파이썬 | `ECHO_YOLO_PY` | — |

한 번만 바꿔 실행하고 싶으면 파일 대신 명령 앞에 붙여도 됩니다:
```bash
ECHO_ISAAC_PORT=8230 ros2 launch echo_trash_mission echo_trash.launch.py
ros2 launch echo_trash_mission echo_trash.launch.py isaac_port:=8230 isaac_host:=127.0.0.1
```

코드에서 이 값을 읽는 곳 (기본값은 그대로라 예전 실행 방식도 그대로 동작):
- `navigation/go_to_bag.py` → `ISAAC_HOST`, `ISAAC_PORT` (미션·어댑터가 import, ROS 파라미터 `isaac_host`/`isaac_port` 기본값)
- `isaac_sim/nav2_test/run_full_scenario.py` (scene_prepare 가 사용), `arm_load_monitor.py`
- `src/echo_trash_mission/launch/echo_trash.launch.py` → 인자 `isaac_host`, `isaac_port` → 모든 하위 프로세스에 `ECHO_ISAAC_HOST`/`ECHO_ISAAC_PORT`
- `isaac_sim/send_isaac.py`, `scripts/isaac_exec.py` (`ISAAC_HOST/PORT` 가 있으면 그것 우선)

## 2. ⚠ 중요한 제약: ROS 스택은 Isaac 과 같은 PC 에서

main 의 런치·미션·어댑터는 Isaac 에 코드를 보낼 때 **스크립트 내용이 아니라 "파일 경로"를 보내고** (`exec(open(<경로>))`),
봉투 목표(`assets/robot/mobile_manipulator/test_results/nav_bag_target.json`)나 손목 프레임(`.npz`) 같은 데이터를 **파일로 주고받습니다.**
그래서 `ECHO_ISAAC_HOST` 를 다른 PC 로 바꿔 ROS 스택만 노트북에서 돌리면 소켓은 연결돼도 Isaac 이 그 경로의 파일을 못 찾거나, 서로 다른 파일을 보게 됩니다.

→ **런치(`echo_trash.launch.py`)·미션·어댑터·인지 노드는 Isaac 이 도는 PC 에서 실행하세요.** 노트북은 접속·화면 확인용으로 씁니다.
(같은 절대경로로 저장소를 공유 마운트하면 될 수도 있지만 검증하지 않았으므로 권장하지 않습니다.)

## 3. 권장 구성: 원격 GPU PC 에 SSH 로 들어가서 전부 거기서

```text
[내 노트북] ──SSH──▶ [GPU PC: Isaac Sim + ROS 스택 전부, ECHO_ISAAC_HOST=127.0.0.1]
     └─(선택) 같은 ROS_DOMAIN_ID 로 RViz / rqt 만 띄워 구경
```

### 3-1. GPU PC 준비 (한 번)
```bash
ssh <user>@<gpu-pc>
git clone <저장소 URL> ~/echo_trash && cd ~/echo_trash
cp scripts/echo_env.example.sh scripts/echo_env.local.sh && nano scripts/echo_env.local.sh
#   ECHO_ISAAC_HOST=127.0.0.1  (같은 PC)
#   ECHO_ISAAC_PORT=<그 PC 에서 쓸 포트>
#   ROS_DOMAIN_ID=<팀/개인 도메인>,  ISAAC_PATH, ECHO_TRASH_ROOT=그 PC 경로
source scripts/echo_env.sh && source /opt/ros/jazzy/setup.bash && colcon build --symlink-install
```
그 다음 venv 는 [00_ENV_SETUP.md](00_ENV_SETUP.md) 4번.

### 3-2. 실행 (SSH 창 여러 개, 또는 `tmux`)
```bash
# 창 1 — Isaac (SSH 로 실행해도 GPU PC 모니터에 창이 뜸: isaac_sim_env.sh 가 DISPLAY 를 :1/:0 으로 자동 연결)
cd ~/echo_trash && source scripts/echo_env.sh
source scripts/isaac_sim_env.sh "$ROS_DOMAIN_ID" "$ECHO_SUBNET"
isaac_gui
#   → GPU PC 화면(또는 원격 데스크톱)에서 isaacsim.code_editor.vscode 익스텐션 켜기

# 창 2 — ROS 스택
cd ~/echo_trash && source scripts/echo_env.sh && source /opt/ros/jazzy/setup.bash && source install/setup.bash
python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" status    # ✅ 응답
ros2 launch echo_trash_mission echo_trash.launch.py
```
Isaac 화면을 직접 볼 수 없으면 원격 데스크톱(예: NoMachine, VNC)을 쓰거나, 아래처럼 노트북에서 RViz 로 봅니다.
SSH 가 끊겨도 계속 돌게 하려면 `tmux new -s echo` 안에서 실행하세요.

### 3-3. 노트북에서 화면만 보기 (선택)
노트북과 GPU PC 가 같은 네트워크(같은 대역)일 때:
```bash
cd ~/echo_trash && source scripts/echo_env.sh            # 노트북의 echo_env.local.sh 도 ROS_DOMAIN_ID·ECHO_SUBNET 을 GPU PC 와 같게
source /opt/ros/jazzy/setup.bash
source scripts/ros_net_env.sh "$ROS_DOMAIN_ID" "$ECHO_SUBNET"   # FastDDS 를 유선 대역에 고정 (Wi-Fi 로 새지 않게)
rviz2 -d navigation/nav2_dual.rviz
ros2 run rqt_image_view rqt_image_view /echo_trash/yolo/image_annotated
```
토픽이 안 보이면: 두 PC 의 `ROS_DOMAIN_ID` 일치 → `ros_net_env.sh` 적용 여부 → 방화벽(UDP) 순서로 확인.

### 3-4. 노트북에서 Isaac 에 스크립트 하나만 보내기 (선택)
`isaac_exec.py` 의 `run -c "<코드>"` 처럼 **코드 문자열**을 보내는 방식은 경로와 무관하므로 원격에서도 됩니다:
```bash
python3 scripts/isaac_exec.py --host <gpu-pc IP> --port "$ECHO_ISAAC_PORT" status
python3 scripts/isaac_exec.py --host <gpu-pc IP> --port "$ECHO_ISAAC_PORT" run -c "print(1+1)"
```
`send_isaac.py <파일>` 은 경로를 보내므로 GPU PC 에도 같은 경로에 같은 파일이 있어야 합니다.
포트가 방화벽에 막혀 있으면 SSH 터널: `ssh -L 8226:127.0.0.1:<gpu 포트> <user>@<gpu-pc>` 후 `--host 127.0.0.1 --port 8226`.

## 4. 새 PC 로 옮길 때 체크리스트
- [ ] `scripts/echo_env.local.sh` 새로 만들고 경로·포트·도메인 수정 (git 에 안 올라가므로 PC 마다 따로)
- [ ] `source scripts/echo_env.sh` 출력값 확인
- [ ] 저장소 루트에서 `colcon build --symlink-install`
- [ ] Isaac 익스텐션 포트 = `ECHO_ISAAC_PORT`
- [ ] `python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" status`
- [ ] Isaac 터미널·ROS 터미널 `ROS_DOMAIN_ID` 같음
- [ ] 런치·미션·어댑터·인지 노드는 Isaac 과 같은 PC 에서
