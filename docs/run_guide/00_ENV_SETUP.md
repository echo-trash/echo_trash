# 00. 환경 구성

본 프로젝트는 **Isaac Sim 5.1 (시뮬레이터, Python 3.11 + 내장 ROS 2 Jazzy 브리지)** 과 **외부 ROS 2 Jazzy 스택(Nav2·미션·조작·인지·UI, Python 3.12)** 이
같은 `ROS_DOMAIN_ID`로 **표준 ROS 2 토픽·서비스·TF2만으로 통신**하는 구조입니다 (`isaac_sim/run_echo_trash_sim.py` + `backend:=ros2`, TCP `8226` 소켓은 레거시 하위호환용).

## 1. 필요한 것

| 항목 | 버전 / 비고 |
|:---|:---|
| OS | Ubuntu 24.04 (ROS 2 Jazzy 기준) |
| GPU | NVIDIA RTX (팀 실측 PC: RTX 5080). Isaac Sim 요구 드라이버 이상 |
| Isaac Sim | **5.1** (`~/isaacsim`, `~/isaac-sim`, `/isaac-sim` 중 하나에 설치하면 자동 인식. 다른 곳이면 `export ISAAC_PATH=<경로>`) |
| ROS 2 | **Jazzy** (`/opt/ros/jazzy`) + `nav2_bringup`, `navigation2`, `rqt_image_view`, `cv_bridge` |
| Python 패키지(ROS 쪽) | `numpy`, `scipy`, `opencv-python`(또는 `python3-opencv`), `pyyaml` |
| 인식용 venv | `~/venvs/yolo` (아래 4번) — `torch`, `ultralytics`, `rfdetr` |
| 인터넷 (첫 실행) | 로봇의 2D 라이다(`RPLIDAR S2E`)와 바닥 그리드 텍스처는 Isaac 이 NVIDIA 에셋 서버(`omniverse-content-production.s3...`)에서 받음. 오프라인이면 라이다가 안 생겨 Nav2 가 못 뜸 |

```bash
sudo apt install ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-rqt-image-view ros-jazzy-cv-bridge \
                 python3-scipy python3-opencv python3-yaml
```

## 2. 저장소 받기 + 빌드

```bash
git clone <echo_trash 저장소 URL> ~/echo_trash
cd ~/echo_trash
git checkout main

source /opt/ros/jazzy/setup.bash
colcon build --symlink-install        # ⚠ 반드시 저장소 최상위에서. src/ 안에서 하면 build/install/log 가 꼬임
source install/setup.bash
```

빌드되는 패키지 (7종): `common_interfaces`(srv/action 정의), `echo_trash_mission`, `echo_trash_navigation`,
`echo_trash_perception`, `echo_trash_manipulation`, `echo_trash_ui`, `echo_trash_tools`.
`common_interfaces` 는 C++ 인터페이스 패키지라 빌드 없이는 미션·조작 노드가 `DetectTrash`, `PickTrash`, `PressButton` 을 못 찾습니다.
> **venv 빌드 주의**: `colcon build` 시점에 활성화된 Python 경로가 `install/*/lib/*/*` 스크립트 shebang에 기록됩니다. `perception_node`를 `ros2 run`으로 실행할 PC라면 `torch`·`ultralytics`/`rfdetr`가 설치된 venv를 켠 상태에서 빌드하세요.

## 2-1. 내 PC 값 정하기 (포트·IP·경로는 여기 한 곳에서만)

PC 마다 달라지는 값(Isaac 설치 경로, 저장소 경로, 소켓 포트, ROS_DOMAIN_ID, 인식 venv)은 **`scripts/echo_env.local.sh` 한 파일**에 둡니다.
문서의 모든 명령은 이 값을 변수(`$ECHO_ISAAC_PORT` 등)로 씁니다 — 포트가 바뀌어도 이 파일만 고치면 됩니다.

```bash
cp scripts/echo_env.example.sh scripts/echo_env.local.sh   # git 에 안 올라감 (.gitignore)
nano scripts/echo_env.local.sh                             # ISAAC_PATH, ECHO_TRASH_ROOT, ECHO_ISAAC_PORT, ROS_DOMAIN_ID ... 수정
source scripts/echo_env.sh                                 # 확인: 읽은 값이 출력됨
```

| 변수 | 기본 | 누가 씀 |
|:---|:---|:---|
| `ISAAC_PATH` | `~/isaacsim` | `isaac_sim_env.sh` (Isaac 실행) |
| `ECHO_TRASH_ROOT` | 저장소 폴더 (자동) | Isaac 안 `setup_scene.py` 등 (저장소 루트 찾기) |
| `ECHO_ISAAC_HOST` | `127.0.0.1` | 런치·미션·어댑터·`send_isaac.py`·`isaac_exec.py` |
| `ECHO_ISAAC_PORT` | `8226` | 위와 같음 + `isaac_gui` 가 이 포트로 익스텐션을 켬 |
| `ROS_DOMAIN_ID` | `87` | 모든 ROS 노드 + Isaac ROS 브리지 |
| `ECHO_SUBNET` | `10.10.0.` | 여러 PC 를 유선으로 묶을 때 FastDDS 인터페이스 |
| `ECHO_YOLO_PY` | `~/venvs/yolo/bin/python` | 런치가 인지 노드를 띄울 파이썬 |

원격 PC 에서 돌리는 구성은 [10_REMOTE_AND_CONFIG.md](10_REMOTE_AND_CONFIG.md).

## 3. Isaac Sim 실행 (표준 Standalone 런처 — Python 3.11 경로 자동 격리)

```bash
cd ~/echo_trash
source scripts/echo_env.sh
source scripts/ros_net_env.sh          # 멀티 PC 유선 스위치망일 때 (단일 PC는 생략 가능)
~/isaacsim/python.sh isaac_sim/run_echo_trash_sim.py
```
> `run_echo_trash_sim.py`가 시스템 ROS Python 3.12 경로를 자동 제거하고 Isaac Sim 내장 Python 3.11 ROS 2 Jazzy 브리지만 격리 로드합니다. (기존 TCP `8226` GUI 방식은 `source scripts/isaac_sim_env.sh && isaac_gui`)

`isaac_sim_env.sh` 가 하는 일:
- 시스템 ROS(Python 3.12) 경로를 지우고 Isaac 내장 ROS 2 브리지(`exts/isaacsim.ros2.bridge/jazzy/lib`)를 씀
- `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`, `ROS_DOMAIN_ID` 설정
- 유선 `10.10.0.x` IP 가 있으면 FastDDS 를 그 인터페이스에 묶음 (없으면 경고만 하고 기본 설정 — 한 PC 에서 다 돌릴 땐 무시해도 됨)
- 이 창에서 `ros2` 를 치면 일부러 막음 → ROS 명령은 **다른 터미널**에서

### Isaac 코드 소켓 (자동)

`isaac` / `isaac_gui` 가 **`isaacsim.code_editor.vscode` 를 자동으로 켜고** 실행합니다 (포트 = `ECHO_ISAAC_PORT`, 기본 8226). 따로 켤 필요 없음.
런치·미션·`send_isaac.py` 가 전부 이 소켓으로 Isaac 안에 코드를 보냅니다.
포트를 바꾸려면 `echo_env.local.sh` 의 `ECHO_ISAAC_PORT` 만 바꾸고 Isaac 을 다시 켜면 됩니다 (Isaac 을 `isaac`/`isaac_gui` 가 아닌 방법으로 켰다면 `Window → Extensions` 에서 직접 켜기).

확인:
```bash
source scripts/echo_env.sh
python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" status
python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" run -c "print('hello isaac')"
# 파일 실행: python3 isaac_sim/send_isaac.py <script.py>   (ECHO_ISAAC_HOST / ECHO_ISAAC_PORT 를 자동으로 씀)
```

## 4. 인식용 가상환경 `~/venvs/yolo`

인지 노드(`perception_node.py`)는 런치가 **`$ECHO_YOLO_PY`**(기본 `~/venvs/yolo/bin/python`) 로 실행합니다.
rclpy·cv_bridge 를 그대로 쓰려고 **system-site-packages** 로 만듭니다.

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages ~/venvs/yolo
~/venvs/yolo/bin/pip install torch torchvision           # GPU 쓰려면 CUDA 휠 (pytorch.org 안내대로)
~/venvs/yolo/bin/pip install ultralytics rfdetr
~/venvs/yolo/bin/pip install "numpy<2"                   # 시스템 ROS(cv_bridge) 와 맞추기 위해 1.26 유지 (팀 환경 기준)
```

venv 가 없으면 런치가 `⚠ 인지 venv 파이썬 없음` 을 찍고 인지 노드를 건너뜁니다 → 이때는 `vision_model:=truth`(정답 좌표)로만 돌아갑니다.

## 5. ROS 터미널 공통 준비

새 ROS 터미널을 열 때마다:
```bash
cd ~/echo_trash
source scripts/echo_env.sh              # ROS_DOMAIN_ID, ECHO_ISAAC_* 등
source /opt/ros/jazzy/setup.bash
source install/setup.bash
# 여러 PC 를 유선으로 묶어 토픽을 주고받으면 추가로: source scripts/ros_net_env.sh "$ROS_DOMAIN_ID" "$ECHO_SUBNET"
```

## 6. 확인 체크리스트

- [ ] `isaac_gui` 로 Isaac 이 뜬다 (코드 소켓 익스텐션은 자동으로 켜짐)
- [ ] `source scripts/echo_env.sh` 가 내 PC 값(경로·포트·도메인)을 출력한다
- [ ] `python3 scripts/isaac_exec.py --host "$ECHO_ISAAC_HOST" --port "$ECHO_ISAAC_PORT" status` 가 응답한다
- [ ] `ros2 interface show common_interfaces/srv/PickTrash` 가 보인다 (빌드 + source 확인)
- [ ] `"$ECHO_YOLO_PY" -c "import torch, ultralytics, rfdetr, rclpy"` 가 에러 없이 끝난다
- [ ] Isaac 터미널과 ROS 터미널의 `ROS_DOMAIN_ID` 가 같다

다음: [01_MAP_ENVIRONMENT.md](01_MAP_ENVIRONMENT.md)
