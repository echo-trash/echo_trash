# Echo Trash (가제)

NVIDIA Isaac Sim + ROS 2 기반 **아파트 방문 쓰레기 수거 2대 협업 로봇(`Arm AMR` + `Tray AMR`)** 프로젝트입니다.
주민이 호출 버튼(101~103호)을 누르면 두 로봇이 복도를 주행해 봉투를 인식·파지·적재하고, 엘리베이터 버튼을 팔로 눌러 B1 집하장에서 바구니를 기울여 배출한 뒤 돌아옵니다.

- 기준 버전: **Isaac Sim 5.1 · ROS 2 Jazzy (Ubuntu 24.04) · Nav2 · RF-DETR nano**
- 전체 구조: `docs/architecture/01_SYSTEM_ARCHITECTURE.md`
- 자세한 실행 가이드(파트별): [`docs/run_guide/README.md`](docs/run_guide/README.md) · **한 부분만 시험**(팔만 / 주행만 / UI만 / 엘리베이터만 …): [`docs/module_tests/README.md`](docs/module_tests/README.md)

---

## 1. 필요한 것

| 항목 | 내용 |
|---|---|
| OS | Ubuntu 24.04 |
| GPU | NVIDIA RTX (Isaac Sim 5.1 요구 사양) |
| Isaac Sim 5.1 | `~/isaacsim` (또는 `~/isaac-sim`, `/isaac-sim`)에 설치. 다른 경로면 `export ISAAC_PATH=<경로>` — 없으면 아래 1-1 |
| ROS 2 Jazzy | Desktop 설치 (`/opt/ros/jazzy`) — 없으면 아래 1-1 |
| 나머지 | 아래 `scripts/setup_deps.sh` 한 줄이 설치 (Nav2, cv_bridge, rqt, tkinter, 인식용 가상환경, 빌드) |

> 인터넷 없이 실행되도록 정리했습니다: 로봇 LiDAR·바닥 격자 텍스처 등 NVIDIA 에셋은 `assets/third_party/` 에 사본을 두었고, 인식 모델 가중치는 `models/` 에 있습니다 (설치 단계에는 인터넷 필요).

### 1-1. 기본 프로그램 설치 (빈 PC 일 때만 — 이미 있으면 2장으로)

**ROS 2 Jazzy** (공식 문서 `docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html` 순서 그대로)
```bash
# ① UTF-8 언어 설정
sudo apt update && sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8

# ② ROS 2 apt 저장소 등록
sudo apt install -y software-properties-common
sudo add-apt-repository universe
sudo apt update && sudo apt install curl -y
export ROS_APT_SOURCE_VERSION=$(curl -fsSL -o /dev/null -w '%{url_effective}' https://github.com/ros-infrastructure/ros-apt-source/releases/latest | awk -F/ '{print $NF}')
curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb

# ③ 시스템 업데이트 후 ROS 2 Jazzy Desktop 설치 (업데이트를 먼저 해야 의존성 충돌이 안 남)
sudo apt update && sudo apt upgrade -y
sudo apt install -y ros-jazzy-desktop
```

**Isaac Sim 5.1** (공식 문서 `docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_workstation.html`)
1. NVIDIA 그래픽 드라이버 설치 (공식 시험 버전 580.65.06 이상 권장, `nvidia-smi` 로 확인)
2. 다운로드 페이지 `docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html` 에서 **Linux x86_64 zip** 받기
   (`isaac-sim-standalone-5.1.0-linux-x86_64.zip`, 약 수 GB — 에셋 팩은 받지 않아도 됨)
3. `~/isaacsim` 에 압축 풀기
```bash
mkdir ~/isaacsim
cd ~/Downloads
unzip "isaac-sim-standalone-5.1.0-linux-x86_64.zip" -d ~/isaacsim
cd ~/isaacsim
./post_install.sh
./isaac-sim.selector.sh      # 첫 실행 확인용: 'Isaac Sim Full' → START (처음엔 화면이 뜨기까지 5~10분 걸릴 수 있음)
```
첫 실행이 정상으로 뜨면 창을 닫고 2장으로 갑니다 (이후에는 3장의 `isaac` 명령으로 켬).

> 공식 최소 사양: Ubuntu 22.04/24.04, RAM 32 GB, SSD 50 GB, RTX GPU (RT 코어 필요 — A100/H100 불가). 우리 팀은 RTX 5080·5070 (12 GB) 노트북·데스크탑에서 실행했습니다.

## 2. 처음 한 번: 설치 + 빌드

> **git 을 몰라도 됩니다**: GitHub 저장소 페이지에서 초록색 **Code → Download ZIP** 으로 받아 압축을 풀고, 그 폴더에서 터미널을 열어 아래 순서대로 하면 됩니다 (폴더 이름은 그대로 둬도 됨).

> 📁 **새 터미널을 열 때마다 먼저 저장소 폴더로 이동하세요.** 아래 명령들은 `scripts/…`, `src/…` 처럼 이 폴더 기준 경로를 쓰므로, 다른 폴더에서 치면 "파일 없음" 오류가 납니다.
> - 예: `~/Downloads` 에 ZIP 을 풀었다면 `cd ~/Downloads/echo_trash-main` (내가 푼 위치·폴더 이름으로 바꾸기)
> - 또는 파일 탐색기에서 그 폴더를 열고 빈 곳 **오른쪽 클릭 → 터미널에서 열기**
> - 맞는 폴더인지 확인: `ls` 했을 때 `README.md`, `scripts`, `src` 가 보이면 OK

```bash
cd ~/Downloads/echo_trash-main   # ← 저장소(압축 푼) 폴더. 내 경로로 바꾸기
bash scripts/setup_deps.sh       # apt 패키지 → ~/venvs/yolo 가상환경(RF-DETR) → colcon build
```

- **일반 새 터미널에서 실행하세요.** `isaac_sim_env.sh` 를 source 한 Isaac 터미널(3장 ①)에서는 Python·ROS 설정이 Isaac 용으로 바뀌어 있어 빌드가 꼬입니다.
- 마지막에 **"설치 완료"** 가 나오고 폴더 안에 `install/` 이 생기면 성공. 중간에 오류로 멈추면(sudo 비밀번호·인터넷 등) 빌드까지 안 된 것이니 원인을 고치고 다시 실행하세요.
- **빌드는 처음 한 번만** 하면 됩니다. 실행할 때마다 다시 할 필요 없고, 새 터미널마다 `source install/setup.bash` 만 하면 됩니다.
  다시 빌드가 필요한 경우: 저장소를 다른 폴더에 새로 받았을 때, `src/common_interfaces` 의 메시지 정의나 `package.xml`·`setup.py` 를 바꿨을 때 (파이썬 코드만 고친 건 빌드 없이 바로 반영).

| `setup_deps.sh` 단계 | 설치 위치 | 다른 폴더에서 또? |
|:---|:---|:---:|
| [1/3] apt 패키지 (Nav2 등) | PC 전체 | ✕ |
| [2/3] 인식용 가상환경 | PC 전체 (`~/venvs/yolo`) | ✕ |
| [3/3] `colcon build` | **이 폴더 안** (`build/` `install/` `log/`) | ⭕ |

수동으로 하려면 `scripts/setup_deps.sh` 안의 세 단계를 그대로 따라 하면 됩니다.
빌드는 **반드시 저장소 루트에서** `colcon build --symlink-install` 로 합니다.

## 3. 빠른 실행 (터미널 2개)

> ⚠️ **실행 전에 꼭 확인**
> 1. **이미 켜 둔 Isaac Sim·시나리오가 있으면 먼저 끄세요.** (Isaac 창 닫기, 실행 중인 터미널은 `Ctrl+C`) 두 개가 동시에 돌면 포트(8226)와 ROS 토픽이 겹쳐 엉뚱하게 동작합니다.
> 2. **터미널은 새로 여세요.** 다른 폴더(예: 예전에 받은 저장소)에서 `source install/setup.bash` 를 한 터미널을 그대로 쓰면 그 폴더의 코드가 실행됩니다.
> 3. **저장소를 새로 받았거나 다른 폴더로 옮겼다면 2장의 `bash scripts/setup_deps.sh` 를 그 폴더에서 한 번 실행**하세요 (빌드 결과 `install/` 은 폴더마다 따로). 이미 설치된 프로그램은 다시 설치하지 않고 넘어갑니다.
> 4. **Isaac 첫 실행은 느립니다** (수 분). 창이 다 뜨기 전에 터미널 ② 를 실행하면 "Isaac 연결 실패" 가 나니, 창이 완전히 뜬 뒤 실행하세요.

두 터미널의 **도메인 번호(아래 예: `123`)를 같게** 맞춥니다.

**터미널 ① — Isaac Sim 켜기**
```bash
cd ~/Downloads/echo_trash-main   # ← 저장소 폴더 (새 터미널마다)
source scripts/isaac_sim_env.sh 123     # Isaac 전용 환경 (이 창에서는 ros2 명령을 쓰지 않음)
isaac                                   # Isaac Sim GUI 실행 (코드 소켓 127.0.0.1:8226 자동 활성)
```
Isaac 창이 완전히 뜰 때까지 기다립니다 (빈 화면이어도 됨 — 장면은 다음 단계가 자동으로 엽니다).

**터미널 ② — 전체 시나리오 실행**
```bash
cd ~/Downloads/echo_trash-main   # ← 저장소 폴더 (새 터미널마다)
source scripts/ros_net_env.sh 123       # ROS 2 Jazzy + 같은 도메인
source install/setup.bash
ros2 launch isaac_sim/nav2_test/echo_trash.launch.py ui:=true
```

자동으로 일어나는 일:
1. Isaac 에 복도 맵·로봇 2대·봉투를 올리고 **Play**
2. Nav2 두 벌(Arm·Tray), 조작 노드(`isaac_sim_adapter`), 인식 노드(RF-DETR), `mission_runner` 시작
3. **호출 버튼 창**과 인식 화면(rqt)이 뜸 → 터미널에 Nav2 준비 완료가 보이면 **101 / 102 / 103호 버튼 클릭**
4. 수거 → 엘리베이터 → B1 배출 → 2층 복귀. 끝나면 다음 호출을 기다림 (종료는 터미널 ②에서 `Ctrl+C`)

**옵션 붙이는 법**: 실행 명령 **뒤에 띄어쓰기하고 `이름:=값`** 형식으로 붙입니다 (`=` 가 아니라 `:=`). 여러 개를 같이 붙여도 됩니다.

| 옵션 | 뜻 (기본값) |
|:---|:---|
| `ui:=true` | 호출 버튼 창 띄우기 — 101~103호 버튼으로 출동 (기본 `false` = 버튼 없이 3 → 2 → 1호 자동) |
| `rviz:=combined` | RViz 로 두 로봇의 지도·위치·경로 보기. `arm` / `tray` = 한 대만, `both` = 창 2개 (기본 `none` = 안 띄움) |
| `elevator:=false` | B1 배출 없이 2층에서만 (기본 `true`) |
| `doors:="3"` | 수거할 문 순서 — 예 `"3"` = 103호만, `"2 1"` = 102 → 101호 (`ui:=true` 면 버튼으로 정함) |
| `setup:=false` | Isaac 장면이 이미 떠 있을 때 다시 열지 않기 (기본 `true`) |

자주 쓰는 조합:
```bash
ros2 launch isaac_sim/nav2_test/echo_trash.launch.py                    # 버튼 없이 3 → 2 → 1호 자동 한 바퀴
ros2 launch isaac_sim/nav2_test/echo_trash.launch.py ui:=true elevator:=false   # B1 배출 없이 2층에서만
ros2 launch isaac_sim/nav2_test/echo_trash.launch.py ui:=true rviz:=combined    # RViz 로 두 로봇 경로 보기
```
전체 인자 목록: `ros2 launch isaac_sim/nav2_test/echo_trash.launch.py --show-args` 또는 `src/echo_trash_mission/launch/echo_trash.launch.py` 맨 위 설명.

## 3-1. 모듈별로 한 부분만 시험하기

전체 시나리오 말고 **팔만 / 주행만 / UI만 …** 따로 확인하는 방법입니다. 자세한 단계와 확인할 것은 [`docs/module_tests/`](docs/module_tests/README.md) 에 있고, 여기는 바로 쳐 볼 대표 명령만 모았습니다.

**터미널 준비** — 새 터미널마다 먼저 저장소 폴더로 이동 (`cd ~/Downloads/echo_trash-main` 처럼, 2장 📁 참고)
- 🅘 Isaac 터미널: `source scripts/isaac_sim_env.sh 123` (여기서는 `ros2` 명령 안 됨)
- 🅡 ROS 터미널: `source scripts/ros_net_env.sh 123 && source install/setup.bash` (여러 개 열어도 됨)

**① Isaac 없이 되는 것** (노트북만 있어도 됨, 🅡 에서)
| 모듈 | 명령 | 결과 |
|:---|:---|:---|
| 미션 두뇌(FSM) | `python3 src/echo_trash_mission/echo_trash_mission/tools/test_mission_fsm.py --out-dir captures/mission_test` | `[PASS]` + 상태 타임라인 그림 |
| 파지 계산(IK·PCA) | `python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_manipulation_viz.py` | `[PASS]` + `docs/evidence/manipulation/` 그림 |
| 인식 | [`05_PERCEPTION.md`](docs/module_tests/05_PERCEPTION.md) A (인식 노드 켜고 → 저장된 사진으로 시험) | `[PASS]` + 마스크 그림 |
| 호출 UI | 🅡-1 `ros2 topic echo /echo_trash/call_room` / 🅡-2 `python3 ui/call_button_ui.py` | 버튼 누르면 101~103 출력 |

**② Isaac 이 작은 시험 장면을 직접 띄우는 것** (Isaac GUI 는 끄고, 🅘 에서 — `--gui` 빼면 화면 없이)
| 모듈 | 명령 | 결과 |
|:---|:---|:---|
| 팔 (6축·IK·그리퍼) | `isaac_python assets/robot/mobile_manipulator/test_arm.py --gui` | `test_results/test_arm.json` PASS/FAIL |
| 주행 (전후좌우·회전·odom) | `isaac_python assets/robot/mobile_manipulator/test_drive.py --gui` | `test_results/` JSON |
| 센서 (LiDAR·카메라·TF) | `isaac_python assets/robot/mobile_manipulator/test_sensors.py --gui` | `test_results/` JSON |
| Tray 무게 센서 | `isaac_python assets/robot/tray_amr/test_weight.py --gui` | `test_results/` JSON |

**③ 복도 장면에서 시험** — 🅘 `isaac` 로 Isaac 을 켠 뒤, 🅡 에서 장면만 먼저 띄움:
```bash
python3 isaac_sim/nav2_test/scene_prepare.py --pick vision_pick --detect truth   # 복도 + 로봇 2대 + 봉투 + Play
```
| 모듈 | 명령 (🅡) |
|:---|:---|
| 직접 몰기 | `ros2 topic pub -r 20 /arm_robot/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"` (Ctrl+C 로 멈춤) |
| Nav2 목표 | 🅡-1 `ros2 launch navigation/nav2_dual.launch.py` / 🅡-2 `python3 scripts/nav_goal_cmd.py arm door3 --send` (지점 목록: `--list`) |
| 엘리베이터 카만 | `python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py` 후 [`04_ELEVATOR.md`](docs/module_tests/04_ELEVATOR.md) A |
| 엘리베이터 승하차만 (수거 없이) | Nav2 켠 상태에서 `python3 src/echo_trash_mission/echo_trash_mission/mission_runner.py --detect truth --elevator-only` |
| 센서 토픽 | `ros2 topic hz /arm_robot/scan` · `ros2 topic hz /tray_robot/scan` · `ros2 topic echo /tray_robot/bin_weight` |

**④ 미션을 짧게** (3장 런치에 인자만 추가)
| 하고 싶은 것 | 인자 |
|:---|:---|
| 문 하나만, 엘리베이터 없이 | `doors:="3" elevator:=false` |
| 문 하나 + B1 배출까지 | `doors:="3"` |
| 장면이 이미 떠 있음 | `setup:=false` |

모듈별 전체 목록(팔 자세 바꾸기, 버튼 누르기, 덤프 배출, 파지만 등): [`docs/module_tests/README.md`](docs/module_tests/README.md)

## 4. 안 될 때

| 증상 | 확인 |
|---|---|
| `Isaac 코드 소켓 127.0.0.1:8226 연결 실패` | 터미널 ①에서 `isaac` 으로 켰는지 (직접 켰다면 *Window > Extensions* 에서 `isaacsim.code_editor.vscode` 활성화). 포트를 바꾸려면 두 터미널 모두 `export ECHO_ISAAC_PORT=<포트>` |
| `ROS_DOMAIN_ID 가 다름` | 두 터미널의 `source … 123` 번호를 같게 |
| Nav2 가 `map 없음` / 활성 안 됨 | 위 도메인 확인, 이전 실행이 남았으면 `Ctrl+C` 후 다시 (런치가 남은 Nav2 를 알려줌) |
| `인지 venv 파이썬 없음` | `scripts/setup_deps.sh` 2단계 (가상환경) 확인. 다른 경로면 `export ECHO_YOLO_PY=<venv>/bin/python` |
| 토픽이 다른 PC 에서 안 보임 (2대 PC 운용) | `docs/05_DEV_ENV_AND_NETWORK.md` — 유선 스위치 `10.10.0.x` 에 있으면 `ros_net_env.sh` 가 FastDDS 를 유선으로 고정 (한 PC 에서는 신경 쓸 필요 없음) |
| 로봇 USD 를 `build_robot.py` 등으로 다시 만들었음 | `~/isaacsim/python.sh scripts/localize_isaac_assets.py` 로 NVIDIA 에셋 참조를 다시 로컬로 |

## 5. 디렉터리 구조

```text
echo_trash/
├── README.md · AGENTS.md            # 실행 안내 · AI 에이전트 공통 규칙
├── requirements-perception.txt      # 인식 노드 가상환경 패키지
├── scripts/                         # setup_deps.sh(설치) · isaac_sim_env.sh · ros_net_env.sh · localize_isaac_assets.py
├── assets/                          # 로봇(USD) · 복도 씬 · 봉투 · third_party(NVIDIA 센서·텍스처 사본)
├── map/ · second_floor/             # 복도·2층/B1 씬
├── isaac_sim/nav2_test/             # 장면 준비(scene_prepare) · 전체 런치 래퍼 · 촬영 화면
├── navigation/                      # Nav2 두 벌 런치 · 파라미터 · 복도 지도
├── ui/call_button_ui.py             # 주민 호출 버튼 창
├── models/                          # 인식 모델 가중치 (기본 prod = wrist_v3/rfdetr_nano.pth)
├── src/                             # ROS 2 패키지 (colcon build 대상)
│   ├── common_interfaces/           # DetectTrash · PickTrash · InferPerception (srv), PressButton (action)
│   ├── echo_trash_mission/          # mission_runner (FSM · 호출 큐) + 전체 런치
│   ├── echo_trash_perception/       # 인식 노드 (RF-DETR / YOLO, 마스크 + 깊이 → 3D)
│   ├── echo_trash_manipulation/     # isaac_sim_adapter + vision_pick (PCA · IK · 충돌 · 재배치)
│   └── part2_nav_coordinator/       # (초기) 주행 코디네이터
└── docs/                            # 기획 · ICD · 아키텍처(docs/architecture) · 트러블슈팅 · 근거 자료
```

## 6. 문서

- 파트별 실행 가이드: `docs/run_guide/` (환경 → 맵 → 로봇 → 주행 → 인식 → 모델 → 파지 → 미션 → 전체 실행 → 문제 해결 → 원격·설정)
- 모듈별 단독 테스트: `docs/module_tests/` (팔 · 주행 · UI · 엘리베이터 · 인식 · 파지 · Tray · 센서 · 미션, Isaac 없이 되는 것 표시)
- 시스템·노드 아키텍처: `docs/architecture/01_SYSTEM_ARCHITECTURE.md`, 모듈별 `docs/architecture/modules/`
- 멀티 PC 네트워크: `docs/05_DEV_ENV_AND_NETWORK.md`
- 개발 기록(문제 → 원인 → 해결 → 수치): `assets/robot/mobile_manipulator/WORKLOG.md`

## 7. 팀 개발 규칙

### 7-1. AI 에이전트와 함께 작업 시작하기 (팀원 온보딩)

이 저장소를 클론한 뒤 AI 에이전트(Antigravity 등)로 폴더를 열면 루트의 `AGENTS.md`가 자동으로 적용됩니다. 첫 대화에서 아래와 같이 입력해 시작하세요:

> "나는 Part [번호] 담당이야. `AGENTS.md`와 `docs/` 문서를 읽고, 오늘 내가 해야 할 작업과 개념을 쉽게 설명해 주면서 내 작업 브랜치 세팅부터 도와줘."

### 7-2. Git 초보자를 위한 안전 수칙 3가지

1. **`main` 브랜치에서 직접 수정하지 않기**: 에이전트에게 *"내 파트용 작업 브랜치(`feat/part번호-기능명`) 먼저 만들어줘"*라고 요청하세요.
2. **내 파트 폴더만 수정하기**: 다른 팀원 폴더나 `common_interfaces`, `docs/04_ICD_TEMPLATE.md` 수정이 필요하면 먼저 팀장에게 공유해 주세요.
3. **강제 푸시 금지**: 충돌(Conflict) 메시지가 뜨면 당황해서 덮어쓰지 말고 AI 에이전트에게 현상을 물어보거나 팀장에게 화면을 공유해 주세요.
