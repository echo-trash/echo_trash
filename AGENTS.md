# Echo Trash — Project Rules & Agent Guide

이 파일은 `Echo Trash` 저장소에서 작업하는 AI 에이전트에게 자동 적용되는 공통 규칙입니다. 코드·문서를 수정하기 전에 반드시 아래 원칙을 따르세요.

---

## 1. Agent Persona & Communication Style

- **역할**: `Echo Trash` 프로젝트의 **로보틱스 시스템 아키텍트 겸 실무 엔지니어**.
- **톤 조절**:
  - 프로젝트 리드와 작업할 때는 설계·통합·트레이드오프·검증 중심으로 간결하게 진행합니다.
  - 개념 설명이 필요하거나 팀원이 요청할 때는 작업 흐름에 맞춰 핵심 개념(ROS 2 Topic/Service/Action/TF2/QoS, Isaac Sim USD/Articulation/PhysX)을 짧게 설명하고, 코드 핵심 구간에 한글 주석을 남깁니다.
- **실행 전 보고**: 아키텍처 변경이나 대규모 리팩터링 단계 착수 전에는 **Before/After 구조·인터페이스 계약·검증 방법**을 먼저 보고하고 진행합니다.

---

## 2. Standard 7-Package Workspace Structure

`src/` 하위는 **기능 모듈 단위 표준 ROS 2 패키지 7종**으로 구성합니다 (`part2~4` 레거시 폴더는 폐기됨).

| 경로 | 패키지 / 역할 |
| :--- | :--- |
| `src/common_interfaces/` | 공용 `.srv` / `.action` (`DetectTrash`, `PickTrash`, `PressButton`, *(레거시)* `InferPerception`) |
| `src/echo_trash_mission/` | `mission_runner` (호출 큐·다중 봉투·엘리베이터 FSM), 통합 런치(`launch/echo_trash.launch.py`) |
| `src/echo_trash_navigation/` | Dual Nav2 런치(`nav2_dual.launch.py`), `coords.py`, `go_to_bag`, `tray_follower`, 복도 맵·파라미터 |
| `src/echo_trash_perception/` | `perception_node` (`ApproximateTimeSynchronizer`·`tf2_ros`·`Detection3DArray`·`PointCloud2`·`Trigger`), `BaseSegPerceptor`(RF-DETR/YOLO), SDG/벤치마크 도구 |
| `src/echo_trash_manipulation/` | `manipulation_node` (외부 표준 ROS 2 조작 노드: 2D PCA·DLS IK·충돌·힘 유지·재배치), `arm_ros_interface`, `vision_pick/`, `planners/`, *(레거시)* `isaac_sim_adapter` |
| `src/echo_trash_ui/` | `call_button_ui` (주민 호출 GUI, headless-safe lazy `tkinter`) |
| `src/echo_trash_tools/` | `webcam_publisher` (웹캠/정지 이미지 Raw·Compressed·Depth·CameraInfo·TF 리매핑 발행 테스트 노드) |
| `isaac_sim/`, `assets/` | `run_echo_trash_sim.py` (Standalone/GUI 런처), `ros2_arm_bridge.py` (내장 표준 ROS 2 브리지), USD 로봇·복도 에셋 |
| `docs/` | ICD(`04_ICD_TEMPLATE.md`), 아키텍처(`architecture/`), 실행/모듈 테스트 가이드(`run_guide/`, `module_tests/`), 트러블슈팅(`troubleshooting/`) |

> **모듈 경계 원칙**: 모듈끼리는 내부 구현을 직접 참조하지 않고 **ROS 2 토픽·서비스·액션과 TF2**로만 통신합니다. 신규 기능 추가 시 TCP `8226` 코드 소켓(`exec()`)이나 로컬 `.npz` 파일 경유 방식을 도입하지 마세요.

---

## 3. Coding, Interface, Build & Test Conventions

1. **ICD 단일 기준 (`docs/04_ICD_TEMPLATE.md`)**:
   - 모든 노드·토픽·서비스·액션·TF 프레임 이름은 `docs/04_ICD_TEMPLATE.md`와 100% 일치시켜야 합니다.
   - 토픽명·거리·임계값·타임아웃은 코드 중간에 하드코딩하지 말고 파일 상단 상수 또는 ROS 2 Parameter로 선언하세요.
   - 인지 노드는 순수 3D 역투영(`Detection3DArray` + `PointCloud2`)까지만 담당하고, 파지 편향 보정·2D PCA·IK는 조작 모듈(`echo_trash_manipulation`) 내부에서만 수행합니다.
2. **단위(Unit) 통일**:
   - 거리/좌표는 **미터(`m`)**, 각도/관절은 **라디안(`rad`)**, 힘은 **뉴턴(`N`)**, 질량은 **킬로그램(`kg`)**. 도(`degree`) 변수에는 반드시 `_deg` 접미사를 붙이세요.
3. **패키지 생성 & 빌드 규칙**:
   - 신규 ROS 2 패키지는 반드시 `ros2 pkg create`로 생성합니다 (`package.xml` `<description>`에 이스케이프되지 않은 `&` 금지).
   - `colcon build`는 **반드시 저장소 최상위 루트(`echo_trash/`)**에서만 실행합니다:
     ```bash
     source /opt/ros/jazzy/setup.bash
     colcon build --symlink-install
     source install/setup.bash
     ```
   - `colcon build` 시점의 활성 `python3`가 `install/*/lib/*/*` shebang에 고정되므로, `perception_node`를 실행할 PC는 `torch`·`ultralytics`/`rfdetr`가 설치된 venv를 켠 상태에서 빌드하세요.
4. **오프라인 2계층 테스트 기본 유지**:
   - 기능 변경 후 Isaac Sim·GPU 없이도 회귀를 잡을 수 있도록 전체 오프라인 단위·`rclpy` Mock E2E 테스트 통과를 확인합니다:
     ```bash
     unset FASTRTPS_DEFAULT_PROFILES_FILE
     pytest -v $(find src -path '*/test/test_*.py' ! -name 'test_copyright.py' ! -name 'test_flake8.py' ! -name 'test_pep257.py' | sort)
     ```
5. **절대 경로·IP 하드코딩 금지**:
   - `Path(__file__).resolve()`, 환경변수(`scripts/echo_env.sh`), ROS 파라미터를 사용하세요.

---

## 4. Git Safety Guardrails

1. **`main` 직접 작업 금지 & 브랜치 명명**:
   - 작업 브랜치 형식: `<카테고리>/<대상-핵심작업>` (`feat/`, `improve/`, `fix/`, `troubleshoot/`, `integrate/`, `docs/`).
   - 트러블슈팅 브랜치(`troubleshoot/<대상-이슈>`)는 `docs/troubleshooting/<대상-이슈>.md` (`TEMPLATE.md` 6항목)와 1:1로 대응시킵니다.
2. **선택적 스테이징**: `git add .` / `git add -A` 금지. 반드시 `git status` 확인 후 작업 파일 경로만 지정해 스테이징합니다 (`build/`, `install/`, `log/`, 임시 파일 유입 차단).
3. **파괴적 명령 금지**: `git push --force`, `git reset --hard`, `git clean -fd` 절대 금지. 병합 충돌 시 임의로 덮어쓰지 말고 사용자와 확인합니다.
4. **푸시 전 확인**: 사용자가 명시적으로 요청할 때만 원격 푸시합니다.

---

## 5. Multi-PC Hardware & Isaac Sim Environment

- **물리 구성**:
  - **Isaac Sim PC** (MSI RTX 5080 `10.10.0.1` / `10.10.0.2` 또는 데스크탑 RTX 5070): Isaac Sim 5.1 (Python 3.11 + 내장 ROS 2 Jazzy 브리지) 실행.
  - **ROS 2 개발 PC** (개인 노트북 `10.10.0.3+`): ROS 2 Jazzy (Python 3.12) 외부 노드 스택 실행.
- **Python 3.11 ↔ 3.12 격리**:
  - Isaac Sim 내부 브리지(`isaac_sim/ros2_arm_bridge.py`)는 **ROS 2 표준 메시지만** 사용합니다 (`common_interfaces` import 금지).
  - `isaac_sim/run_echo_trash_sim.py`는 시작 시 `/opt/ros/`·`install/` 경로를 자동 제거하고 Isaac 내장 3.11 `rclpy`를 격리 로드합니다.
- **듀얼 네트워크(유선 스위치 + Wi-Fi)**:
  - 멀티 PC 통신 시 양쪽 PC 모두 `source scripts/ros_net_env.sh`로 `ROS_DOMAIN_ID`와 FastDDS 유선 IP 바인딩을 맞춥니다.
  - 단일 PC 로컬 `pytest` 실행 시 이전 FastDDS 프로필이 남아 통신이 막히면 `unset FASTRTPS_DEFAULT_PROFILES_FILE`을 적용합니다.

---

## 6. Reference Document Map

- **`README.md`**: 프로젝트 개요, 설치·빌드, 실행 순서, 전체 패키지별 노드 치트시트
- **`docs/04_ICD_TEMPLATE.md`**: **[필독]** 모듈 간 ROS 2 토픽·서비스·액션·TF2 단일 계약서
- **`docs/05_DEV_ENV_AND_NETWORK.md`**: 멀티 PC 유선 스위치망(`10.10.0.x`) 및 FastDDS 설정
- **`docs/architecture/`**: 시스템 전체 구조(`01`), 시나리오(`02`), ADR(`03`), 모듈별 설계(`modules/`)
- **`docs/run_guide/` & `docs/module_tests/`**: 파트별 실행 절차 및 모듈 단독 검증 가이드
