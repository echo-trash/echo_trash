# Echo Trash — 전체 시스템 아키텍처 (발표자료 기준본)

> **프로젝트명**: Echo Trash — NVIDIA Isaac Sim + ROS 2 기반 아파트 방문 쓰레기 수거 **2대 협업 로봇 시스템**  
> **기준 버전**: ROS 2 Jazzy · NVIDIA Isaac Sim 5.1 · `v3_rfdetr_nano` (FP16 64 MB) · `vision_conf=0.70`

---

## 1. 로봇 하드웨어 구성 (2대 분리형 협업 시스템)

| 로봇 | 하드웨어 구성 | 전담 역할 |
| :--- | :--- | :--- |
| **Arm AMR** (`/arm_robot`) | 모바일 베이스 + **Doosan M0609C (6-DoF)** + **OnRobot 2FGP20** 그리퍼 + **손목 RealSense D455** + 2D LiDAR | 문 앞 1.4m 사전 정차, 손목 D455 4클래스 인식, 2D PCA 파지 및 Tray 적재, 엘리베이터 버튼 조작 |
| **Tray AMR** (`/tray_robot`) | 모바일 베이스 + 다중 적재 트레이(최대 `14 kg` / 2~3개) + 적재 무게 센서 + 2D LiDAR | Arm AMR 편대 추종(`1.0~1.3 m`), 문 앞 일렬 도킹(`0.85 m`), 대면 수거 수용 및 집하장 배출 |

---

## 2. 멀티 PC 실행 토폴로지 (개념도)

```mermaid
flowchart LR
    subgraph SIM_PC["시뮬레이션 · GPU 추론 PC (MSI)"]
        SIM["NVIDIA Isaac Sim\n(물리 · 로봇 · 센서)"]
        PERC["상주 인지 노드\n(RF-DETR / YOLO)"]
        ADP["조작 · 시뮬 브리지\n(vision_pick · Adapter)"]
    end

    subgraph CTRL_PC["주행 · 미션 · UI PC (개발 PC / 단일 PC 통합 가능)"]
        NAV["Dual Nav2\n(Arm · Tray 주행)"]
        MIS["미션 코디네이터\n(호출 큐 · FSM)"]
        UI["호출 UI · 모니터\n(Call UI · rqt)"]
    end

    SIM <-->|"로봇 제어 · 상태"| ADP
    SIM -->|"센서 스트림"| PERC
    SIM <-->|"주행 센서 · 속도"| NAV
    ADP <-->|"추론 요청 · 결과"| PERC
    MIS <==>|"주행 목표"| NAV
    MIS <-->|"탐색 · 파지 요청"| ADP
    UI -->|"호출 입력"| MIS
    PERC -->|"인식 오버레이"| UI
```

> **네트워크 설정 요약**: 현장 멀티 PC 환경에서는 유선 스위치(`10.10.0.0/24`) + FastDDS 화이트리스트로 ROS 2 트래픽을 고정하며, 시뮬레이션-어댑터 간 내부 브리지는 동일 PC 로컬 소켓으로 통신합니다 (`docs/05_DEV_ENV_AND_NETWORK.md` 참조).

---

## 3. 전체 ROS 2 소프트웨어 아키텍처 (상주 노드 6축)

> **화살표 표기 규약**: `-->` **Topic** (실시간 스트림) · `<-->` **Service** (요청/응답) · `<==>` **Action** (장시간 목표/피드백)

```mermaid
flowchart LR
    subgraph UI_Layer["사용자 · 모니터링"]
        CALL["call_button_ui\n(주민 호출 GUI)"]
        RQT["rqt_image_view\n(실시간 인식 화면)"]
    end

    subgraph Mission_Layer["미션 (echo_trash_mission)"]
        MIS["mission_runner\n호출 큐 · 다중 봉투 · FSM"]
    end

    subgraph Nav_Layer["주행 (navigation/)"]
        NAV_A["/arm_robot Nav2\n(AMCL + MPPI)"]
        NAV_T["/tray_robot Nav2\n(AMCL + MPPI)"]
    end

    subgraph Perc_Layer["인지 (echo_trash_perception)"]
        PNODE["echo_trash_perception_node\nRF-DETR / YOLO 상주 추론"]
    end

    subgraph Manip_Layer["조작 (echo_trash_manipulation)"]
        ADP["isaac_sim_adapter\n인프로세스 vision_pick\n(2D PCA · IK · 힘유지)"]
    end

    subgraph Sim_Layer["시뮬레이션 (isaac_sim/)"]
        ISAAC["NVIDIA Isaac Sim\nArm/Tray AMR · 센서 · 분할 뷰"]
    end

    CALL -->|"호출 호수"| MIS
    MIS <==>|"주행 목표"| NAV_A
    MIS <==>|"주행 목표"| NAV_T
    MIS <-->|"봉투 탐색 · 파지"| ADP
    MIS <==>|"엘리베이터 버튼"| ADP
    ADP <-->|"3D 탐색 · 마스크 추론"| PNODE
    PNODE -->|"인식 오버레이"| RQT
    ISAAC -->|"손목 RGB-D"| PNODE
    ISAAC -->|"LiDAR · Odom · TF"| NAV_A
    ISAAC -->|"LiDAR · Odom · TF"| NAV_T
    NAV_A -->|"속도 명령"| ISAAC
    NAV_T -->|"속도 명령"| ISAAC
    ADP <-->|"관절 · 그리퍼 제어"| ISAAC
    ISAAC -->|"트레이 무게 · 만차"| MIS
```

### ROS 2 인터페이스 상세 매핑표
| 송신 → 수신 | 통신 방식 | 인터페이스 이름 | 비고 |
| :--- | :---: | :--- | :--- |
| `call_button_ui` → `mission_runner` | Topic | `/echo_trash/call_room` | `std_msgs/Int32` (101~103호) |
| `mission_runner` ↔ `Nav2 (Arm/Tray)` | Action | `/<robot>/navigate_to_pose` | `nav2_msgs/NavigateToPose` |
| `mission_runner` ↔ `isaac_sim_adapter` | Service | `/echo_trash/detect_trash`, `/echo_trash/pick_and_load` | `DetectTrash.srv`, `PickTrash.srv` |
| `mission_runner` ↔ `isaac_sim_adapter` | Action | `/echo_trash/press_button` | `PressButton.action` |
| `isaac_sim_adapter` ↔ `perception_node` | Service | `/echo_trash/perception/infer` | `InferPerception.srv` (`detect_3d`, `segment_frames`) |
| `perception_node` → `rqt_image_view` | Topic | `/echo_trash/yolo/image_annotated` | `sensor_msgs/Image` (5 Hz, 옵션) |
| `Isaac Sim` → `perception_node` | Topic | `/arm_robot/wrist_camera/{rgb,depth,camera_info}` | 손목 D455 RGB-D |
| `Isaac Sim` → `mission_runner` | Topic | `/tray_robot/bin_weight`, `/tray_robot/bin_full` | 적재 무게 · 만차 감지 |

---

## 4. 모듈별 패키지 구조 및 책임 경계

| 계층 | 경로 | ROS 2 패키지 | 핵심 책임 |
| :--- | :--- | :---: | :--- |
| **공용 인터페이스** | `src/common_interfaces/` | `ament_cmake` | `DetectTrash.srv`, `InferPerception.srv`, `PickTrash.srv`, `PressButton.action` |
| **인지** | `src/echo_trash_perception/` | `ament_python` | 상주 인지 노드, `BaseSegPerceptor` 어댑터(RF-DETR/YOLO), SDG/학습/평가 도구 |
| **조작·파지** | `src/echo_trash_manipulation/` | `ament_python` | `vision_pick`(2D PCA, M0609 IK/충돌, M4 재배치, 힘유지) + `isaac_sim_adapter` |
| **미션** | `src/echo_trash_mission/` | `ament_python` | `mission_runner`(호출 큐·다중 봉투 FSM) + 통합 `launch/echo_trash.launch.py` |
| **주행** | `navigation/` | 설정·스크립트 | Dual Nav2 런치, `nav2_params_omni.yaml`, `amcl_params.yaml`, 복도 맵(`corridor.*`), 궤적 시각화 |
| **사용자 UI** | `ui/` | 독립 앱 | `call_button_ui.py` (호출 버튼 GUI — 로봇 내부 스택과 분리) |
| **시뮬레이션** | `isaac_sim/`, `assets/` | 시뮬 전용 | 씬 준비(`scene_prepare.py`), 촬영 분할 뷰(`recording_views.py`), USD 로봇·복도 에셋 |

> **모듈별 상세 플로우차트·ADR**: [perception.md](./modules/perception.md) · [manipulation.md](./modules/manipulation.md) · [mission.md](./modules/mission.md) · [navigation.md](./modules/navigation.md) · [simulation_ui.md](./modules/simulation_ui.md)
