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

## 2. 멀티 PC · 네트워크 실행 토폴로지

```mermaid
flowchart LR
    subgraph MSI["Isaac Sim 전담 PC (MSI RTX 5080, 10.10.0.1 / .2)"]
        SIM["NVIDIA Isaac Sim 5.1\n(changro_map + 물리/로봇 + OmniGraph)"]
        PERC["echo_trash_perception_node\n(GPU 모델 1회 상주: RF-DETR-Nano)"]
        ADP["isaac_sim_adapter\n(ROS 2 ICD ↔ Isaac 소켓 8226 + 인프로세스 vision_pick)"]
    end

    subgraph DEV["개발/제어 PC (10.10.0.3 / .4, 또는 동일 PC)"]
        NAV["Nav2 Dual\n(/arm_robot, /tray_robot)"]
        MIS["mission_runner\n(호출 큐 · 다중 봉투 FSM)"]
        UI["call_button_ui\n+ rqt_image_view"]
    end

    SIM <-->|"로컬 소켓 8226"| ADP
    SIM -->|"유선 스위치 10.10.0.0/24\nFastDDS 화이트리스트 + ROS_DOMAIN_ID"| PERC & NAV
    MIS <-->|"ROS 2 Service / Action"| ADP & NAV
    ADP <-->|"InferPerception.srv (~37ms)"| PERC
    UI -->|"/echo_trash/call_room"| MIS
    PERC -->|"/echo_trash/yolo/image_annotated"| UI
```

---

## 3. 전체 ROS 2 소프트웨어 아키텍처 (상주 노드 6축)

```mermaid
flowchart LR
    subgraph UI_Layer["사용자 · 모니터링 계층"]
        CALL["call_button_ui\n(101/102/103호 호출)"]
        RQT["rqt_image_view\n(실시간 인식 오버레이)"]
    end

    subgraph Mission_Layer["미션 계층 (echo_trash_mission)"]
        MIS["mission_runner\n호출 큐 · 다중 봉투 · FSM\n예외 복구(재배치/대면/만차)"]
    end

    subgraph Nav_Layer["주행 계층 (navigation/)"]
        NAV_A["/arm_robot Nav2\n(AMCL + MPPI Omni)"]
        NAV_T["/tray_robot Nav2\n(AMCL + MPPI Omni)"]
    end

    subgraph Perc_Layer["인지 계층 (echo_trash_perception)"]
        PNODE["echo_trash_perception_node\nBaseSegPerceptor (RF-DETR / YOLO)\nGPU 모델 1회 상주 · 3모드 추론"]
    end

    subgraph Manip_Layer["조작 계층 (echo_trash_manipulation)"]
        ADP["isaac_sim_adapter\nICD 서버 + 인프로세스 vision_pick\n(2D PCA · M0609 IK · 3단계 접근각 · M4 재배치 · 힘유지)"]
    end

    subgraph Sim_Layer["시뮬레이션 계층 (isaac_sim/)"]
        ISAAC["NVIDIA Isaac Sim 5.1\nArm/Tray AMR · 손목 D455 · LiDAR\n천장·AMR 추적 분할 촬영 뷰"]
    end

    CALL -->|"/echo_trash/call_room"| MIS
    MIS <-->|"NavigateToPose Action"| NAV_A & NAV_T
    MIS <-->|"DetectTrash / PickTrash / PressButton"| ADP
    ADP <-->|"InferPerception.srv\n(detect_3d / segment_frames)"| PNODE
    PNODE -->|"/echo_trash/yolo/image_annotated"| RQT
    ISAAC -->|"/arm_robot/wrist_camera/* (RGB-D)"| PNODE
    ISAAC <-->|"scan / odom / tf / cmd_vel"| NAV_A & NAV_T
    ADP <-->|"관절·그리퍼·스캔 제어 (소켓 8226)"| ISAAC
    ISAAC -->|"/tray_robot/bin_weight, bin_full"| MIS
```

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
