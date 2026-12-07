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
    subgraph SIM_PC["시뮬레이션 PC (MSI)"]
        SIM["NVIDIA Isaac Sim 5.1\n(run_echo_trash_sim.py\n+ ros2_arm_bridge.py)"]
    end

    subgraph CTRL_PC["ROS 2 노드 스택 (동일 PC 또는 별도 개발 PC)"]
        PERC["상주 인지 노드\n(perception_node)"]
        MAN["외부 표준 조작 노드\n(manipulation_node)"]
        NAV["Dual Nav2\n(echo_trash_navigation)"]
        MIS["미션 코디네이터\n(echo_trash_mission)"]
        UI["호출 UI · 모니터\n(echo_trash_ui · rqt)"]
    end

    SIM <-->|"JointState · ContactForce\nJointTrajectory · GripperCmd"| MAN
    SIM -->|"RGB-D · TF · /clock"| PERC
    SIM <-->|"LiDAR · Odom · cmd_vel"| NAV
    MAN <-->|"Trigger · Detections3D · PointCloud2"| PERC
    MIS <==>|"주행 목표"| NAV
    MIS <-->|"detect_trash · pick_and_load · stow_arm"| MAN
    UI -->|"호출 입력"| MIS
    PERC -->|"인식 오버레이"| UI
```

> **네트워크 설정 요약**: 현장 멀티 PC 환경에서는 유선 스위치(`10.10.0.0/24`) + FastDDS 화이트리스트(`scripts/ros_net_env.sh`)로 ROS 2 트래픽을 고정하며, Phase 3부터는 **TCP `8226` 코드 소켓 없이 100% 표준 ROS 2 토픽·서비스·TF2**로만 통신합니다 (`docs/05_DEV_ENV_AND_NETWORK.md` 참조).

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

    subgraph Nav_Layer["주행 (echo_trash_navigation)"]
        NAV_A["/arm_robot Nav2\n(AMCL + MPPI)"]
        NAV_T["/tray_robot Nav2\n(AMCL + MPPI)"]
    end

    subgraph Perc_Layer["인지 (echo_trash_perception)"]
        PNODE["echo_trash_perception_node\nApproxTimeSync · TF2 · RF-DETR/YOLO"]
    end

    subgraph Manip_Layer["조작 (echo_trash_manipulation)"]
        MAN["echo_trash_manipulation_node\n외부 표준 ROS 2 노드\n(2D PCA · DLS IK · 힘유지)"]
    end

    subgraph Sim_Layer["시뮬레이션 (isaac_sim/)"]
        ISAAC["NVIDIA Isaac Sim 5.1\nrun_echo_trash_sim.py + ros2_arm_bridge"]
    end

    CALL -->|"호출 호수"| MIS
    MIS <==>|"주행 목표"| NAV_A
    MIS <==>|"주행 목표"| NAV_T
    MIS <-->|"detect_trash · pick_and_load · stow_arm"| MAN
    MAN <-->|"/perception/trigger"| PNODE
    PNODE -->|"detections_3d · target_cloud"| MAN
    PNODE -->|"인식 오버레이"| RQT
    ISAAC -->|"손목 RGB-D · TF · /clock"| PNODE
    ISAAC -->|"LiDAR · Odom · TF"| NAV_A
    ISAAC -->|"LiDAR · Odom · TF"| NAV_T
    NAV_A -->|"cmd_vel"| ISAAC
    NAV_T -->|"cmd_vel"| ISAAC
    MAN -->|"joint_trajectory · gripper_cmd"| ISAAC
    ISAAC -->|"joint_states · contact_forces"| MAN
    ISAAC -->|"트레이 무게 · 만차"| MIS
```

### ROS 2 인터페이스 상세 매핑표
| 송신 → 수신 | 통신 방식 | 인터페이스 이름 | 비고 |
| :--- | :---: | :--- | :--- |
| `call_button_ui` → `mission_runner` | Topic | `/echo_trash/call_room` | `std_msgs/Int32` (101~103호) |
| `mission_runner` ↔ `Nav2 (Arm/Tray)` | Action | `/<robot>/navigate_to_pose` | `nav2_msgs/NavigateToPose` |
| `mission_runner` ↔ `manipulation_node` | Service | `/echo_trash/detect_trash`, `/echo_trash/pick_and_load`, `/echo_trash/stow_arm` | `DetectTrash`, `PickTrash`, `Trigger` |
| `manipulation_node` ↔ `perception_node` | Service | `/echo_trash/perception/trigger` | `std_srvs/Trigger` (동기 1회 추론) |
| `perception_node` → `manipulation_node` | Topic | `/echo_trash/detections_3d`, `/echo_trash/target_cloud` | `Detection3DArray`, `PointCloud2` |
| `manipulation_node` → `Isaac / 실기` | Topic | `/arm_robot/arm_controller/joint_trajectory`, `/arm_robot/gripper_controller/commands` | `JointTrajectory`, `Float64MultiArray` |
| `Isaac / 실기` → `manipulation_node` | Topic | `/arm_robot/joint_states`, `/arm_robot/gripper/contact_forces` | `JointState`, `Float64MultiArray` |
| `perception_node` → `rqt_image_view` | Topic | `/echo_trash/yolo/image_annotated` | `sensor_msgs/Image` (5 Hz, 옵션) |
| `Isaac Sim` → `perception_node` | Topic | `/arm_robot/wrist_camera/{rgb[/compressed],depth,camera_info}` | 손목 D455 RGB-D |
| `Isaac Sim` → `mission_runner` | Topic | `/tray_robot/bin_weight`, `/tray_robot/bin_full` | 적재 무게 · 만차 감지 |
| `ROS 2` → `Isaac Sim` | Service | `/sim/reset_scene` | `std_srvs/Trigger` (TCP `8226` 대체) |

---

## 4. 모듈별 패키지 구조 및 책임 경계

| 계층 | 경로 | ROS 2 패키지 | 핵심 책임 |
| :--- | :--- | :---: | :--- |
| **공용 인터페이스** | `src/common_interfaces/` | `ament_cmake` | `DetectTrash.srv`, `PickTrash.srv`, `PressButton.action` *(레거시 `InferPerception.srv`)* |
| **인지** | `src/echo_trash_perception/` | `ament_python` | `perception_node` (`ApproximateTimeSynchronizer`·`tf2_ros`·`Detection3DArray`·`PointCloud2`), `BaseSegPerceptor`, SDG/평가 도구 |
| **조작·파지** | `src/echo_trash_manipulation/` | `ament_python` | `manipulation_node` (외부 표준 ROS 2 노드: 2D PCA, DLS IK, 충돌, 힘유지) + *(레거시 `isaac_sim_adapter`)* |
| **미션** | `src/echo_trash_mission/` | `ament_python` | `mission_runner`(호출 큐·다중 봉투 FSM) + 통합 `launch/echo_trash.launch.py` (`backend:=ros2\|legacy`) |
| **주행** | `src/echo_trash_navigation/` | `ament_python` | Dual Nav2 런치(`nav2_dual.launch.py`), `coords.py`, `go_to_bag`, `tray_follower`, 파라미터·복도 맵 |
| **사용자 UI** | `src/echo_trash_ui/` | `ament_python` | `call_button_ui` (호출 버튼 GUI) |
| **테스트 도구** | `src/echo_trash_tools/` | `ament_python` | `webcam_publisher` (웹캠/이미지 Raw·Compressed·Depth·TF 리매핑 발행) |
| **시뮬레이션** | `isaac_sim/`, `assets/` | 시뮬 전용 | `run_echo_trash_sim.py`(Standalone 런처), `ros2_arm_bridge.py`(내장 표준 브리지), USD 로봇·복도 에셋 |

> **모듈별 상세 플로우차트·ADR**: [perception.md](./modules/perception.md) · [manipulation.md](./modules/manipulation.md) · [mission.md](./modules/mission.md) · [navigation.md](./modules/navigation.md) · [simulation_ui.md](./modules/simulation_ui.md)
