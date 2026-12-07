# 주행 모듈 (`echo_trash_navigation`) — 기능 아키텍처 & 의사결정 문서

> **대상 패키지**: `src/echo_trash_navigation/` (`ament_python` ROS 2 패키지)  
> **핵심 구성**: `launch/nav2_dual.launch.py`, `config/nav2_params_omni.yaml`, `config/amcl_params.yaml`, `maps/corridor.{pgm,yaml}`, `coords.py`, `go_to_bag.py`, `tray_follower.py`

---

## 1. 모듈 역할 및 책임 경계

주행 모듈은 **Arm AMR과 Tray AMR 두 대의 독립 모바일 베이스가 좁은 아파트 복도에서 충돌 없이 동시 편대 주행하고, 호수별 사전 정차(Pre-Stop) 및 일렬 도킹(`0.85 m`)을 수행하도록 지원하는 주행 스택**입니다.

- **담당 범위**:
  - 로봇별 네임스페이스 분리 Dual Nav2 스택 (`/arm_robot`, `/tray_robot` AMCL + MPPI 제어기)
  - 옴니/후진 허용 파라미터(`nav2_params_omni.yaml`) 기반 좁은 복도 기동
  - 월드 좌표 ↔ 지도 좌표 변환(`echo_trash_navigation.coords.world_to_map`) 및 복도 점유 격자 지도(`corridor.pgm`) 관리
  - 앞장(Arm)과 후속(Tray) 간 중심 거리 기반 동시 출발·간격 제어 (`FOLLOW_MIN_GAP_M=1.00m`, `FOLLOW_START_GAP_M=1.30m`)

---

## 2. 입출력 인터페이스 계약

| 방향 | 인터페이스 | 타입 | 설명 |
| :---: | :--- | :--- | :--- |
| **센서 구독** | `/<robot>/scan`, `/<robot>/odom`, `/tf` | `LaserScan`, `Odometry`, `TFMessage` | 각 AMR의 2D LiDAR 및 오도메트리 (Isaac Sim OmniGraph 발행) |
| **액션 서버** | `/arm_robot/navigate_to_pose`, `/tray_robot/navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | 미션 모듈로부터 각 로봇의 목표 포즈 수신 |
| **제어 발행** | `/arm_robot/cmd_vel`, `/tray_robot/cmd_vel` | `geometry_msgs/Twist` | 모바일 베이스 속도 명령 |

---

## 3. Dual-AMR 편대 주행 플로우차트

```mermaid
flowchart LR
    MAP["복도 점유 지도\n(echo_trash_navigation/maps/corridor.yaml)"] --> AMCL_A & AMCL_T
    subgraph ArmNav["/arm_robot Nav2 스택"]
        AMCL_A["AMCL 위치추정"] --> PLAN_A["전역 경로계획 + MPPI 제어"]
        PLAN_A -->|"/arm_robot/cmd_vel"| ARM["Arm AMR"]
    end
    subgraph TrayNav["/tray_robot Nav2 스택"]
        AMCL_T["AMCL 위치추정"] --> PLAN_T["전역 경로계획 + MPPI 제어"]
        PLAN_T -->|"/tray_robot/cmd_vel"| TRAY["Tray AMR"]
    end
    MIS["mission_runner\n편대 간격 감시"] -->|"거리 > 1.30m → 출발"| PLAN_T
    MIS -->|"거리 < 1.00m → 일시정지"| PLAN_T
    MIS -->|"호수 Pre-Stop 목표"| PLAN_A
```

---

## 4. 설계 진화 & 의사결정 기록 (ADR)

| # | 문제 / 한계 | 검토 대안 | 근거 | 최종 결정 | 개선 결과 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **ADR-N1** | 초기 Tray 추종을 `cmd_vel` 단순 추종(`tray_follower`)으로 구현 시 복도 코너 벽면 충돌·회전 반경 초과 발생 | `cmd_vel` 튜닝 vs Dual Nav2 독립 경로계획 | `mission_runner.py` 12-01 결정 기록 | **Arm·Tray 모두 독립 Nav2 스택(`nav2_dual.launch.py`) + 동시 출발 간격 제어(`1.0~1.3m`)** | 좁은 복도 코너·장애물 회피 안정화, 일렬 정차(`0.85m`) 일관성 확보 |
| **ADR-N2** | 일반 DiffDrive 전진 위주 파라미터로는 좁은 복도 문 앞 정렬·회두가 어려움 | DiffDrive 전진 고정 vs 옴니·후진 허용(`nav2_params_omni.yaml`) | `nav2_params_omni.yaml` (11-30 튜닝) | **MPPI 옆 이동·후진 허용 파라미터 적용** | 문 앞 Pre-Stop 정렬 및 엘리베이터 진·출입 유연성 확보 |

---

## 5. 시각화 및 라이브 궤적 검증 도구

```bash
# 1) 오프라인 복도 맵 궤적 및 편대 간격 그래프 생성
ros2 run echo_trash_navigation viz_nav_trajectory

# 2) (선택) 실주행 중 60초간 /arm_robot/odom + /tray_robot/odom 실궤적 녹화·시각화
ros2 run echo_trash_navigation viz_nav_trajectory --record-s 60
```
- **산출물 (`docs/evidence/navigation/`)**:
  - `corridor_trajectory_overlay.png` — `corridor.pgm` 위 Arm/Tray 주행 궤적 및 호수별 정차점
  - `formation_gap_profile.png` — Arm–Tray 중심 간격 및 제어 밴드(`1.00~1.30m`) 프로파일
  - `navigation_report.json` / `navigation_report.md`
