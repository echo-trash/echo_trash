# 06. System Module Architecture & Dev Workflow (개발 분업 모듈 설계서)

> **문서 역할 구분**:
> - `02_SR_DRAFT.md`는 시스템이 만족해야 할 **상위 요구사항(What)과 서비스 시나리오 흐름**을 정의합니다.
> - 본 문서(`06_MODULE_ARCHITECTURE.md`)는 4명의 팀원이 실제로 코딩하고 합칠 때 막히지 않도록 **현실적인 로보틱스 제약 사항을 반영한 세부 개발 모듈(How)과 모듈 단위 실행 플로우차트**를 정의합니다.

---

## 1. 단순 4분할에서 반드시 짚고 넘어가야 할 7가지 실전 고려사항

단순히 `월드 / 주행 / 비전 / 로봇팔` 4덩어리로만 나누어 개발을 시작하면 통합 단계에서 아래 7가지 지점이 반드시 충돌하거나 막히게 됩니다. 모듈 설계에 이를 선제 반영합니다.

| # | 핵심 고려사항 (잠재 병목) | 문제 원인 | 아키텍처 해결 반영 |
| :---: | :--- | :--- | :--- |
| **1** | **2대 로봇 복도 교착(Deadlock) 및 정차 대형** | 좁은 복도에 `Arm AMR`과 `Tray AMR`이 동시에 같은 목표점으로 주행하면 서로를 장애물로 인식해 멈춤 | **순차/오프셋 배차(`M2-2`)**: `Arm AMR`이 `1.4m Pre-Stop`에 선행 진입할 때 `Tray AMR`은 후방 대기점에 정차하고, 모드 확정 후 교대/도킹 진입 |
| **2** | **분리형 로봇 간 적재 좌표 오차** | 일체형과 달리 매 정차 시 `Arm AMR`과 `Tray AMR`의 상대 위치·각도가 `±5~10cm`씩 달라져 고정 각도로 놓으면 트레이 밖 낙하 | **실시간 TF 기반 적재(`M4-2`)**: 놓기 직전 `arm_base_link ← tray_robot/drop_slot_N` TF를 실시간 조회해 목표 적재 좌표를 동적 보정 |
| **3** | **봉투 코앞(`0.55m`) Nav2 진입 거부** | 쓰레기봉투 자체도 LiDAR/Depth에 찍히므로 Nav2 Costmap Inflation 때문에 `0.55m` 근접 목표를 장애물 내부로 판정해 정지 | **주행 2계층 분리(`M2-2` vs `M2-3`)**: 복도 이동(`1.4m`까지)은 `Nav2`가 담당하고, `1.4m → 0.55m` 정밀 진입 및 후퇴는 저속 직접 제어(`Fine Approach`)로 분리 |
| **4** | **이동 전/후 카메라 좌표계 불일치** | `1.4m`에서 찍은 카메라 기준 좌표를 들고 `0.55m`로 이동하면 로봇이 움직였기 때문에 기존 상대 좌표가 무효화됨 | **2단계 스캔 & 좌표 분리(`M3-2`)**: ① `1.4m` 스캔은 **`map` 좌표**로 반환해 접근 위치 계산에 사용 → ② `0.55m` 정차 후 **2차 재스캔**으로 **`arm_base_link` 좌표**를 산출해 로봇팔에 전달 |
| **5** | **둥근 봉투 물리 파지 불안정 & 주행 이탈** | 순수 마찰/연체 물리만 쓰면 그리퍼에 튕기거나 떨리고, `Tray AMR` 주행 중 가감속으로 적재 봉투가 튕겨 나감 | **파지·적재 물리 보조(`M1-3`)**: 정규화된 `Compliant Contact` 물리 + 그리퍼 파지 조건 충족 시 `SurfaceGripper / FixedJoint` 부착 보조 및 트레이 높은 가드 콜라이더 적용 |
| **6** | **멀티 로봇 TF / 토픽 이름 충돌** | Isaac Sim 및 Nav2 기본 설정을 그대로 2대 띄우면 `/tf`의 `odom`, `base_link`와 `/cmd_vel`이 겹쳐 좌표계가 깨짐 | **네임스페이스 격리(`M1-2`, `M2-2`)**: 모든 주행 프레임·토픽을 `arm_robot/*`과 `tray_robot/*`으로 첫날부터 엄격히 분리 |
| **7** | **대면 투입 및 배출의 시뮬레이션 구현** | 실제 사람 캐릭터 애니메이션이나 복잡한 집하장 물리는 MVP 일정(11/30) 내 불필요한 리스크 유발 | **시뮬레이션 이벤트 모듈(`M1-3`, `M4-3`)**: 대면 투입은 스폰/CLI + 트레이 영역 센서로 처리하고, 배출은 1차 디스폰(`M1-3`) 완성 후 2차 트레이 틸팅(`M4-3`)으로 단계적 확장 |

---

## 2. 4인 분업 체계 내 13개 세부 개발 모듈 정의

기존 폴더 격리 규칙(`Part 1 ~ Part 4`)은 그대로 유지하되, 각 파트 내부를 **독립 개발 및 단독 Mock 테스트가 가능한 13개 기능 모듈**로 세분화합니다.

### Part 1. 시뮬레이션 월드 & 듀얼 로봇 브리지 (`assets/`, `isaac_sim/`)
- **`M1-1. World & Props Asset`**: 단층 아파트 복도(호수별 기준 좌표), 대기소, 집하 구역, 일상 장애물(택배/화분/자전거), 크기·좌표가 정규화된 종량제 쓰레기봉투 USD
- **`M1-2. Dual-AMR & OmniGraph Bridge`**:
  - `Arm AMR` 조립(모바일 베이스 + `M0609` + 그리퍼 + 전방 하향 RGB-D 카메라 + LiDAR) 및 `/arm_robot/*` OmniGraph
  - `Tray AMR` 조립(모바일 베이스 + 다중 슬롯 트레이 + `tray_tilt_joint` + LiDAR) 및 `/tray_robot/*` OmniGraph
- **`M1-3. Sim Event & Physics Helper`**:
  - `Tray AMR` 적재함 내부 감지 트리거(`/echo_trash/tray_item_added` 발행)
  - 데모용 대면 쓰레기 스폰 유틸 및 1차 집하장 디스폰 서비스(`/echo_trash/unload_tray`)
  - 그리퍼 파지 안정화 보조(`Attach / Detach` 브리지)

### Part 2. 멀티 로봇 주행 & 총괄 오케스트레이터 (`src/part2_nav_coordinator/`)
- **`M2-1. Call Queue & Room Registry`**: `/echo_trash/call_room` 구독, 중복 없는 동적 작업 큐 관리, 현재 적재량(`load_count / max_capacity`) 상태 유지, 호수별 사전 매핑 좌표(`Pre-Stop`, `Door Center`, `Safe Wait`, `Tray Standby`, `Dump Zone`) 제공
- **`M2-2. Dual-Nav2 Fleet Navigator`**: `arm_robot`, `tray_robot` 각각의 SLAM 맵 기반 Nav2 Action 클라이언트 관리 및 좁은 복도 교착 방지용 **순차/간격 배차(Staggered Dispatch)** 제어
- **`M2-3. Fine Approach & Rendezvous Controller`**:
  - `Arm AMR`이 스캔된 봉투(`map` 좌표) 전방 `0.55m` 지점으로 정밀 진입·정렬하는 근접 구동 제어
  - 비대면 적재 시 `Tray AMR`을 `Arm AMR` 팔 도달 반경 내 적재 위치로 도킹(`Rendezvous`)시키고, 대면/실패 시 문 열림 반경(`0.9m`) 밖으로 안전 배치
- **`M2-4. Mission Coordinator (Main FSM)`**: 전체 시나리오 순서를 지휘하며 Part 3(`detect_trash`), Part 4(`pick_and_load`), Part 1/4(`unload_tray`), 알림(`/echo_trash/arrival_alert`) 및 대기 타임아웃을 총괄

### Part 3. 비전 인지 & 3D 공간 변환 (`src/part3_perception/`)
- **`M3-1. Trash vs Obstacle Detector`**: `/camera/rgb/image_raw`에서 쓰레기봉투(`trash_bag`)를 검출하고 택배 상자(`parcel`) 등 비수거 일상 물체를 배제
- **`M3-2. Depth-to-3D & TF Transformer`**: 바운딩 박스/마스크 중심 영역의 유효 Depth 중앙값과 `CameraInfo`로 3D 좌표를 구한 뒤, TF2를 이용해 **`map` 기준 좌표(주행 접근용)** 및 **`arm_base_link` 기준 좌표(로봇팔 파지용)** 산출
- **`M3-3. Door ROI Filter & Scan Server`**: `/echo_trash/detect_trash` 서비스 서버. 대상 호수 현관문 중심 반경 `1.2m` 이내 객체만 유효 타겟으로 인정하고 다중 프레임 흔들림 보정 후 반환

### Part 4. 매니퓰레이션 & 트레이 적재/배출 (`src/part4_manipulation/`)
- **`M4-1. Arm Motion & IK Trajectory`**: 주행 안전 자세(`HOME/TUCK`) 유지, 충돌 방지 상단 경유점(`Pre-Grasp`) → 수직 하강(`Grasp`) → 수직 상승(`Lift`) 역기구학(`Lula IK` / 관절 보간) 궤적 실행
- **`M4-2. Gripper & Dynamic Tray Loader`**: `/echo_trash/pick_and_load` 서비스 서버. 그리퍼 개폐(및 부착 보조) 제어 후, **실시간 TF(`arm_base_link ← tray_robot/drop_slot_N`)를 조회**해 `Tray AMR` 빈 슬롯에 적재(최대 1회 재시도)
- **`M4-3. Tray Tilt Unloader (2차 고도화)`**: 집하장 도착 시 `/echo_trash/unload_tray` 요청을 받아 `Tray AMR`의 `tray_tilt_joint`를 기울여 물리 배출 후 원위치 복귀

---

## 3. 모듈 간 구조 및 인터페이스 배선도 (Module Architecture Diagram)

```mermaid
flowchart TB
    subgraph USER["외부 입력 및 모니터링"]
        CALL_IN["세대 호출 입력 (/echo_trash/call_room)"]
        UI_OUT["도착 및 상태 알림 (/echo_trash/arrival_alert)"]
    end

    subgraph P2["Part 2: 주행 및 총괄 지휘 (src/part2_nav_coordinator)"]
        M2_1["M2-1. Call Queue & Room Registry"]
        M2_4["M2-4. Mission Coordinator (Main FSM)"]
        M2_2["M2-2. Dual-Nav2 Fleet Navigator"]
        M2_3["M2-3. Fine Approach & Rendezvous"]
    end

    subgraph P3["Part 3: 비전 인지 (src/part3_perception)"]
        M3_1["M3-1. Trash vs Obstacle Detector"]
        M3_2["M3-2. Depth-to-3D & TF Transformer"]
        M3_3["M3-3. Door ROI Filter & Scan Server"]
    end

    subgraph P4["Part 4: 로봇팔 및 배출 제어 (src/part4_manipulation)"]
        M4_1["M4-1. Arm Motion & IK Trajectory"]
        M4_2["M4-2. Gripper & Dynamic Tray Loader"]
        M4_3["M4-3. Tray Tilt Unloader (2차)"]
    end

    subgraph P1["Part 1: Isaac Sim 월드 및 브리지 (assets, isaac_sim)"]
        M1_1["M1-1. World, Obstacles & Trash USD"]
        M1_2["M1-2. Dual-AMR OmniGraph Bridge"]
        M1_3["M1-3. Tray Sensor & Spawn/Despawn Helper"]
    end

    CALL_IN --> M2_1
    M2_1 <--> M2_4
    M2_4 --> UI_OUT

    M2_4 --> M2_2
    M2_4 --> M2_3
    M2_2 -- "/arm_robot/cmd_vel, /tray_robot/cmd_vel" --> M1_2
    M2_3 -- "근접 정밀 cmd_vel" --> M1_2
    M1_2 -- "/clock, /tf, odom, scan" --> M2_2

    M1_2 -- "/camera/rgb, depth, info, /tf" --> M3_1
    M3_1 --> M3_2 --> M3_3
    M2_4 -- "Service: /echo_trash/detect_trash" --> M3_3

    M2_4 -- "Service: /echo_trash/pick_and_load" --> M4_2
    M4_2 <--> M4_1
    M1_2 -- "TF: arm_base <-> tray_drop_slot" --> M4_2
    M4_1 -- "Arm & Gripper JointState" --> M1_2

    M1_3 -- "Topic: /echo_trash/tray_item_added" --> M2_4
    M2_4 -- "Service: /echo_trash/unload_tray (1차)" --> M1_3
    M2_4 -. "Service: /echo_trash/unload_tray (2차)" .-> M4_3
    M4_3 -. "Tray Tilt Joint" .-> M1_2
```

---

## 4. 시나리오 단계별 모듈 실행 플로우차트 (Module-Level Execution Flow)

`02_SR_DRAFT.md`의 상위 시나리오를 **실제 어떤 모듈이 어떤 순서로 바통을 주고받는지**로 풀어낸 개발 기준 플로우차트입니다.

```mermaid
flowchart TD
    START(["대기소 대기: Arm TUCK 자세 / 두 로봇 IDLE"]) --> Q_IN["[M2-1] 호출 호수 수신 및 작업 큐 등록"]
    Q_IN --> DISPATCH["[M2-4 -> M2-2] 순차 배차 주행: Arm AMR은 호수 1.4m Pre-Stop, Tray AMR은 후방 대기점 이동"]

    DISPATCH --> SCAN_1["[M2-4 -> M3-3] 1차 탐색 요청 (detect_trash: mode=MAP)"]
    SCAN_1 --> DET_PIPE["[M3-1/M3-2] 택배 상자 배제 + 현관 1.2m ROI 필터링 + map 기준 봉투 3D 좌표 산출"]
    DET_PIPE --> IS_FOUND{"봉투 감지됨?"}

    %% 비대면 수거 분기
    IS_FOUND -- "예 (비대면 수거)" --> RENDEZVOUS["[M2-3] 정밀 배치: Arm AMR 봉투 0.55m 앞 정렬 + Tray AMR 측후방 적재 위치 도킹"]
    RENDEZVOUS --> SCAN_2["[M2-4 -> M3-3] 2차 근접 재스캔: 정차 상태에서 arm_base_link 기준 정밀 파지 좌표 획득"]
    SCAN_2 --> PICK_REQ["[M2-4 -> M4-2] 파지 및 적재 요청 (pick_and_load, 현재 적재 슬롯 전달)"]
    PICK_REQ --> ARM_EXEC["[M4-1/M4-2] 상단 경유 -> 수직 하강 -> 파지(M1-3 보조) -> 수직 리프트 -> 실시간 TF로 Tray 슬롯 상단 이동 후 투하 -> TUCK 복귀"]
    ARM_EXEC --> LOAD_CHK{"[M1-3 -> M2-4] tray_item_added 감지?"}

    LOAD_CHK -- "실패 (1회 재시도 후에도 미감지)" --> RETREAT["[M4-1 / M2-3] Arm TUCK 확인 후 Arm AMR 후퇴교대"]
    IS_FOUND -- "아니오 (대면 전환)" --> RETREAT

    %% 대면 수거 분기
    RETREAT --> SAFE_DOCK["[M2-3] Tray AMR을 현관문 개폐 반경(0.9m) 밖 안전 위치에 정차"]
    SAFE_DOCK --> ALERT_WAIT["[M2-4] /echo_trash/arrival_alert 발행 및 대기 타이머 시작"]
    ALERT_WAIT --> MANUAL_IN{"[M1-3] 트레이 센서 감지 (스폰/투입)?"}

    MANUAL_IN -- "투입 감지" --> INC_LOAD["[M2-1] 적재 카운트 +1 업데이트"]
    LOAD_CHK -- "성공" --> INC_LOAD

    INC_LOAD --> FULL_CHK{"[M2-1] 적재량 == max_capacity?"}
    MANUAL_IN -- "타임아웃 (부재중)" --> NEXT_CHK{"[M2-1] 작업 큐에 다음 호수 존재?"}
    FULL_CHK -- "여유 있음" --> NEXT_CHK

    NEXT_CHK -- "예 (연속 수거)" --> DISPATCH
    NEXT_CHK -- "아니오 & 적재량 == 0" --> HOME_RET["[M2-2] 두 로봇 대기소 복귀"]

    %% 집하장 배출 분기
    FULL_CHK -- "만차 (즉시 배출)" --> DUMP_GO["[M2-2] Tray AMR 집하장 이동 (Arm AMR은 대기소/대기점 이동)"]
    NEXT_CHK -- "아니오 & 적재량 > 0" --> DUMP_GO
    DUMP_GO --> UNLOAD_ACT["[M2-4 -> M1-3 또는 M4-3] unload_tray 호출 (1차: 적재물 디스폰 / 2차: tray_tilt_joint 덤프 배출)"]
    UNLOAD_ACT --> RESET_CNT["[M2-1] 적재 카운트 0 초기화"]
    RESET_CNT --> REMAIN_CHK{"배출 중 추가 호출 유입?"}
    REMAIN_CHK -- "예" --> DISPATCH
    REMAIN_CHK -- "아니오" --> HOME_RET
```

---

## 5. 모듈별 단독(Mock) 개발 & 통합 순서 가이드

다른 파트가 완성되기 전에도 각자 아래 기준으로 단독 개발·검증할 수 있습니다.

1. **Part 1 (`M1-1 ~ M1-3`)**:
   - `ros2 topic pub /arm_robot/cmd_vel ...`, `ros2 topic pub /tray_robot/cmd_vel ...` 명령만으로 두 로봇이 독립 주행하는지, `/tf`에 두 로봇 트리가 충돌 없이 뜨는지 먼저 검증합니다.
   - 트레이 위에 쓰레기봉투를 떨어뜨렸을 때 `/echo_trash/tray_item_added` (`True`)가 발행되는지 단독 확인합니다.
2. **Part 2 (`M2-1 ~ M2-4`)**:
   - Part 3·4 노드가 없을 때도 가짜 응답(Mock Service Server: 항상 감지 성공 또는 실패 반환)을 띄워두고 **전체 FSM 전이와 2대 순차 주행/도킹 좌표**를 먼저 완주합니다.
3. **Part 3 (`M3-1 ~ M3-3`)**:
   - 정차된 Isaac Sim 카메라 토픽(또는 저장된 샘플 이미지/Rosbag)만으로 택배 상자를 거르고 봉투의 `map` 및 `arm_base_link` 3D 좌표가 실제 거리(`1.4m` / `0.55m`)와 일치하는지 검증합니다.
4. **Part 4 (`M4-1 ~ M4-3`)**:
   - CLI로 `ros2 service call /echo_trash/pick_and_load ...`에 임의 좌표를 주었을 때, 충돌 없는 수직 파지 후 옆에 서 있는 `Tray AMR`의 TF 슬롯 위치를 찾아 정확히 떨어뜨리는지 단독 검증합니다.
