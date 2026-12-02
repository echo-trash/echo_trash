# 06. System Architecture, Module Boundaries & Phased Integration

> **문서 목적 및 설계 원칙 (`경계 고정 · 내부 자율`)**:
> - `02_SR_DRAFT.md`가 **"시스템이 달성해야 할 요구사항(What)"**이라면, 본 문서는 4명이 충돌 없이 개발하고 단계적으로 합치기 위한 **"파트 간 책임 경계(Boundary), 입출력 바통 터치 순서, 단계별 통합 구조"**를 정의합니다.
> - **중요 원칙**: 이 문서는 **파트 간 약속(입출력·좌표계·물리 한계선)만 고정**합니다. 각 파트 폴더 내부를 노드 몇 개로 쪼갤지, 어떤 세부 알고리즘을 쓸지는 **담당 팀원이 직접 조사·선택해 결정**합니다.

---

## 1. 무엇을 팀 공통으로 고정하고, 무엇을 담당자 자율에 맡기는가?

9일 단기 로보틱스 스프린트에서 모든 내부 구현까지 리드가 고정하면 에셋/물리 변수 앞에서 유연성이 떨어지고, 반대로 큰 4등분만 하고 경계를 안 정하면 통합 날 좌표계·치수 불일치로 합쳐지지 않습니다. 따라서 아래 기준으로 운영합니다.

| 구분 | 팀 공통 합의·고정 사항 (Tight — 파트 간 인터페이스 약속) | 파트 담당자 자율 결정 사항 (Loose — 담당자 주도 조사·선택) |
| :--- | :--- | :--- |
| **Part 1**<br>월드·로봇·브리지 | • 에셋 확정 후 호수 기준 좌표 및 로봇 외형/트레이 제원 공유<br>• `arm_robot/*`, `tray_robot/*` 토픽·TF 프레임 이름<br>• 트레이 적재 센서 및 1차 배출 서비스 인터페이스 | • 사용할 모바일 베이스·트레이·복도 에셋 선정 및 조립 방식<br>• 스폰/디스폰/파지보조 구현 방식(OmniGraph vs Script) |
| **Part 2**<br>주행·총괄 제어 | • 외부 호출/알림 토픽 및 타 파트 서비스 호출 규격(`04_ICD`)<br>• 2대 로봇 이동 순서 및 적재 시 두 로봇 정렬(도킹) 시퀀스<br>• 작업 큐 및 적재 카운트 상태 전이 흐름 | • 주행 방식 선택(Nav2 vs Waypoint 주행기 등)<br>• 근접 정밀 진입 및 도킹 제어 알고리즘<br>• 내부 노드를 단일 노드로 짤지 기능별로 분리할지 여부 |
| **Part 3**<br>카메라 비전 인지 | • `DetectTrash.srv` 요청/응답 규격 준수<br>• 반환 좌표계(`map` 및 `arm_base_link`) 및 미터(`m`) 단위 일치<br>• 현관문 반경(`1.2m`) 밖 객체 및 택배 상자 배제 조건 | • 인식 모델 선택(색상+Depth 클러스터링 vs YOLOv8/11 등)<br>• 학습 데이터 구성 방식(Replicator 합성 비율 등)<br>• Depth 노이즈 제거 및 다중 프레임 필터링 기법 |
| **Part 4**<br>로봇팔·배출 제어 | • `PickTrash.srv` 및 2차 `unload_tray` 규격 준수<br>• 주행 중 로봇팔 안전 접힘(`TUCK`) 보장<br>• 고정 각도 투하 금지 → 실시간 `tray_drop_slot` TF 기준 적재 | • 역기구학/모션 방식(해석적 IK vs Lula IK vs RMPflow 등)<br>• 그리퍼 파지 깊이·속도 프로파일 및 재시도 세부 궤적<br>• 2차 고도화 시 트레이 틸팅 각도 및 복귀 시퀀스 |

---

## 2. 파트별 기능 단위(Logical Units) 및 권장 구현 옵션

아래 `U1 ~ U4` 단위는 각 담당자가 개발 범위를 빠짐없이 챙기기 위한 **논리적 기능 체크리스트**입니다. (하나의 ROS 2 노드에 합쳐 구현해도 되고, 여러 노드로 분리해도 무방합니다.)

### Part 1 (`assets/`, `isaac_sim/`) — 물리 환경 및 시뮬레이션 입출력 계층
- **`U1-1. 공간 및 대상물 구성`**: 단층 복도(대기소·호수 문·집하장), 일상 장애물(택배 등), 원점·크기·물리가 정규화된 쓰레기봉투 에셋 준비
- **`U1-2. 듀얼 로봇 조립 및 ROS 브리지`**: `Arm AMR`(베이스+팔+그리퍼+손목 카메라+LiDAR)과 `Tray AMR`(베이스+적재 트레이+LiDAR)의 구동/센서/TF 브리지 구성
- **`U1-3. 시뮬레이션 이벤트 보조`**: 트레이 적재 감지(`/echo_trash/tray_item_added`), 대면 투입용 스폰 유틸, 1차 집하장 디스폰(`/echo_trash/unload_tray`), 필요시 그리퍼 파지 부착 보조

### Part 2 (`src/part2_nav_coordinator/`) — 기동 제어 및 시나리오 오케스트레이션 계층
- **`U2-1. 동적 배차 큐 & 공간 레지스트리`**: 호수 호출 수신, 큐 병합, 적재량(`load_count`) 관리, 호수별 주요 지점(`Pre-Stop`, `문 중심`, `안전 대기점`, `집하장`) 좌표 관리
- **`U2-2. 2대 로봇 복도 이동 제어`**: 좁은 복도에서 두 로봇이 서로 길을 막지 않도록 순차/간격 이동 제어 *(옵션: 멀티 Nav2 스택 / 1차 프로토타입용 웨이포인트 주행기)*
- **`U2-3. 근접 정렬 & 적재 랑데부(Rendezvous)`**: 쓰레기 앞 `0.55m` 정밀 정차(Costmap 간섭 우회), 적재 시 `Tray AMR`을 팔 작업 반경 내로 도킹, 대면 전환 시 문 열림 반경(`0.9m`) 밖 안전 배치
- **`U2-4. 메인 시나리오 상태머신(FSM)`**: 스캔 → 비대면 파지/적재 → 실패·미감지 시 대면 전환 및 알림/타임아웃 → 만차/잔여 호출 판단 → 배출/복귀 지휘

### Part 3 (`src/part3_perception/`) — 객체 판별 및 3D 공간 좌표 계층
- **`U3-1. 쓰레기봉투 검출 및 비수거 물품 배제`**: 봉투와 택배 상자 등 일상 장애물 구분 *(옵션: 1단계 빠른 통합용 RGB 색상+바닥면 Depth 분리 → 2단계 YOLO 모델 적용)*
- **`U3-2. 3D 좌표 복원 및 TF 변환`**: 픽셀 + Depth + `CameraInfo`로 3D 점을 구한 뒤 `target_frame`(`map` 또는 `arm_base_link`)으로 TF 변환
- **`U3-3. 호수 영역(ROI) 필터 및 스캔 응답`**: 대상 호수 현관문 반경(`1.2m`) 내부 객체만 유효 타겟으로 확정해 `DetectTrash.srv` 응답

### Part 4 (`src/part4_manipulation/`) — 매니퓰레이션 및 적재/하차 계층
- **`U4-1. 안전 자세 및 무충돌 파지 모션`**: 주행 시 `TUCK` 자세 유지, 파지 시 상단 안전 고도 경유 → 수직 하강 → 그리퍼 파지 → 리프트 *(옵션: 수식 IK / Lula IK / 모션 플래너)*
- **`U4-2. 상대 TF 기반 동적 트레이 적재`**: 두 로봇의 정차 오차를 보정하기 위해 `arm_base_link ← tray_drop_slot_N` 실시간 TF를 읽어 빈 슬롯 상단에 투하 (`PickTrash.srv`)
- **`U4-3. 트레이 틸팅 물리 배출 (2차 고도화)`**: 집하장에서 `Tray AMR`의 틸트 관절을 구동해 적재물 일괄 투하 후 원위치 복귀

---

## 3. 시스템 경계 및 인터페이스 배선도 (Black-Box Contract Diagram)

각 파트의 내부 구현이 무엇이든 아래 실선 인터페이스(`04_ICD_TEMPLATE.md` 기준)만 일치하면 언제든 결합됩니다.

```mermaid
flowchart TB
    subgraph EXT["외부 트리거 및 상태 출력"]
        CALL["세대 호출 (/echo_trash/call_room)"]
        ALERT["대면 안내 (/echo_trash/arrival_alert)"]
    end

    subgraph P2["Part 2: 기동 및 총괄 지휘 (내부 구현 자율)"]
        U2_Q["U2-1. 작업 큐 / 호수 좌표 / 적재량"]
        U2_FSM["U2-4. 시나리오 총괄 FSM"]
        U2_NAV["U2-2 & U2-3. 복도 주행 + 근접 정렬/도킹"]
        U2_Q <--> U2_FSM
        U2_FSM <--> U2_NAV
    end

    subgraph P3["Part 3: 비전 인지 (내부 모델 자율)"]
        U3_PIPE["U3-1~3. 봉투 판별 + ROI 필터 + 3D TF 변환"]
    end

    subgraph P4["Part 4: 매니퓰레이션 (내부 IK/궤적 자율)"]
        U4_PICK["U4-1 & U4-2. 수직 파지 + 실시간 TF 슬롯 적재"]
        U4_TILT["U4-3. 트레이 틸팅 배출 (2차)"]
    end

    subgraph P1["Part 1: Isaac Sim 환경 및 브리지"]
        U1_SIM["U1-1 & U1-2. 복도 월드 + Arm AMR / Tray AMR 브리지"]
        U1_EVT["U1-3. 트레이 감지 센서 + 스폰/디스폰/파지보조"]
    end

    CALL --> U2_Q
    U2_FSM --> ALERT

    U2_NAV -- "/arm_robot/cmd_vel, /tray_robot/cmd_vel" --> U1_SIM
    U1_SIM -- "/clock, /tf, odom, scan" --> U2_NAV

    U1_SIM -- "wrist_camera rgb, depth, camera_info, /tf" --> U3_PIPE
    U2_FSM -- "Service: /echo_trash/detect_trash" --> U3_PIPE

    U2_FSM -- "Service: /echo_trash/pick_and_load" --> U4_PICK
    U1_SIM -- "TF: arm_base_link <-> tray_drop_slot_N" --> U4_PICK
    U4_PICK -- "Arm & Gripper Joint 명령" --> U1_SIM

    U1_EVT -- "Topic: /echo_trash/tray_item_added" --> U2_FSM
    U2_FSM -- "Service: /echo_trash/unload_tray (1차 디스폰)" --> U1_EVT
    U2_FSM -. "Service: /echo_trash/unload_tray (2차 틸팅)" .-> U4_TILT
    U4_TILT -. "Tray Tilt Joint 명령" .-> U1_SIM
```

---

## 4. 시나리오 실행 및 파트 간 바통 터치 플로우차트

단순 상태 나열이 아니라 **2대 로봇의 물리적 위치 교대**와 **2단계 좌표 스캔(`map` → `arm_base_link`)**을 반영한 실제 실행 흐름입니다.

```mermaid
flowchart TD
    IDLE(["대기소 대기: Arm TUCK 고정 / 두 로봇 IDLE"]) --> CALL_RX["[P2: U2-1] 호출 수신 -> 작업 큐 병합"]
    CALL_RX --> MOVE_PRE["[P2: U2-2 -> P1] 순차 주행: Arm AMR은 호수 1.4m Pre-Stop, Tray AMR은 후방 대기점 정차"]

    MOVE_PRE --> SCAN_FAR["[P2 -> P3] 1차 원거리 스캔 요청 (target_frame = map)"]
    SCAN_FAR --> FILTER_ROI["[P3] 택배 배제 + 현관 1.2m ROI 판정 + map 기준 봉투 좌표 반환"]
    FILTER_ROI --> FOUND{"쓰레기봉투 존재?"}

    %% 비대면 수거 경로
    FOUND -- "예 (비대면 수거)" --> DOCK_BOTH["[P2: U2-3] 근접 배치: Arm AMR 봉투 0.55m 앞 정렬 + Tray AMR 측후방 적재 반경 도킹"]
    DOCK_BOTH --> SCAN_NEAR["[P2 -> P3] 2차 근접 재스캔 요청 (target_frame = arm_base_link)"]
    SCAN_NEAR --> PICK_CALL["[P2 -> P4] 파지 및 슬롯 적재 요청 (pick_and_load)"]
    PICK_CALL --> PICK_RUN["[P4 -> P1] 상단 경유 수직 파지 -> 리프트 -> 실시간 TF로 Tray 슬롯 상단 이동 및 투하 -> TUCK 복귀"]
    PICK_RUN --> SENSE_AUTO{"[P1 -> P2] tray_item_added 감지?"}

    SENSE_AUTO -- "실패 (최대 1회 재시도 후 미감지)" --> SWAP_SAFE["[P4 / P2] Arm TUCK 확인 후 Arm AMR 비켜섬"]
    FOUND -- "아니오 (대면 전환)" --> SWAP_SAFE

    %% 대면 수거 경로
    SWAP_SAFE --> TRAY_SAFE["[P2: U2-3] Tray AMR을 문 열림 반경(0.9m) 밖 안전 위치에 정차"]
    TRAY_SAFE --> WAIT_USER["[P2] arrival_alert 발행 및 타이머 대기"]
    WAIT_USER --> SENSE_MAN{"[P1 -> P2] 트레이 센서 감지 (스폰/투입)?"}

    SENSE_MAN -- "감지됨" --> ADD_CNT["[P2: U2-1] 적재량 +1"]
    SENSE_AUTO -- "성공" --> ADD_CNT

    ADD_CNT --> IS_FULL{"적재량 == max_capacity?"}
    SENSE_MAN -- "타임아웃 (부재중)" --> HAS_NEXT{"작업 큐에 잔여 호수 존재?"}
    IS_FULL -- "여유 있음" --> HAS_NEXT

    HAS_NEXT -- "예 (다음 호수 이동)" --> MOVE_PRE
    HAS_NEXT -- "아니오 & 적재량 == 0" --> GO_HOME["[P2] 두 로봇 대기소 복귀"]

    %% 배출 경로
    IS_FULL -- "만차" --> GO_DUMP["[P2] Tray AMR 집하장 이동 (Arm AMR 대기 위치 이동)"]
    HAS_NEXT -- "아니오 & 적재량 > 0" --> GO_DUMP
    GO_DUMP --> DO_UNLOAD["[P2 -> P1 또는 P4] unload_tray 실행 (1차: 디스폰 / 2차: 트레이 틸팅)"]
    DO_UNLOAD --> CLR_CNT["[P2] 적재량 0 초기화"]
    CLR_CNT --> MORE_CALL{"배출 중 신규 호출 유입?"}
    MORE_CALL -- "예" --> MOVE_PRE
    MORE_CALL -- "아니오" --> GO_HOME
```

---

## 5. 단독 → 공유 페어(Pair) → 최종 통합의 3단계 합류 파이프라인

현장의 **MSI 노트북 2대(`MSI #1`, `MSI #2`) 물리 구성**을 그대로 활용해, 4명이 처음부터 한꺼번에 부딪히지 않고 **결합도가 높은 2인 페어끼리 먼저 부분 통합**한 뒤 최종 합류합니다.

```mermaid
flowchart LR
    subgraph S1["Stage 1: 파트별 단독 검증 (Mock 기반)"]
        P1_SOLO["Part 1 단독: 복도 + 2대 로봇 USD 및 토픽/센서 확인"]
        P2_SOLO["Part 2 단독: Mock 서비스로 큐/FSM 및 2대 주행 검증"]
        P3_SOLO["Part 3 단독: 샘플 카메라 영상으로 봉투 3D 좌표 검증"]
        P4_SOLO["Part 4 단독: 수동 좌표 입력으로 파지 및 TF 슬롯 투하 검증"]
    end

    subgraph S2["Stage 2: 2인 공유 페어 중간 통합 (MSI 2대 분담)"]
        PAIR_A["페어 A (MSI #1, DOMAIN 11): P1 + P2 기동·월드 결합 (복도 주행 -> 도킹 -> 대면 센서 -> 집하장 배출 루프 완주)"]
        PAIR_B["페어 B (MSI #2, DOMAIN 12): P3 + P4 눈·손 결합 (정지 상태 카메라 인식 -> 파지 -> 옆 Tray 슬롯 적재 완주)"]
    end

    subgraph S3["Stage 3: 4인 전체 E2E 통합 (동일 DOMAIN)"]
        FINAL["전체 시스템 결합 (D5 1차 관통 -> D7 2차 고도화): 페어 A 주행/도킹 루프 + 페어 B 인식/파지 모듈 합류"]
    end

    P1_SOLO --> PAIR_A
    P2_SOLO --> PAIR_A
    P1_SOLO -. "로봇/트레이 치수 동일 USD 공유" .-> PAIR_B
    P3_SOLO --> PAIR_B
    P4_SOLO --> PAIR_B
    PAIR_A --> FINAL
    PAIR_B --> FINAL
```
