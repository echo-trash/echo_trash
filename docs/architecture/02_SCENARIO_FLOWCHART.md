# Echo Trash — 아파트 방문 수거 E2E 시나리오 플로우차트

> **대상 시나리오 (실제 구현 기준)**: 아파트 복도(101~103호) 자율 쓰레기 수거 — 동적 호출 병합, 다중 봉투 연속 파지, 도달 불가 시 M4 재배치, 미감지/실패 시 안전 스킵(`[ADMIN_ALERT]`), 만차 시 집하장(B1) 배출 후 잔여 큐 재개

---

## 1. 전체 서비스 E2E 플로우차트

```mermaid
flowchart TD
    START(["엘리베이터 앞 대기 (IDLE)"]) --> CALL["주민 호출 수신 (/echo_trash/call_room)\n예: 103호, 102호 (이동 중 추가 호출 동적 병합)"]
    CALL --> SORT["작업 큐 정렬\n(엘리베이터 근접 순: 103 → 102 → 101)"]
    SORT --> DRIVE["Arm + Tray 동시 편대 주행 (Dual Nav2)\n간격 제어: 1.00m 미만 정지 / 1.30m 초과 출발"]
    DRIVE --> ARRIVE["목표 호수 앞 정차\nTray는 Arm 뒤 0.85m 일렬 도킹"]
    ARRIVE --> SCAN["손목 D455 스캔 자세 전개\n→ 상주 인지 노드 추론 (RF-DETR-Nano)"]

    SCAN --> FOUND{"trash_bag 감지?\n(택배·소화기·자전거 배제)"}
    FOUND -->|"미감지 (초기 방문)"| SKIP["팔 안전 접기 + [ADMIN_ALERT] 기록\n→ 다음 호수 / 복귀 분기"]
    FOUND -->|"미감지 (재스캔 완료)"| STOW["구역 비어있음 확인 → 팔 1회 홈 복귀"] --> CHECK_Q{"트레이 만차(≥14kg)\n또는 잔여 큐?"}

    FOUND -->|"감지 (3D 월드좌표 확보)"| PICK["인프로세스 vision_pick 실행\n1) 상주 인지 노드 마스크 추출\n2) 2D PCA 파지 중심·단축 Yaw 산출\n3) M0609 IK + 충돌 검사 (90°→75°→60°)"]
    PICK --> PICK_OK{"파지·적재 성공?\n(힘 피드백 유지 제어)"}

    PICK_OK -->|"성공 (+무게 확인)"| FULL{"트레이 만차?\n(bin_weight ≥ 14.0 kg)"}
    PICK_OK -->|"IK 도달 불가\n+ M4 suggested_base_pose"| REPOS{"재배치 횟수 < 3?"}
    REPOS -->|"Yes"| MOVE_REPOS["팔 안전 접기 → cmd_vel 미세 재배치\n(M4 제안 자세로 이동·정렬)"] --> PICK
    REPOS -->|"No (최종 실패)"| SKIP

    FULL -->|"여유 있음"| SCAN
    FULL -->|"만차 도달"| DUMP["팔 홈 복귀 → 집하장(B1) 직행·배출\n(잔여 큐는 유지)"]

    SKIP --> CHECK_Q
    CHECK_Q -->|"잔여 큐 있음"| SORT
    CHECK_Q -->|"큐 소진"| DUMP
    DUMP -->|"잔여 큐 있음"| SORT
    DUMP -->|"모든 호출 완료"| START
```

---

## 2. 호수 1곳 수거 시 모듈 간 시퀀스 다이어그램

```mermaid
sequenceDiagram
    actor Resident as 주민 (call_button_ui)
    participant Mission as mission_runner
    participant Nav2 as Dual Nav2 (Arm/Tray)
    participant Adapter as isaac_sim_adapter<br/>(+ in-proc vision_pick)
    participant Perc as echo_trash_perception_node<br/>(RF-DETR-Nano 상주)
    participant Sim as NVIDIA Isaac Sim

    Resident->>Mission: /echo_trash/call_room (103)
    Mission->>Nav2: NavigateToPose (Arm Pre-Stop + Tray 0.85m)
    Nav2->>Sim: /arm_robot/cmd_vel, /tray_robot/cmd_vel
    Nav2-->>Mission: 도착 완료 (SUCCEEDED)

    Mission->>Adapter: DetectTrash(room=103, frame="map")
    Adapter->>Sim: 손목 스캔 자세 이동 (wrist_scan)
    Adapter->>Perc: InferPerception(mode="detect_3d")
    Sim-->>Perc: /arm_robot/wrist_camera/{rgb, depth, info}
    Perc-->>Adapter: world_xy, pts_world 반환
    Adapter-->>Mission: detected=True, target(x, y, z)

    Mission->>Adapter: PickTrash(target_xy, slot=0)
    Adapter->>Sim: M1 관측 촬영 (isaac_pick_job)
    Adapter->>Perc: InferPerception(mode="segment_frames")
    Perc-->>Adapter: 마스크 + 3D 점군 반환
    Adapter->>Sim: M3 2D PCA → M5 3단계 IK → 파지(힘유지) → Tray 적재
    Adapter-->>Mission: success=True (또는 need_reposition + suggested_base_pose)

    Mission->>Adapter: DetectTrash (다중 봉투 재스캔)
    Adapter->>Perc: InferPerception(mode="detect_3d")
    Perc-->>Adapter: detected=False (구역 비어있음)
    Mission->>Nav2: 다음 호출 호수 또는 집하장 복귀
```

---

## 3. 예외 상황 및 안전 복구 정책 요약 (실제 구현 기준)

| 예외 상황 | 감지 조건 | 복구 동작 |
| :--- | :--- | :--- |
| **비쓰레기 물체 존재** | `parcel_box`, `fire_extinguisher`, `bicycle`만 감지 | `trash_bag` 외 클래스 무시 → 오파지 원천 차단 |
| **봉투 미감지** | `conf >= 0.70`인 `trash_bag` 없음 | 팔 홈 복귀 후 `[ADMIN_ALERT]` 기록 → 다음 호출 호수 이동 또는 복귀 |
| **도달 불가 / 벽·상판 충돌** | `90°→75°→60°` 3단계 IK 모두 실패 | 팔 안전 접기 → M4 `suggested_base_pose` 기반 `cmd_vel` 미세 재배치(최대 3회) |
| **최종 파지 실패** | 재배치 3회 소진 또는 적재 무게 미증가 | 안전하게 팔 홈 복귀 후 `[ADMIN_ALERT]` 기록 → 다음 호수로 진행 (무한 루프 방지) |
| **수거 중 트레이 만차** | `/tray_robot/bin_weight >= 14.0 kg` 또는 `bin_full` | 잔여 호출 큐를 유지한 채 집하장 직행·배출 후 미방문 호수로 자동 복귀 |
| **이동 중 추가 호출** | 주행 중 `/echo_trash/call_room` 신규 수신 | 큐에 동적 병합·재정렬 (더 가까운 호수면 즉시 목표 갱신) |
