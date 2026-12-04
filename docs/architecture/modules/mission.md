# 미션 모듈 (`echo_trash_mission`) — 기능 아키텍처 & 의사결정 문서

> **대상 패키지**: `src/echo_trash_mission/`  
> **핵심 노드**: `mission_runner` + 통합 실행 런치 `launch/echo_trash.launch.py`

---

## 1. 모듈 역할 및 책임 경계

미션 모듈은 **아파트 수거 서비스 전체 시나리오의 상위 두뇌(FSM)**로서, 주민 호출 큐 관리, 다중 봉투 상태 추적, 재배치/대면 수거 예외 복구, 만차 판단 및 집하장 복귀·배출 오케스트레이션을 담당합니다.

- **담당 범위**:
  - `/echo_trash/call_room` 동적 호출 수신 및 엘리베이터 근접 순(문 번호 내림차순 `3 → 2 → 1`) 큐 자동 정렬·병합
  - 한 호수 내 다중 봉투(`MAX_BAGS_PER_VISIT=4`) 순차 수거 및 재스캔 루프
  - 적재 무게(`/tray_robot/bin_weight`, 만차 `14.0 kg`) 모니터링 및 만차 시 중간 집하장 직행·배출 후 잔여 큐 재개
  - 파지 불가 시 M4 `REPOSITION` 재시도(최대 3회) 및 봉투 미감지·최종 실패 시 팔 안전 접기 + `[ADMIN_ALERT]` 기록 후 다음 호수 진행
  - 전체 시스템 통합 실행 런치(`ros2 launch echo_trash_mission echo_trash.launch.py`) 제공
- **비담당 범위**:
  - 딥러닝 인식(인지 모듈), 기구학/IK/충돌 계산(조작 모듈), 경로계획 알고리즘(Nav2)

---

## 2. 입출력 인터페이스 계약

| 방향 | 인터페이스 | 타입 | 설명 |
| :---: | :--- | :--- | :--- |
| **토픽 구독** | `/echo_trash/call_room` | `std_msgs/Int32` | 주민 호출 호수 (`1~3` 또는 `101~103`) 동적 큐 삽입 |
| **토픽 구독** | `/tray_robot/bin_weight`, `/tray_robot/bin_full` | `std_msgs/Float32`, `Bool` | 트레이 실시간 적재 무게 및 만차(`≥14 kg`) 감지 |
| **액션 클라이언트** | `/arm_robot/navigate_to_pose`, `/tray_robot/navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | Dual-AMR 동시 편대 주행 명령 |
| **서비스 클라이언트** | `/echo_trash/detect_trash` | `common_interfaces/srv/DetectTrash` | 문 앞 봉투 유무·3D 좌표·초기 파지 가능성 조회 |
| **서비스 클라이언트** | `/echo_trash/pick_and_load` | `common_interfaces/srv/PickTrash` | 파지·적재 실행 및 `suggested_base_pose` 수신 |
| **액션 클라이언트** | `/echo_trash/press_button` | `common_interfaces/action/PressButton` | 엘리베이터 버튼 조작 (층간 배출 옵션 활성화 시) |

---

## 3. 미션 FSM 기능 플로우차트

```mermaid
flowchart TD
    IDLE["IDLE (엘리베이터 앞 대기)"] -->|"호출 수신 (/echo_trash/call_room)"| QUEUE["작업 큐 내림차순 정렬\n(이동 중 신규 호출 동적 병합)"]
    QUEUE --> NAV["NAV_PRE_STOP\nArm+Tray 동시 편대 주행 → 1.4m 사전 정차"]
    NAV --> DET["DETECT_SCAN\n손목 D455 스캔 (/echo_trash/detect_trash)"]
    DET -->|"봉투 미감지 (초기 방문)"| SKIP["ADMIN_ALERT_SKIP\n팔 홈 복귀 + [ADMIN_ALERT] 기록 → 다음 호수"]
    DET -->|"봉투 미감지 (재스캔 완료)"| NEXT{"만차(≥14kg)\n또는 큐 소진?"}
    DET -->|"봉투 감지"| PICK["PICK_AND_LOAD\nvision_pick 파지 → Tray 적재"]
    PICK -->|"성공"| WEIGHT{"트레이 만차?\n(≥14.0 kg)"}
    PICK -->|"실패 + suggested_base_pose"| REPOS["REPOSITION\n팔 접기 → cmd_vel 미세 재배치 (최대 3회)"]
    REPOS --> PICK
    PICK -->|"최종 실패"| SKIP
    WEIGHT -->|"여유 있음"| DET
    WEIGHT -->|"만차 도달"| DUMP["RETURN_AND_DUMP\n집하장 직행·배출 (잔여 큐 유지)"]
    SKIP --> NEXT
    NEXT -->|"잔여 큐 있음"| QUEUE
    NEXT -->|"큐 소진"| DUMP
    DUMP -->|"잔여 큐 있음"| QUEUE
    DUMP -->|"완료"| IDLE
```

---

## 4. 설계 진화 & 의사결정 기록 (ADR)

| # | 문제 / 한계 | 검토 대안 | 근거 | 최종 결정 | 개선 결과 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **ADR-MS1** | 초기 단순 스크립트(`run_full_scenario.py`)가 프로세스 생명주기를 수동 관리해 종료·인자 통일 어려움 | 파이썬 래퍼 유지 vs ROS 2 표준 Launch 전환 | 커밋 `6ac7c82`, `d928ef0` | **`echo_trash.launch.py` ROS 2 표준 런치로 일원화 + `vision_model` 단일 인자 통합** | 한 줄 명령으로 전 스택 기동·종료, 모델·신뢰도 전역 통일 |
| **ADR-MS2** | 한 호수에 봉투가 2~3개 놓이거나 수거 중 추가 호출이 들어올 때 단일 방문 가정으로 누락 발생 | 1호수 1봉투 고정 vs 재스캔 루프 + 동적 큐 병합 | WORKLOG 65 (`MAX_BAGS_PER_VISIT=4`, `FULL_KG=14.0`) | **파지 후 자동 재스캔 + 이동 중 호출 동적 병합 + 만차 시 중간 배출 후 복귀** | 다중 봉투·연속 호출 시나리오 완전 대응 |
| **ADR-MS3** | Nav2 목표 허용오차(8 cm) 이내 미세 재배치에서 Nav2가 움직이지 않는 현상 | Nav2 tolerance 축소 vs M4 재배치만 `cmd_vel` 직접 제어 | `mission_runner.py` 헤더 기록(12-01) | **장거리 이동은 Nav2, 수 cm 재배치(`REPOSITION`)는 `cmd_vel` 직접 제어로 이원화** | 미세 정차 오차 해소 및 파지 도달률 향상 |

---

## 5. 단독 테스트 및 발표용 시각화 산출

```bash
python3 src/echo_trash_mission/echo_trash_mission/tools/test_mission_fsm.py
```
- **산출물 (`docs/evidence/mission/`)**:
  - `mission_fsm_timeline.png` — 동적 호출·다중 봉투·재배치·만차 배출·대면 전환 전체 FSM 타임라인 및 트레이 적재 하중 그래프
  - `mission_fsm_report.json` / `mission_fsm_report.md`
