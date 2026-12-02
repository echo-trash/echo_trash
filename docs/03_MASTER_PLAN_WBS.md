# 03. Master Schedule & 4-Person WBS (~2026-12-04 마감)

## 1. 일차별 마일스톤 (9일 스프린트)

> **핵심 원칙 (`07_EXECUTION_PLAN_AND_CRITICAL_PATH.md` 연동)**:
> 1. 마지막 날 처음 합치면 반드시 실패합니다. **D3~D4에 2인 페어(MSI #1: `P1+P2`, MSI #2: `P3+P4`) 중간 통합**을 거친 뒤, **11/30(월)에 Baseline 기능으로 전체 루프(E2E)를 먼저 관통**시킵니다.
> 2. 초반 대기 병목을 없애기 위해 복도 디테일 꾸미기보다 **빈 평지 위 2대 로봇 프로토타입 조립(Gate 1)**과 **`common_interfaces` 빌드 배포(Gate 2)**를 최우선 처리합니다.

| 일자 | 단계 (Gate) | 핵심 목표 |
| :--- | :--- | :--- |
| **D1: 11/26 (목)** | **킥오프 & 설계 기준 동결** | • 2대 분리형(`Arm AMR` + `Tray AMR`) 확정, 실물 기준 치수(복도 `1.8~2.0m`, 문 `0.9m`, 10~20L 봉투) 공유<br>• `04_ICD_TEMPLATE.md` 및 `06`·`07` 아키텍처/크리티컬 패스 기준 합의 |
| **D2: 11/27 (금)** | **Gate 1·2: 로봇 조립 & ICD 개통** | • **[Gate 1]** 빈 평지 위 `Arm AMR` + `Tray AMR` 1차 프로토타입 조립 및 팔 도달·카메라 화각 확인<br>• **[Gate 2]** `src/common_interfaces`(`.srv`) 실제 코드 빌드 배포 및 각 파트 Mock 노드 통신 개통 |
| **D3~D4: 11/28~29 (토·일)** | **Gate 3: 단위 구현 & 2인 페어 통합** | • **[페어 A — MSI #1: P1+P2]** `1.8~2.0m` 복도 기본 뼈대 + 2대 순차 이동·도킹 + 트레이 센서·디스폰 완주<br>• **[페어 B — MSI #2: P3+P4]** 정지 상태 카메라 인식(`map`/`arm_base_link`) ➔ 수직 파지 ➔ 실시간 TF 트레이 적재 완주 |
| **D5: 11/30 (월)** | **Gate 4: 1차 E2E 통합 (필수 관문)** | • **단층 복도 첫 4인 전체 완주** (`호출 → 2대 주행 → 1·2차 스캔 → 파지/대면 → 집하장 디스폰 → 복귀`)<br>• 지연 요소 발생 시 즉시 Baseline 우회(Waypoint 주행 / 색상+Depth / 부착보조 파지)로 일정 방어 |
| **D6: 12/01 (화)** | **시나리오 분기 & 예외 안정화** | • 비대면 파지 / 대면 센서 투입 / 파지 실패 시 안전 후퇴(`0.9m` 밖) / 운행 중 추가 호출 / 만차 직행 검증 |
| **D7: 12/02 (수)** | **Gate 5: 2차 고도화 합류** | • 병렬 트랙 고도화분 합류 (YOLO 합성데이터 모델, 복도 디테일, **`Tray AMR` 트레이 틸팅 물리 배출**) |
| **D8: 12/03 (목)** | **코드 동결 & 데모 리허설** | • 파라미터 고정, 연속 완주 테스트, 시연 영상 촬영 및 발표 자료 완성 |
| **D9: 12/04 (금)** | **최종 마감 및 발표** | • 최종 점검 및 발표/제출 |

---

## 2. 파트별 상세 작업 범위 (WBS — 내부 구현 방식은 담당자 자율)

### Part 1. 월드 & 로봇 USD (`assets/`, `isaac_sim/`)
- [ ] P1-1 **[Gate 1 최우선]**: `Arm AMR`(베이스+`M0609`+그리퍼+전방 하향 카메라+LiDAR) 및 `Tray AMR`(베이스+`≤0.45m` 적재 트레이+LiDAR) 프로토타입 USD 조립
- [ ] P1-2 **[Gate 2]**: 2대 로봇 네임스페이스 분리(`/arm_robot/*`, `/tray_robot/*`) OmniGraph 브리지 및 `tray_drop_slot_1..3` TF 구성
- [ ] P1-3: 실물 규격 단층 아파트 복도(유효폭 `1.8~2.0m`, 호수문 폭 `0.9m`, 집하장, 대기소) 뼈대 USD 구성 및 호수 좌표 공유
- [ ] P1-4: 원점 정규화된 종량제 쓰레기봉투(10~20L급) 물리 세팅 및 복도 일상 장애물(SimReady 택배 상자 등) 배치
- [ ] P1-5: 트레이 적재 감지 센서(`/echo_trash/tray_item_added`), 대면 스폰/1차 디스폰(`/echo_trash/unload_tray`), 파지 부착 보조 구현

### Part 2. 주행 & 총괄 상태머신 (`src/part2_nav_coordinator/`)
- [ ] P2-1: 호수 번호 ↔ `(Pre-Stop 1.4m, 현관 중심, 문 반경 0.9m 밖 안전 대기점, 집하장)` 좌표 레지스트리 및 동적 호출 큐/적재 카운터 구현
- [ ] P2-2: 2대 로봇 복도 교착 방지용 **순차/간격 배차 주행** 구성 (Baseline Waypoint 또는 멀티 Nav2)
- [ ] P2-3: 봉투 전방 `0.55m` 근접 정밀 진입(Costmap 간섭 분리) 및 `Tray AMR` 적재 반경 도킹(`Rendezvous`) / 안전 후퇴 제어 구현
- [ ] P2-4: 메인 상태머신(Coordinator) 구현 (`1차 map 스캔` → `접근·도킹` → `2차 arm_base 재스캔` → `pick_and_load` / `대면 알림·타임아웃` → `unload_tray`)

### Part 3. 비전 인지 (`src/part3_perception/`)
- [ ] P3-1: `/arm_robot/wrist_camera/rgb/image_raw`, `/arm_robot/wrist_camera/depth/image_rect_raw`, `/arm_robot/wrist_camera/camera_info` (손목 D455) 동기화 구독 파이프라인 구현
- [ ] P3-2: 쓰레기봉투 검출 및 비수거 물품(택배 상자 등) 배제 구현 (1단계 색상+Depth 빠른 개통 → 2단계 Replicator 기반 YOLO 고도화)
- [ ] P3-3: Depth + `CameraInfo` 기반 3D 복원 및 요청된 `target_frame`(`map` 또는 `arm_base_link`)으로의 TF2 변환 구현
- [ ] P3-4: 호수 현관문 중심 반경(`1.2m`) 가상 ROI 필터링 및 `/echo_trash/detect_trash` 서비스 서버 응답 연결

### Part 4. 매니퓰레이션 (`src/part4_manipulation/`)
- [ ] P4-1: 주행 중 로봇팔 안전 접힘(`HOME/TUCK`) 유지 및 그리퍼 개폐 제어 구현
- [ ] P4-2: `arm_base_link` 기준 3D 목표 수신 시 상단 안전 고도 경유 → 수직 하강 → 파지 → 수직 리프트 모션 구현
- [ ] P4-3: 실시간 TF(`arm_base_link ← tray_drop_slot_1..3`) 조회로 두 로봇 정차 오차를 보정해 `Tray AMR` 빈 슬롯에 적재 (`/echo_trash/pick_and_load`, 최대 1회 재시도)
- [ ] P4-4: *(2차 고도화)* 집하 구역에서 `Tray AMR`의 `tray_tilt_joint` 구동 후 원위치 복귀 모션 구현
