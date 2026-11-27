# Tray AMR(수거 바구니 + 무게 센서) 제작 작업 기록

> 발표 자료(PPT) 작성용 기록입니다. 각 항목은 **문제 → 원인 → 해결 → 결과 수치** 순서로 적었습니다.
> 브랜치: `junhyuk` · 담당: Part 1 (월드 & 로봇 USD) · 환경: Ubuntu 24.04 / Isaac Sim 5.1.0 / ROS 2 Jazzy
> Arm AMR 기록은 `../mobile_manipulator/WORKLOG.md`

---

## 0. 한눈에 보기 (현재 상태)

| 검증 | 결과 | 비고 |
|---|---|---|
| 빌드 `build_tray_amr.py` | 경고 0 | 2026-11-27, 하중 경로·충돌체 겹침·절대경로 자동 검사 |
| 무게 `test_weight.py` | 3차: 1~5번 PASS, 6번 종료 → 4차 재실행 중 | 5·6번 항목 |
| 주행 / 센서 테스트 | 아직 안 함 | |

---

## 1. 설계 — Arm AMR 에서 팔을 빼고 바구니 + 무게 센서 (2026-11-27)

- 같은 Ranger Mini 차체·주행 그래프·브레이크·cmd_vel 타임아웃·LiDAR·전방 카메라 재사용 (Arm AMR 파일은 읽기만)
- 이름은 ICD 기준: `/tray_robot/*`, TF `tray_robot/odom → tray_robot/base_link → tray_link`
  - 카메라는 Arm AMR(`/camera/...`)과 겹치지 않게 `/tray_robot/camera/...`, `/clock` 은 Tray 에서 발행 안 함
  - ⚠ `/tray_robot/bin_weight`(Float32 kg), `/tray_robot/bin_full`(Bool) 은 ICD 미기재 → 팀장 합의 필요
  - ICD 기존 `/echo_trash/tray_item_added` 를 무게 증가로 발행 (SR-06 '트레이 센서 감지')
- 하중 경로: 바구니 ─Fixed→ 측정판 ─**load_cell_joint**→ 센서 본체 ─Fixed→ 받침대 ─Fixed→ 차체
- 치수: 받침대 0.12 m (기둥 간격은 Arm AMR 과 같은 0.35 m → LiDAR 사각지대 동일), 센서 두께 0.03 m,
  바구니 0.70 × 0.50 × 0.35 m / 3 kg / 내부 111 L, 바구니 바닥 z 0.48 m · 윗면 0.83 m (base_link 기준)
- 팀 결정: 봉투 1개 **5 kg**, 만재 = **3개 (15 kg)** → 만재 기준 14 kg(오차 여유 1 kg), 해제 13.5 kg 미만

## 2. 문제: 무게가 계속 0 kg, ROS 토픽도 안 나옴 (1차 테스트)

- **원인**: 무게 센서 노드가 로봇을 절대경로 `/tray_amr/base_link` 로 찾음 → 테스트·복도맵에서는 로봇이 `/World/tray_amr` 아래라 못 찾음 (`Pattern '/tray_amr/base_link' did not match any rigid bodies`)
- **해결**: 노드 자기 위치(`<로봇>/ROS_Sensors/WeightSensor`)에서 로봇 루트를 거슬러 찾도록 변경 (브레이크 노드와 같은 방식) → 어느 경로에 붙여도 동작
- **결과 (2차 테스트)**

  | 항목 | 측정 | 기대 |
  |---|---|---|
  | 관절 반력 (빈 바구니 + 측정판) | 41.21 N = 4.201 kg | 4.2 kg |
  | 영점 | 0.000 kg | 0 |
  | 봉투 1 / 2 / 3 / 4개 | 5.002 / 9.999 / 14.998 / 20.005 kg | 5 / 10 / 15 / 20 |
  | 만재 | 1·2개 False, 3·4개 True | 3개부터 True |
  | 적재 감지 토픽 | 봉투마다 1회 | 1회 |
  | 적재 주행 중 / 정지 후 | 19.88~20.11 / 19.999 kg | 20 |
  | 적재한 채 재시작 | 19.997 kg (자동 영점 안 함) | 20 |

## 3. 문제: 봉투를 디스폰하면 무게가 19.99 kg 에서 굳음 (+ 브레이크 노드 에러)

- **원인**: 재생 중 prim 을 삭제하면 Isaac 이 공유하는 물리 텐서 뷰가 무효화됨 (`Simulation view object is invalidated`) → 다음 Play 전까지 다시 안 만들어짐
  - 무게 센서: 무효 뷰를 'Stop 상태'로 보고 계산 중단 → 마지막 값 유지
  - 바퀴 브레이크(Arm AMR 과 공용 `wheel_brake_script.py`): 같은 에러가 매 프레임 발생 → 디스폰 뒤 브레이크 해제가 안 될 위험
  - 1차 프로토타입 하차 방식이 '집하장 도착 시 디스폰'이라 시나리오에 직접 걸리는 문제
- **해결 (무게 센서)**: 공유 뷰가 무효이고 재생 중이면 노드가 직접 새 뷰를 만들어 계속 측정. 필터·만재·기준선 상태는 유지
- **해결 (브레이크)**: 공용 `wheel_brake_script.py` 수정 (같은 방식 + 브레이크 상태 유지) → Arm AMR 도 재빌드·재시험 (`../mobile_manipulator/WORKLOG.md` 13번)
- 테스트에 '6. 디스폰 후 주행 가능' 항목 추가
- 결과: 3차 테스트 후 기록

## 4. 테스트 봉투를 박스 → 팀 봉투 에셋으로 교체 (2026-11-27)

- `main` 병합으로 받은 `assets/props/trashbag_2k.gltf/trashbag_tier1_sdf.usd` 사용 (강체 + SDF 메쉬 충돌, 0.235 × 0.206 × 0.256 m)
- 질량은 테스트 씬에서만 5 kg 으로 덮어씀 (에셋 원본 1.2 kg 은 그대로, 다른 팀원 실험에 영향 없음)
- **3차 테스트 결과 (2026-11-27 13:02)**: 1~5번 전부 PASS, 6번에서 종료

  | 항목 | 측정 | 기대 |
  |---|---|---|
  | 관절 반력 / 영점 | 41.21 N = 4.201 kg / 0.000 kg | 4.2 / 0 |
  | 봉투 1 / 2 / 3 / 4개 | 4.982 / 9.950 / 14.931 / 19.896 kg | 5 / 10 / 15 / 20 (±0.3) |
  | 만재 · 적재 감지 | 3개부터 True · 봉투마다 1회 | 동일 |
  | 적재 주행 후 / 재시작 후 | 19.897 / 19.898 kg | 20 |
  | 봉투 디스폰 후 | -0.003 kg, 만재 False → **3번 문제(값 굳음) 해결 확인** | 0 |
  | 디스폰 후 주행 | 실패 — Ranger 원본 주행 노드가 무효 뷰로 멈춤 + 시험 스크립트 종료 (5번) | |

## 5. 문제: 재생 중 봉투를 삭제하면 로봇 주행이 멈춤

- **원인**: 재생 중 prim 삭제 → Isaac 공유 물리 뷰 무효화. 우리 노드(무게·브레이크)는 새 뷰를 만들어 복구되지만,
  Ranger 원본 주행 노드(`articulation_controller`, Isaac 기본 노드)는 복구 못 함 (`getDofPositionTargets` 에러 6초간 488회)
  → 같은 장면의 **Arm AMR 주행도 같이 멈춤** (공유 뷰는 장면 전체가 하나)
- **해결**: 재생 중 강체 prim 을 삭제하지 않는다. 하차 = 봉투를 맵 밖 보관 위치(`BAG_STORAGE_XY` = (-20, 20) m)로 이동
  - 봉투만 옮기고 로봇은 실제 물리로 움직임. 바구니에서 빠지면 무게가 0 이 되는 것은 동일하게 검증
  - `test_weight.py` 5번을 삭제 → 이동으로 변경, 6번에 '정지 후 브레이크 걸림' 항목 추가
  - ⚠ Part 2(집하장 처리) 공유 필요: 디스폰은 '삭제' 대신 '보관 위치로 이동' 또는 '일시정지 상태에서 삭제'

## 6. 문제: GUI 에서 봉투 3개 → 무게 흔들림 13.1~13.4 kg, 로봇 3 cm 밀림 (2026-11-27)

- GUI 확인 (새 장면 + 기본 GroundPlane + Tray 참조): 빈 바구니 0.005 kg, 1개 4.93, 2개 9.91 kg 정상. 3개째에 14.19 → 13.1~13.4 kg 로 흔들리며 만재 해제
- **원인**: 바퀴 브레이크가 한 번도 걸리지 않음 — ScriptNode 이름 섞임 (`../mobile_manipulator/WORKLOG.md` 14번)
- **해결**: 스크립트 4개 이름 접두어 + 노드별 상태로 수정 → Arm·Tray 재빌드
- 참고: GUI 에서 ScriptNode 는 `/app/omni.graph.scriptnode/opt_in` 이 켜져 있어야 실행됨 (파일 열 때 팝업에서 허용). 꺼져 있으면 무게·브레이크·타임아웃·LiDAR 조립기가 모두 멈춤
- 참고: 바닥을 `Cube` + 콜라이더로 만들면 로봇이 Play 직후 기울어 뒤집힘 → `GroundPlane` 사용
- 결과: 4차 테스트 후 기록

---

## 7. 적재 한도 초과 시 주행 차단 (인터록) + 엘리베이터 앞 스폰 (2026-11-27)
- **요구**: 정한 한도를 넘으면 Nav2 로 목표를 찍어도 움직이지 않아야 함 (나중에 "시작 위치 복귀"로 바꿀 예정).
- **해결**: ScriptNode `load_interlock`(`load_interlock_script.py`)을 cmd_vel 경로에 추가. 순서 watchdog → interlock → 조향.
  무게 센서 `full` 이 True 면 Linear X/Y·Angular Z 를 0 으로 바꿔 Ranger 조향 노드에 넘김. 센서를 못 찾으면 차단하지 않음.
  `tray_config.LOAD_INTERLOCK_ENABLED = True`, `SPAWN_ELEVATOR = (-7.748, 2.840, 0.0)` (복도 맵 엘리베이터 앞, 사용자가 GUI 에서 지정).
- **수치**: 만재 상태에서 Nav2 목표 → 이동 거리 < 0.05 m (차단), 봉투 내린 뒤 정상 주행. `test_weight.py` 3번 항목을 "차단 기대"로 변경.
  ※ 전체 재실행은 중간에 노드 종료로 끊겨 3번까지만 PASS 확인 — 재실행 필요.

## 8. 문제: Tray·Arm 두 대를 한 씬에 두면 제자리 회전이 안 됨 (2026-11-27)
- **증상**: 회전 명령을 줘도 바퀴 속도 0, 조향각만 ±0.92 rad 에 고정. Nav2 마지막 방향 맞추기에서 멈추던 것도 같은 원인.
- **원인**: Ranger Mini 조향 스크립트가 전역 상태를 써서 두 로봇의 노드가 서로 값을 덮어씀.
- **임시 해결**: 시험 중엔 한쪽 그래프를 끔 (`og.get_graph_by_path(...).set_disabled(True)`). 근본 수정은 공용 Ranger 에셋이라 팀장 합의 필요.

## 9. 참고: 2D 라이다 높이 0.37 m — 그보다 낮은 물체는 못 봄 (2026-11-27)
- RPLIDAR S2E 스캔 평면이 바닥 위 약 0.37 m. 낮은 박스·봉투는 Nav2 코스트맵에 안 잡혀 "라이다 회피가 안 되는 것처럼" 보임.
- Nav2 inflation 0.35 m < 로봇 외접 반경 0.496 m 경고도 있음.

## 작업 방식 메모

- 팀원 Isaac(포트 8226, 도메인 123)은 건드리지 않음. 우리 작업용은 포트 8227 / 도메인 87
- 빌드·테스트는 headless:
  ```bash
  source scripts/isaac_sim_env.sh 87
  isaac_python assets/robot/tray_amr/build_tray_amr.py
  isaac_python assets/robot/tray_amr/test_weight.py
  ```
