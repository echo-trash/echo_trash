# 쓰레기 봉투 물리 튜닝 및 안정화 실험 기록

본 문서는 `Arm AMR (m0609c)` + 일자형 `2FGP20` 그리퍼 격리 실험실(`assets/robot/mobile_manipulator/demo_bag_physics_lab/`)에서 쓰레기 봉투 유형별 물리 모델(Tier 1·2·3)을 비교하고, 강체 파지·이송 중 흔들림/공전 현상을 단계적으로 개선하는 과정을 기록합니다.

---

## 1. 실험 환경 요약
- **브랜치**: `improve/trashbag-physics`
- **격리 씬**: `setup_lab_scene.py` (`Arm AMR` 1대 + 평면 바닥 + 우측 미니 바구니 `rim=0.26 m`, `60 Hz`, 미사용 ROS/Replicator 비활성화)
- **그리퍼 접촉력 센싱**: `lab_pick_place.py` — 강체·연체 공통 필터 없는 순접촉력(`get_net_contact_forces`) + 위치 오차(`pos_stall`)
- **원격 제어 유틸**: `scripts/isaac_remote.py` (`lab-run`, `lab-status`, `eval`)

---

## 2. 목표 쓰레기 봉투 3대 유형 및 현재 확보된 프리셋

| 유형 | 설명 | 적용 모델 | 프리셋 이름 | 상태 |
| :--- | :--- | :--- | :--- | :--- |
| **A. 적당히 찬 푹신한 봉투** | 그리퍼에 살짝 눌리고 구겨지는 느낌 | Tier 3 (FEM 연체, GPU PhysX) | `tier3_half_full_tuned` | **1차 튜닝 저장 완료** (`Young's Modulus=240000`, `Poisson=0.30`, `Elasticity Damping=0.15`, `Contact Offset=3mm`, `Self Collision=False`, `max_pinch_slide_m=0.105`) |
| **B. 짤막·둥근 소형 비닐봉지** | 5~10L, 둥글고 굴러가기 쉬움 | Tier 1 (강체) | `tier1_small_round` | **단계별 안정화 실험 진행 중** (`0.22×0.22×0.25 m`, `2.0 kg`) |
| **C. 가득 찬 빵빵한 원통형 봉투** | 20L, 묵직하고 모양 유지 | Tier 1 (강체) | `tier1_compliant_soft` | 소형 안정화 후 최종 튜닝 예정 |

---

## 3. Tier 1 강체 이송 중 흔들림/공전 단계별 개선 실험 (`tier1_small_round`)

### 문제 현상 (Baseline)
- 소형 강체 봉투(`tier1_small_round`)를 집어 올려 이동할 때, 봉투가 그리퍼 안에서 **빙글빙글 공전하거나 흔들리다 떨어지는 현상** 발생.
- `Compliant Contact Stiffness`를 `0`으로 꺼도 흔들림이 잔존함.
- **추정 원인**:
  1. 이송(`lift ~ drop`) 중에도 `60 Hz` 힘 피드백(`_force_update`)이 손가락 목표 위치를 계속 미세하게 흔들어 콜라이더 파고듦·반발과 공진
  2. 소형 봉투(`0.22 m`) 상단 폭(`12~16 cm`) 대비 `SLIDE_MAX = 0.085` (최소 간격 `18 cm`)가 넓어 헐렁하게 잡힘
  3. 강체/로봇 솔버 반복 횟수(`4`) 및 비틀림 마찰 반경(`MinTorsionalPatchRadius = 0.03`) 부족

### 단계별 적용 및 관찰 결과

| 단계 | 적용 내용 | 예상 효과 | 관찰 결과 (테스트 후 기록) |
| :---: | :--- | :--- | :--- |
| **Step 1** | **이송 중(`lift ~ drop`) 손가락 위치 고정(Hold)** (`lab_pick_place.py`) | 이동 중 힘 피드백 미세 진동 및 공진 제거 | **변화 미미**: 여전히 그리퍼 안에서 소용돌이치듯 공전/흔들림 발생 (힘 피드백 공진이 주원인이 아님 확인) |
| **Step 2** | **소형 봉투용 닫힘 한계 확장(`SLIDE_MAX: 0.085 → 0.125`) + 비틀림 마찰 반경 상향(`0.03 → 0.08`)** | 소형 봉투 상단을 꽉 물고 핀치 축 회전 저항 확보 | **해결 안 됨**: 여전히 소용돌이치듯 공전/흔들림 유지 |
| **Step 3** | **솔버 반복 횟수 상향 (`Solver Position/Velocity Iterations: 4/1 → 24/8`)** | 60Hz 이동 중 콜라이더 파고듦(penetration) 최소화 | **미묘한 변화만 있음**: 여전히 공전하며, 특히 **강체인데도 회전할 때 시각적으로 찌그러지는 현상** 발견! |
| **Step 4** | **근본 원인 해결: 비균일 `ScaleOp`을 RigidBody 부모(`bag_lab`)에서 제거하고 자식(`ScaledWrap`)으로 이동** (`spawn_lab_bag.py`) | `S_parent × R_rigid` 전단(Shear) 변형 및 PhysX 관성/콜라이더 왜곡 완전 제거 | **완전 해결!** 소용돌이/공전 및 시각적 찌그러짐 소멸, 그리퍼 안 안정 고정 (`drop_events=0`, `max_slip_mm=76.2mm`, `max_bounce_cm=0.5cm`) |

---

## 4. 관련 파일
- 프리셋 정의: [bag_physics_presets.py](file:///home/jsb/workspace/echo_trash/assets/robot/mobile_manipulator/demo_bag_physics_lab/bag_physics_presets.py)
- 씬/스포너: [setup_lab_scene.py](file:///home/jsb/workspace/echo_trash/assets/robot/mobile_manipulator/demo_bag_physics_lab/setup_lab_scene.py), [spawn_lab_bag.py](file:///home/jsb/workspace/echo_trash/assets/robot/mobile_manipulator/demo_bag_physics_lab/spawn_lab_bag.py)
- 제어기: [lab_pick_place.py](file:///home/jsb/workspace/echo_trash/assets/robot/mobile_manipulator/demo_bag_physics_lab/lab_pick_place.py)
- 원격 실행 CLI: [isaac_remote.py](file:///home/jsb/workspace/echo_trash/scripts/isaac_remote.py)
