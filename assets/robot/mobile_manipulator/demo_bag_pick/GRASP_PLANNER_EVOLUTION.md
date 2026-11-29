# 쓰레기 봉투 파지 알고리즘 개선 과정 (단순 오프셋 방식 → 5단계 형태 기반 플래너)

본 문서는 `Arm AMR (m0609c)` + 일자형 `OnRobot 2FGP20` 그리퍼의 쓰레기 봉투(`20L`) 파지 데모에서 초기 단순 알고리즘의 한계를 해결하고, 현재의 **5단계 형태 기반 비정형 파지·안전 필터링 파이프라인**으로 발전시킨 과정과 핵심 설계를 정리합니다.

---

## 1. 이전 방식의 한계 (Before)

초기 버전은 봉투의 단일 기준점(원점/고정 높이 오프셋)과 거리 기반 조건만으로 접근 경로를 계산했습니다. 이로 인해 실제 시뮬레이션에서 다음과 같은 문제가 반복되었습니다.

1. **봉투 한참 위 허공을 집는 문제 (USD 스케일/축 불일치)**
   - `TiedBagModel` USD 에셋은 Y-up 좌표계에 부모 `ScaleOp`(`~[0.491, 0.5689, 0.5435]`)가 적용되어 있었으나, PhysX `RigidBodyView`는 스케일이 제거된 SE(3) 포즈만 반환해 실제 크기와 파지 좌표가 어긋났습니다.
2. **쓰러지거나 회전한 봉투 대응 실패**
   - 고정된 수직 하강 오프셋만 사용하다 보니, 봉투가 옆으로 눕거나 바닥에서 회전하면 매듭·잘록한 부위를 못 찾고 엉뚱한 허공이나 바닥을 찍으려 했습니다.
3. **과도한 `REPOSITION_AMR` 판정 (회전만 하면 잡힐 위치에서도 후진 요구)**
   - 그리퍼를 항상 최대로 연 상태(`pre_open`) 기준으로만 충돌을 검사하고 툴-차체 여유가 보수적으로 잡혀 있어, 수평으로 누운 봉투 근처에서 단순히 손목/암 회전으로 잡을 수 있는데도 차체 충돌로 간주해 후진을 요구했습니다.
4. **이동 중인 봉투 타격 문제**
   - 접근 도중 봉투 위치가 조금만 변해도 즉시 새 목표로 직진하다 보니, 그리퍼가 옆으로 이동하면서 봉투를 쳐서 쓰러뜨리는 현상이 발생했습니다.
5. **연산 및 시뮬레이션 프레임 저하 (15~30 FPS, CPU 80~95%)**
   - `scipy` 기반 회전 벡터 연산과 반복 IK 호출, 120Hz CPU PhysX 물리 연산, 데모에서 쓰지 않는 `Replicator` 카메라·라이다 파이프라인이 동시에 실행되어 프레임이 크게 떨어졌습니다.

---

## 2. 개선된 5단계 형태 기반 파지 아키텍처 (After)

현재 구조는 **기하 추출 → 형태 분류/후보 생성 → IK 전 안전 필터 → 전신 IK/경로 검증 → 동적 재탐색/차체 가이드**의 5단계로 분리되어 있습니다.

### Step 1. 기하 추상화 및 실측 복원 (`target_geometry.py`)
- **`TargetGeometryProvider` 추상화**: `UsdMeshGeometryProvider`와 추후 Part 3 RGB-D 연동을 위한 `PointCloudGeometryProvider`가 동일한 인터페이스로 교체 가능하도록 분리했습니다.
- **SVD 기반 비균일 스케일 복원**: SVD(`U @ Vt, det=+1`)로 부모 `ScaleOp`의 회전 성분과 스케일을 분리해 로컬 정점을 실제 미터(`m`) 단위(`20L` 기준 약 `0.268 × 0.444 × 0.267 m`)로 정확히 변환합니다.

### Step 2. 형태 분류 및 다중 파지 후보 생성 (`grasp_planner.py`)
- **`classify_and_extract_targets()`**: 봉투의 현재 점군 형태를 분석해 3가지 모드로 자동 분류하고 60~80개의 접근 후보를 생성합니다.
  - `standing_pouch`: Z-슬라이싱(`frac = 0.32 / 0.39 / 0.46`)으로 잘록한 허리/매듭 타겟 추출
  - `lying_elongated`: 수직 하강 + `44° / 54°` 대각선 접근 후보 생성
  - `slumped_blob`: 상단 능선(ridge) 핀치 후보 생성
- **상황별 그리퍼 폭 분리**:
  - 이동(`ready`/`hover`) 중에는 `SLIDE_TRANSIT = (0.060, -0.060)`으로 오므려 차체·기둥 간섭을 줄이고,
  - 파지 직전(`to_pre`/`approach`)에는 타겟 단면 폭에 맞춘 **동적 `pre_slide_m`** 만큼만 엽니다.

### Step 3. IK 전 고속 안전 필터 (`pre_ik_safety_filter`)
- 무거운 IK를 모든 후보에 돌리기 전에 다음을 선검사합니다 (60개 후보 중 유효 후보 선별 약 `12.8 ms`):
  - 거리 적응형 접근 원뿔(approach cone)
  - 그리퍼 하우징 + 동적 손가락 폭을 반영한 **2-박스 툴 OBB** (`HOUSING_OBB_MIN/MAX`, `FINGER_OBB_MIN/MAX`)
  - Arm AMR 차체 및 마운트 스탠드 AABB 여유 거리 검사

### Step 4. 전신 IK 및 직교 선형 경로 검증 (`select_best_grasp_with_ik`, `pick_place_bags.py`)
- `(T_pre, T_grasp)` 쌍에 대해 IK를 풀고 직교 선형 경로(`q_cart_path`) 전체에서 링크+툴 전신 여유 거리(`MIN_BODY_CLEARANCE_M = 0.015 m`)를 확인합니다.
- `joint_6` 롤 시드 추정을 추가해 손목이 불필요하게 꺾이지 않게 하고, `T_lift` 폴백도 함께 검증합니다.
- `ik()`에 해석적 기하학적 자코비안과 numpy 기반 `_rotvec_fast()`를 도입해 연산 속도를 대폭 단축했습니다 (`1000회 호출 기준 scipy 26.23 ms → numpy 4.28 ms`).

### Step 5. 동적 재탐색, 힘 기반 파지 및 차체 재배치 가이드
- **이동/회전 감지 시 안전 후진(`rescan_mode`)**: `to_pre` 또는 `approach` 중 봉투가 `>= 4 cm` 이동하거나 `>= 15°` 회전하면 즉시 팔을 `ready`로 후진한 뒤 `0.50 s` Mock 카메라 재탐색을 수행해 봉투를 치지 않도록 개선했습니다.
- **차체 재배치 시각화 (`compute_amr_backoff_pose`)**: 파지가 불가능하거나 너무 가까운 경우 차체 위(`z = 0.52 m`)에 `amr_backoff` 원반과 방향 화살표(`too_close_back_off`, `too_far_move_forward`, `obstructed_reposition`)를 표시합니다.
- **힘 기반 파지 및 적재**: `85 N` 목표 힘 제어, `>= 5.0 N` 초기 접촉 감지, `2.5 s` 닫힘 타임아웃, `0.25 s` 낙하 감지를 적용해 `Tray AMR` 트레이에 안정적으로 적재합니다.

---

## 3. 프레임 및 CPU 최적화 요약 (15~30 FPS → ~60 FPS)

| 항목 | 변경 전 | 변경 후 | 비고 |
| :--- | :--- | :--- | :--- |
| 회전 벡터 연산 (`ik`) | `scipy.spatial.transform.Rotation` | numpy `_rotvec_fast()` | ~6배 이상 고속화 |
| 플래너 호출 주기 | 매 스텝 반복 | `slow_tick` (`20 Hz`) 스로틀링 | 60Hz 물리 기준 3스텝당 1회 |
| 물리 시뮬레이션 주기 | `120 Hz` | `60 Hz` (`run_all.py`) | CPU 물리 연산 절반 절감 |
| 미사용 센서/그래프 | `Replicator` 카메라·라이다 + 양쪽 ROS 그래프 상시 가동 | `Play` 전 `run_all.py`에서 데모 미사용 그래프 비활성화 | GPU/CPU `Replicator` 오버헤드 제거 |

---

## 4. 관련 파일
- 기하 추출 추상화: [target_geometry.py](file:///home/jsb/workspace/echo_trash/assets/robot/mobile_manipulator/demo_bag_pick/target_geometry.py)
- 5단계 파지 플래너: [grasp_planner.py](file:///home/jsb/workspace/echo_trash/assets/robot/mobile_manipulator/demo_bag_pick/grasp_planner.py)
- 제어 루프 & 상태머신: [pick_place_bags.py](file:///home/jsb/workspace/echo_trash/assets/robot/mobile_manipulator/demo_bag_pick/pick_place_bags.py)
- 실행 & 60Hz/센서 설정: [run_all.py](file:///home/jsb/workspace/echo_trash/assets/robot/mobile_manipulator/demo_bag_pick/run_all.py)
