# 조작·파지 모듈 (`echo_trash_manipulation`) — 기능 아키텍처 & 의사결정 문서

> **대상 패키지**: `src/echo_trash_manipulation/`  
> **핵심 구성**: `echo_trash_manipulation_node` (외부 표준 ROS 2 노드) + `vision_pick` (2D PCA · DLS IK · 충돌 · 재배치) + *(하위호환 `isaac_sim_adapter`)*  
> **로봇 사양**: Doosan M0609C (6-DoF) + OnRobot 2FGP20 그리퍼 + 손목 RealSense D455

---

## 1. 모듈 역할 및 책임 경계

조작·파지 모듈은 **인지 모듈이 제공한 쓰레기봉투 마스크/3D 점군을 바탕으로 2D PCA 파지 자세를 산출하고, M0609 기구학(IK)·자체/환경 충돌 검증·M4 베이스 재배치 제안 및 힘 피드백 파지·Tray 적재 모션을 수행**합니다.

- **담당 범위**:
  - 2D PCA 기반 봉투 장축/단축·파지 중심 및 그리퍼 닫힘 각도(`yaw`) 추정
  - M0609 해석적 다중 시드 IK + 2-박스 상판/차체/D455/바닥 OBB 충돌 검사
  - 3단계 접근각 완화(`pitch_fallback`: `90° → 75° → 60°`) 및 도달 불가 시 M4 최적 정차 자세(`suggested_base_pose`) 산출
  - LIFT/CARRY 구간 그리퍼 힘 피드백 유지 제어(20L 5kg 실기 검증) 및 Tray 빈 칸 격자 적재
  - `isaac_sim_adapter`를 통한 ROS 2 ICD 서비스/액션(`/echo_trash/pick_and_load`, `/echo_trash/press_button`) 제공
- **비담당 범위**:
  - 딥러닝 추론(인지 모듈 `/echo_trash/perception/infer` 호출로 위임), 전역 경로 주행(Nav2), 호출 큐 관리(미션 모듈)

---

## 2. 입출력 인터페이스 계약

| 방향 | 인터페이스 | 타입 | 설명 |
| :---: | :--- | :--- | :--- |
| **서비스 서버** | `/echo_trash/detect_trash` | `common_interfaces/srv/DetectTrash` | 관측 자세 이동 → 인지 `Trigger` → `trash_bag` 3D 좌표 + IK 도달성 사전 점검(`suggested_base_pose`) |
| **서비스 서버** | `/echo_trash/pick_and_load` | `common_interfaces/srv/PickTrash` | 목표 봉투 파지·적재 실행 또는 도달 불가 시 `need_reposition` + `suggested_base_pose` 반환 |
| **서비스 서버** | `/echo_trash/stow_arm` | `std_srvs/srv/Trigger` | 그리퍼 개방 후 2구간 홈 자세 복귀 |
| **서비스 클라이언트** | `/echo_trash/perception/trigger` | `std_srvs/srv/Trigger` | 상주 인지 노드에 최신 동기 RGB-D 1회 추론 요청 |
| **토픽 구독** | `/echo_trash/detections_3d`, `/echo_trash/target_cloud` | `Detection3DArray`, `PointCloud2` | 인지 노드로부터 3D 탐지 요약 및 타깃 순수 점군 수신 |
| **토픽 구독** | `/arm_robot/joint_states`, `/arm_robot/gripper/contact_forces`, `/tf` | `JointState`, `Float64MultiArray`, `TFMessage` | 현재 관절각, 양 패드 접촉력(`12 N` 조기 정지 · `65 N` 힘 유지), 프레임 변환 |
| **토픽 발행** | `/arm_robot/arm_controller/joint_trajectory`, `/arm_robot/gripper_controller/commands` | `JointTrajectory`, `Float64MultiArray` | Isaac Sim 표준 브리지(`ros2_arm_bridge.py`) 또는 실기 `ros2_control` 관절·그리퍼 명령 |

---

## 3. 기능 및 인터페이스 플로우차트

```mermaid
flowchart TD
    REQ["PickTrash 서비스 요청\n(target, current_load_count)"] --> MAN["echo_trash_manipulation_node\n(외부 표준 ROS 2 노드)"]
    MAN -->|"JointTrajectory(OBSERVE)"| SIM["Isaac ros2_arm_bridge\n/ 실기 ros2_control"]
    MAN -->|"/echo_trash/perception/trigger"| PERC["echo_trash_perception_node\n(ApproxTimeSync · TF2)"]
    PERC -->|"detections_3d + target_cloud"| PCA["2D PCA 파지 추정\n(바닥/IQR 필터 · 중심 · 단축폭 · Yaw)"]
    PCA --> IK{"M0609 DLS IK + 충돌 검사\n(pitch_fallback: 90°→75°→60°)"}
    IK -->|"통과 (이격 ≥ 1.5cm)"| GRASP["PRE_GRASP → DESCEND(12N 조기정지)\n→ GRASP(85N) → LIFT/CARRY(65N 유지) → DROP → STOW"]
    IK -->|"도달 불가 / 충돌"| M4["M4: plan_amr_base_goal\n(유효 도넛 반경 + 3-포즈 IK 사전 검증)"]
    M4 --> REPOS["need_reposition=True\n+ suggested_base_pose(map) 반환"]
    GRASP --> DONE["적재 결과(slot_idx, forces, clearance) 반환"]
```

---

## 4. 설계 진화 & 의사결정 기록 (ADR)

| # | 문제 / 한계 | 검토 대안 | 정량·시각화 근거 | 최종 결정 | 개선 결과 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **ADR-M1** | 3-시점 점군 표면 분석(`changro`) 방식은 촬영 3회 왕복 시간이 길고 벽 인접 봉투에서 시점 제약 발생 | 3-시점 유지 vs 손목 D455 단일 시점 2D PCA | `docs/08_GRASP_ALGORITHMS_COMPARISON.md`, `docs/evidence/manipulation/manipulation_pca_ik_reposition.png` | **손목 D455 2D PCA + M0609 해석적 다중 시드 IK(`vision_pick`) 기본 채택** | 관측 시간 단축, 단축 방향 자동 정렬로 파지 안정성 향상 |
| **ADR-M2** | 수직(90°) 접근만 허용 시 복도 가장자리 봉투에서 IK 실패 및 불필요한 재배치 빈발 | 수직 고정 vs 3단계 경사 접근각 완화(`pitch_fallback`) | 단독 검증 Case B (`x=0.78m`): `90°(FAIL) → 75°(PASS), 60°(PASS)` | **`vp_mode:=pitch_fallback` (`90°→75°→60°`) 기본 적용 + 완전 도달 불가 시에만 M4 재배치** | 불필요한 베이스 이동 최소화, 경계 거리 파지 성공률 대폭 향상 |
| **ADR-M3** | 무거운 20L 봉투(5kg) 리프트·이송 중 그리퍼 패드 미끄러짐/탈락 발생 | 고정 위치 명령 vs 패드 접촉 힘 피드백 유지 제어 | 커밋 `ee6bff6`: 4.99 kg 적재 실기 검증 통과 | **LIFT/CARRY 구간 힘 피드백 유지 제어(`target_pad_force_n=85N`) 도입** | 5 kg 만재 조건에서도 이송 중 봉투 탈락 방지 |
| **ADR-M4** | `isaac_sim_adapter`가 파지마다 `nav_vision_bridge.py` subprocess를 새로 기동 | subprocess 유지 vs 인프로세스 직접 호출 + 상주 인지 노드 직결 | Unit 1/2 아키텍처 단순화 | **인프로세스 `run_full_vision_pick_and_load()` 직접 호출 + `InferPerception` 직결** | 파지당 subprocess 0회, 모델 중복 로드 0회 |

---

## 5. 파지 플래너 통합 인터페이스 (`planners/`) 및 단독 테스트

`echo_trash_perception`의 `BaseSegPerceptor`와 동일한 어댑터 패턴(`BaseGraspPlanner` + `create_grasp_planner()`)으로 3종 파지 알고리즘을 `src/echo_trash_manipulation/echo_trash_manipulation/planners/` 아래에 모듈화했습니다.

| 플래너 이름 | 알고리즘 | 위치 |
| :--- | :--- | :--- |
| **`vision_pick`** *(프로덕션 기본)* | 손목 D455 2D PCA + M0609 다중시드 IK + 3단계 `pitch_fallback` + M4 재배치 | `vision_pick/` |
| **`depth_3d_pca`** *(주말 3D PCA)* | 3D PCA 다중 파지 후보 생성 + Pre-IK 2-박스 OBB 충돌 필터 | `planners/depth_3d_pca.py` |
| **`pointcloud_surface`** *(`changro` 3-시점)* | 2 cm 높이 슬라이스 × 15° 단면 폭·접촉면 스코어링 | `planners/pointcloud_surface/` |

```bash
# 1) 프로덕션 vision_pick 3-패널 시각화 테스트
python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_manipulation_viz.py

# 2) 3종 파지 플래너 공통 인터페이스(BaseGraspPlanner) 단독 검증
python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_grasp_planners.py
```
- **산출물 (`docs/evidence/manipulation/`)**:
  - `manipulation_pca_ik_reposition.png` — 3-패널 분석 도식 (1. 2D PCA 파지축, 2. 3단계 `pitch_fallback` IK/여유거리, 3. M4 베이스 재배치 도넛 반경)
  - `manipulation_report.json` / `manipulation_report.md`
  - `grasp_planners_unit_report.json` / `grasp_planners_unit_report.md` (3종 플래너 공통 인터페이스 검증 결과)
