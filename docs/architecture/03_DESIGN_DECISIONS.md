# Echo Trash — 핵심 설계 진화 & 의사결정 기록 (ADR 종합)

> 프로젝트 진행 중 실제 시뮬레이션·벤치마크·트러블슈팅 데이터를 바탕으로 내린 핵심 공학적 의사결정을 발표 Q&A 대응용으로 정리한 문서입니다.

---

## 1. 시스템 · 하드웨어 · 환경 의사결정

| ID | 주제 | 초기 상태 / 문제 | 최종 결정 | 근거 (커밋 · 문서) |
| :-: | :--- | :--- | :--- | :--- |
| **ADR-01** | **로봇 하드웨어 형태** | 1대 일체형 AMR은 팔+대형 트레이를 동시에 실으면 좁은 아파트 복도 회전 반경 초과 및 대면 수거 안전거리 확보 곤란 | **2대 분리형 협업 시스템 (`Arm AMR` + `Tray AMR`)** 확정 | `docs/01_BR_DRAFT.md`, `docs/02_SR_DRAFT.md` |
| **ADR-02** | **카메라 센서 일원화 및 자세 정렬** | AMR 전방 카메라와 손목 카메라가 중복되고, 기본 홈 자세에서 손목 카메라가 뒤를 보며 그리퍼 플랜지가 50mm 편심됨 | **전방 카메라 제거 → 손목 D455 일원화**, 홈 자세 `[0,-55,135,0,10,180]°` 정면 수평화, 플랜지 `Y=0.000m` 중앙 정렬 | 커밋 `5dca4c6` |
| **ADR-03** | **복도 씬 환경 개선** | 회색 벽면·빨간 구역 표시에서 초기 인식 모델이 배경을 봉투/택배로 오인식 | **`changro_map` 벽면 흰색 통일(`0.82`) + 천장·다운라이트 + 노란 점선 구역 마커** 적용 | 커밋 `e94b9e7`, `d928ef0` |
| **ADR-04** | **촬영용 분할 뷰 안정화** | AMR 추적 카메라가 주행 관성 진동(`0.075 rad/s`)에 출렁이고, 2회차 실행 시 만료된 USD session 접근으로 뷰포트 깨짐 | **관절 속도 `0.18 rad/s + 0.25s` 디바운스, 유지 `4.5s`, Z축 감쇠 `1.1s`, `session.expired` 보호** 적용 | 커밋 `b1217a0`, `378e9fa` |

---

## 2. 인지 · 조작 · 주행 · 아키텍처 의사결정

| ID | 주제 | 초기 상태 / 문제 | 최종 결정 | 정량 근거 & 산출물 |
| :-: | :--- | :--- | :--- | :--- |
| **ADR-05** | **데이터셋 `wrist_v3` & 4모델 비교** | 초기 모델(`v2`/`v6`/`v9`)이 복도 노란 점선·벽·문틀을 `parcel_box`/`trash_bag`으로 대량 오인식 | **실환경 배경 음예제 + 조명/벽 도메인 랜덤화 + 실물 C-그리퍼 반영 `wrist_v3`(360장, 4클래스)** 구축 후 YOLO 3종 + RF-DETR-Nano 비교 학습 | `docs/benchmark_results/wrist_v3/` — `v3_yolo11n` 박스 오인식 `80→2 (-97.5%)`, `v3_rfdetr_nano` 초근접 봉투 `0.77→0.96`, 문/점선 FP `0` |
| **ADR-06** | **최종 기본 모델 선정 & 경량화** | `v3_rfdetr_nano`가 최고 정확도(`trash_bag F1=100%`, `IoU=0.964`)이나 원본 체크포인트가 `133 MB`로 일반 Git 업로드 불가 | **학습 상태 제거 + FP16 변환(`64 MB`) → `prod` 승격**, 기본 임계값 **`conf=0.70`** 통일 | 커밋 `1c5ab24`, `411d894` (추론 차이 `<0.001`) |
| **ADR-07** | **단일 상주 인지 노드 & 어댑터 패턴** | 동일 모델이 `yolo_view`·`yolo_detect`·`nav_vision_bridge` 3곳에서 중복 콜드 로드되어 호출마다 2~4초 지연 | **`echo_trash_perception_node` 단일 상주 노드화 (`InferPerception.srv` 3모드)** + `BaseSegPerceptor` 어댑터 통일 + 파지 subprocess 제거 | `docs/evidence/perception/latency_before_vs_after.png` — 로드 `3→1회`, 추론 **`25.8 ms`** / RTT **`36.7 ms`** (**약 92× 단축**), RF-DETR/YOLO 무수정 교체 통과 |
| **ADR-08** | **파지 알고리즘 (`vision_pick`) 고도화** | 3-시점 점군 방식은 촬영 시간이 길고, 수직(90°) 고정 시 경계 거리에서 IK 실패, 5kg 봉투 리프트 시 미끄러짐 발생 | **손목 단일 시점 2D PCA + M0609 다중시드 IK/충돌 + 3단계 `pitch_fallback(90°→75°→60°)` + M4 재배치 + 85N 힘 유지 제어** | 커밋 `ee6bff6` (4.99kg 실기 검증), `docs/evidence/manipulation/manipulation_pca_ik_reposition.png` (경계 거리 `90° FAIL→75°/60° PASS`, M4 재배치 `False→True`) |
| **ADR-09** | **Dual Nav2 편대 주행 전환** | Tray를 단순 `cmd_vel`로 추종 시 복도 코너 벽 충돌 발생, 반면 수 cm 재배치는 Nav2 허용오차(8cm)로 미동작 | **장거리 이동은 Dual Nav2 + 간격 제어(`1.0~1.3m`), 미세 재배치(`REPOSITION`)만 `cmd_vel` 직접 제어**로 이원화 | `docs/architecture/modules/navigation.md`, `docs/evidence/navigation/` |
| **ADR-10** | **모듈별 시각화 검증 표준화** | `exit code 0` 단위 테스트만으로는 2D PCA 장축/단축 90° 반전, `world_to_map` 누락 같은 기하·좌표계 오류를 놓침 | **전 모듈 `원본 + 시각화 PNG + 정량 JSON/MD` 자동 산출 및 육안 검수 표준화** | `docs/troubleshooting/viz-axis-and-coord-mismatch.md` |
| **ADR-11** | **팔 중간 왕복 제거 & Nav2 순차 기동** | 파지 성공 직후 무조건 `_fold_home()` → 0.1초 뒤 재스캔으로 다시 펼침, Dual Nav2 동시 `autostart` 시 `활성 3/4` 간헐 정지 | **파지 성공 시 중간 접기 생략 + `/echo_trash/stow_arm` 출발 전 1회 복귀, `nav2_dual.launch.py` localization 선행 후 `TimerAction` 순차 기동** | `improve/fsm-arm-nav-stability` |
| **ADR-12** | **표준 인지 인터페이스 전환 (JSON·`.npz` 제거)** | `InferPerception.srv`가 JSON 문자열과 `.npz` 로컬 파일 경로에 의존해 멀티 PC 분리 및 타 모듈 재사용이 어려움 | **`ApproximateTimeSynchronizer` + `tf2_ros` + `std_srvs/Trigger` + `vision_msgs/Detection3DArray` + `sensor_msgs/PointCloud2`로 표준화** (`yolo_ros`/`Isaac ROS` 패턴, 순수 3D 역투영만 수행하고 파지 편향 연산은 조작 모듈로 분리) | 커밋 `bc3ce98`, `test_perception_sync_node.py` |
| **ADR-13** | **TCP `8226` 해체 & 외부 표준 조작 노드화** | 파지 연산이 Isaac Sim 내부(`isaac_pick_job.py`)에서 소켓 `exec()`로 돌아 실기(`ros2_control`) 이식 불가 및 원격 제어 보안/안정성 취약 | **외부 `echo_trash_manipulation_node` 분리 + Isaac Sim 내장 표준 브리지(`ros2_arm_bridge.py` — 표준 메시지만 사용해 Python 3.11/3.12 ABI 충돌 원천 차단) + `run_echo_trash_sim.py` Standalone 런처** | 커밋 `0f08c59`, `9ea5419`, `test_manipulation_node_mock.py` (23/23 PASS + MSI RTX 5080 실기동 검증) |

---

## 3. 발표 슬라이드 자료 매핑 가이드

| 슬라이드 주제 | 바로 사용할 문서 / 시각화 파일 |
| :--- | :--- |
| **시스템 전체 아키텍처 & 하드웨어/네트워크** | `docs/architecture/01_SYSTEM_ARCHITECTURE.md` (Mermaid 2종) |
| **아파트 수거 E2E 시나리오 & 시퀀스** | `docs/architecture/02_SCENARIO_FLOWCHART.md` + `docs/evidence/mission/mission_fsm_timeline.png` |
| **인지 모델 진화 (`v2 vs v3`) & 상주 노드 성능** | `docs/benchmark_results/wrist_v3/grid_v2_vs_v3_*.png`, `docs/evidence/perception/grid_perception_node.png`, `latency_before_vs_after.png` |
| **2D PCA 파지 · 3단계 접근각 · M4 재배치** | `docs/evidence/manipulation/manipulation_pca_ik_reposition.png`, `docs/architecture/modules/manipulation.md` |
| **Dual-AMR 복도 주행 궤적 & 편대 간격** | `docs/evidence/navigation/corridor_trajectory_overlay.png`, `formation_gap_profile.png` |
| **트러블슈팅 & 공학적 의사결정 (Q&A)** | `docs/architecture/03_DESIGN_DECISIONS.md`, `docs/troubleshooting/viz-axis-and-coord-mismatch.md` |
