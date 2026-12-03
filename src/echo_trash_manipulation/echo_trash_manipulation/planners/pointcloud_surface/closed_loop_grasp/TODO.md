# `feat/closed-loop-grasp` 다음 할 일 (TODO)

작성일: 2026-12-01

## 완료된 항목
- [x] M1~M6 부분 관측 폐루프 파지 패키지 구현 (`src/part3_perception/closed_loop_grasp/`)
- [x] 오프라인 1~6단계 DoD 단위 테스트 전원 통과 (`tests/test_step1..5_6*.py`)
- [x] Isaac Sim 원격 어댑터(`isaac_adapter.py`) 및 실행 CLI(`run_isaac_closed_loop.py`) 구현
- [x] 로컬 수정(미커밋): `semantic_segmentation` 제거, `Housing+Finger` 접촉력 정지, 유령 복셀 8cm 리셋, 감싸기 좁은 축 가점 + 최대 개구(`0.35m`) 진입

## 다음 작업 (우선순위순)
1. **크래시·FPS 근본 해결 (ROS 2 브리지 기반 완전 외부 프로세스 전환)**
   - `mobile_manipulator_m0609c.usd`에 손목 D455 카메라용 ROS 2 OmniGraph 브리지 확인/추가 저장 (런타임 `rep.create.render_product()` 제거 → RTX 5070 + Isaac Sim 5.1 GUI `Stop` 크래시 해결 + 60 FPS 유지)
   - `ObservationSource` / `ArmActuator` / `AmrBaseController`의 ROS 2 어댑터 구현
2. **YOLO seg 연동 + 원거리 주시 접근 (`COARSE_APPROACH`)**
   - `YoloMaskProvider` (`models/echo_trash_yolov8n_seg_v2.pt`) 실전 연결 및 이전 중심 기반 인스턴스 추적(Association) 추가
   - `DETECT(YOLO)` → `COARSE_APPROACH`(AMR 이동 + 팔 Look-At 주시 + M1/M2 누적) → 스윗스팟(`0.72m`) 도달 후 파지 계획 연결
3. **기존 PCA 방식(Baseline) 대비 실제 파지 성공률 비교 검증**
   - 정면 1회 성공이 아니라 **회전(0°/45°/90°)·누운 봉투·위치 이동·차체 근접(AMR 재배치)** 케이스에서 기존 `grasp_planner.py`(PCA) vs M1~M6의 실제 물리 파지 성공률 및 IK 통과율 정량 비교
