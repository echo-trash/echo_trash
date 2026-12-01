"""Eye-in-Hand Look-then-Move 비전 파지 파이프라인 (`vision_pick`).

모듈 구성:
- config.py              : 모든 물리·센서·제어 파라미터 단일 관리 (SI 단위: m, rad, s)
- transforms.py          : 좌표계/쿼터니언(wxyz vs xyzw)/USD↔Optical 변환 유틸리티
- sensor_interface.py    : M1 — D455 RGB + Aligned Depth + 정지 촬영 + 카메라 TF 취득
- perception_yolo.py     : M2 — YOLO-Seg 추론, 마스크 침식(Erosion), 유효 깊이 추출
- grasp_pose_estimator.py: M3 — 3D 복원, 2D PCA Yaw, Z 하한 클램프, 다중 프레임 중앙값
- base_positioning.py    : M4 — 바닥 유효 작업 반경 계산, cmd_vel AMR 접근 및 IK 사전 검증
- motion_controller.py   : M5 — 상판·바닥·D455 충돌 회피 IK + 경로 실행 + 접촉력 파지
- pick_state_machine.py  : M6 — Look-then-Move 상태머신 및 안전 복구
"""
