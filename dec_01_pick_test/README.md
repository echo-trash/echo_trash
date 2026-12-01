# dec_01_pick_test — 손목 뎁스카메라 표면 분석 파지 → Tray AMR 적재

기반: `feat/closed-loop-grasp` (c76df44) 의 `closed_loop_grasp` 패키지 + 12/01 수정분.

## 실행 (원격 Isaac Sim 10.10.0.1, VS Code 확장 소켓 8226, 재생 중인 장면)
```bash
python3 dec_01_pick_test/closed_loop_grasp/wrist_surface_grasp.py --host 10.10.0.1 --place --keep
```
- `--place`: 집은 뒤 장면의 Tray AMR(`/World/tray_amr/trash_basket`) 바구니에 적재 (Tray 는 현재 위치 그대로 사용, `--tray-xy X Y` 로 이동)
- `--keep`: 실패해도 Stop→Play 안 함
- 결과: `logs/wrist_grasp/result.json`, 점군 `surface_points.npy`, 후보 `candidates.json`

## 내용
- `wrist_surface_grasp.py`: 손목 카메라 대기/좌/우 촬영 → 2 cm 단면·닫힘각별 폭 분석 → 하늘색 패드 사이 맞춤 → 하강·파지·들기
  → (적재) 수직 상승 → 1축 쪽 당김 → J1 회전 → 바구니 위 → 열기, 단계마다 봉투 낙하 감시. 점군을 Isaac 화면에 시점별 색으로 표시
- `isaac_adapter.py`: fy=fx 수정, 차체 바퀴 브레이크, 손가락/하우징 접촉력 분리 읽기, 장애물 마스크 제외
- 봉투 유연 접촉 재질(강성 5000 N/m) 적용, 벽 장애물 회피·보수 점수(evaluator), `scan_then_grasp.py`, `simple_ik_grasp.py`

## 상태
- 파지·들기: 성공 (봉투 약 22 cm 상승, 유지력 약 196 N)
- Tray 적재: 미검증 (이전 실행에서 이동 중 낙하 → 순서/속도/낙하 감시 수정)
- 로봇 모델은 jhk 브랜치 `mobile_manipulator_m0609c.usd`(제어기 박스 스탠드) 기준 장면에서 테스트
