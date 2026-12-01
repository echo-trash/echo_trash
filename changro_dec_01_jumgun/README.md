# changro_dec_01_jumgun — 손목 뎁스카메라 점군 파지 → Tray AMR 적재 (12/01, 적재 성공 버전)

## 실행 (저장소 루트, 원격 Isaac Sim 10.10.0.1 소켓 8226, 장면 재생 중)
```bash
python3 changro_dec_01_jumgun/changro_dec_01_jumgun.py --host 10.10.0.1 --wall 0.05 --place --keep
```
| 옵션 | 뜻 |
|---|---|
| `--place` | 집은 뒤 Tray 바구니(`/World/tray_amr/trash_basket`)에 적재 |
| `--wall 0.05` / `--wall-reset` / `--wall off` | 봉투 뒤 복도 벽(있으면 유지) / 다시 세움 / 제거 |
| `--tray-xy X Y` | Tray 이동 (기본: 현재 위치 그대로) |
| `--keep` | 실패해도 Stop→Play 안 함 |

결과: `logs/wrist_grasp/result.json`. 원리·개념·오차 설명은 `README.html`.

## 성공 실행 (벽 5 cm)
1번째 후보(높이 0.16 m, 닫힘 105°, 기울기 +10°) → 봉투 21.6 cm 상승, 유지력 192 N, 벽 최소 거리 16.9 cm
→ 1축 178° 회전 → 바구니 안 적재 성공 (봉투 월드 (−0.81, −0.13, 0.63)).

## 구성
- `changro_dec_01_jumgun.py`: 실행 파일 (→ `closed_loop_grasp/wrist_surface_grasp.py`)
- `closed_loop_grasp/`: feat/closed-loop-grasp(c76df44) 패키지 + 12/01 수정분
  (isaac_adapter: fy=fx, 차체 브레이크, 접촉력 분리 / evaluator·world_model: 벽 장애물)
- `isaac_exec.py`: 원격 Isaac 소켓 실행 도구
- 마스크는 Isaac Replicator 시맨틱 분할(시뮬 정답) — 실제 로봇은 YOLO 등으로 교체 필요
