# Nov_29_changro_wolrd

11월 29일 테스트 환경 그대로 재현하는 Isaac Sim 스테이지 및 자율주행·파지·적재 스크립트입니다.

## 포함 파일
- `Nov_29_changro_wolrd.usd`: 흰색 복도 바닥(`WhiteCorridorFloor`) + 현관문 3개(`Doors`) + 1~3호실 20L 봉투 3개 + 엘리베이터 앞 낮은 받침대(`0.22 m`) Arm AMR & Tray AMR
- `load_nov_29_changro_wolrd.py`: 원클릭 로더 (60Hz 물리 + 바닥 정지 마찰 `μs=0.85, μd=0.70` + Play 전 정면 포크레인 초기 자세 `j2=-22°, j3=112°, j5=0°` 자동 세팅)
- `changro_nov_29_moveandpickup.py`: 엘리베이터 출발 → 1번 방 일직선 주행·Tray 뒤쪽 1열 정렬 → 5단계 형태 기반 파지 → 시계방향 ~90° 최단 회전 Tray 적재 통합 스크립트

## 실행 방법
1. Isaac Sim에서 `load_nov_29_changro_wolrd.py` 실행 후 **Play(▶)**
2. 터미널 또는 VS Code에서 자율주행 + 파지 + 적재 실행:
```bash
python3 /home/changro/cobot3_ws/isaacpjt/M0609/basic/run_remote.py \
  /home/changro/echo_trash/Nov_29_changro_wolrd/changro_nov_29_moveandpickup.py \
  --host 10.10.0.1 --port 8226
```
