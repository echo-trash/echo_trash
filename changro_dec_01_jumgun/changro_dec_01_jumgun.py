#!/usr/bin/env python3
"""12/01 점군 파지 → Tray 적재 (바구니 안 적재 성공 버전) 실행 파일.

손목 뎁스카메라 대기·좌·우 스캔 → 표면 분석 → 벽 회피 IK 경로(후보 최대 3개) → 파지·들기
→ 수직 상승 → 1축 회전 → 바구니 위 도착 즉시 투하. 원리 설명: README.html

사용 (저장소 루트에서, 원격 Isaac 재생 중):
  python3 changro_dec_01_jumgun/changro_dec_01_jumgun.py --host 10.10.0.1 --wall 0.05 --place --keep
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from closed_loop_grasp.wrist_surface_grasp import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
