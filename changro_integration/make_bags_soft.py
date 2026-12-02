#!/usr/bin/env python3
"""복도 장면의 모든 봉투(/World/test_bags, 문 1~3)에 '쥐면 살짝 들어가는' 유연 접촉 재질 적용.
(changro 점군 파지와 같은 값: 강성 5000 N/m, 감쇠 150, 마찰 0.8 → 200 N 으로 쥐면 최대 ~4 cm 눌림)
재질은 재생 시작 때 적용되므로 Stop → Play 함 (로봇은 시작 자리로 돌아감 → 미션 시작 전에 실행).
isaac_proxy.py 는 장면을 새로 만들 때(nav_spawn_bag 직후, Play 전) 자동으로 적용함.
사용: python3 changro_integration/make_bags_soft.py [--no-restart]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 같은 폴더의 closed_loop_grasp
import closed_loop_grasp.wrist_surface_grasp as W  # noqa: E402
from closed_loop_grasp.isaac_adapter import IsaacRemoteSession  # noqa: E402

BAG_ROOTS = ("/World/test_bags",)


def apply(s) -> str:
    return W.make_bag_soft(s, BAG_ROOTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.1")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--no-restart", action="store_true")
    a = ap.parse_args()
    s = IsaacRemoteSession(host=a.host, port=a.port, timeout=60)
    print("[soft]", apply(s), f"(강성 {W.SOFT_STIFF:.0f} N/m, 감쇠 {W.SOFT_DAMP:.0f}, 마찰 {W.BAG_FRICTION})")
    if not a.no_restart:
        s.run_code("import omni.timeline; omni.timeline.get_timeline_interface().stop(); print('stop')"); time.sleep(2)
        s.run_code("import omni.timeline; omni.timeline.get_timeline_interface().play(); print('play')"); time.sleep(3)
        print("[soft] Stop → Play 완료 (재질 적용)")
