"""손목 카메라 스캔 자세 — 문 앞 '봉투 놓는 구역'을 손목 D455 가 대각선 아래로 내려다보게 팔만 돌림 (11-30 jhk).

봉투 위치(정답)는 쓰지 않음: 문 위치(지도에 있는 정보) + 문 앞 BAG_ZONE_FROM_DOOR_M 지점을 바라봄.
문 선택: builtins._scan_door (예 "Door_3_West") — mission_runner / yolo_detect 가 지정.
구역 중심: builtins._scan_zone_xy = (x, y) 가 있으면 그 점 (12-02, 점선 구역 중심), 없으면 문 앞 BAG_ZONE_FROM_DOOR_M.
끝나면 builtins._m13_state = {"phase": "scan_look", "done": True}. 그다음 YOLO 가 /arm_robot/wrist_camera/... 영상으로 인식.
"""
import builtins
import os
from pathlib import Path

import numpy as np
import omni.timeline
import omni.usd
from pxr import Usd, UsdGeom

BAG_ZONE_FROM_DOOR_M = 0.35       # 문 앞면 → 바라볼 지점 (봉투 놓는 구역 중심, nav_spawn_bag BAG_FROM_DOOR_M 와 같은 값)
BAG_ZONE_Z_M = 0.15               # 바라볼 높이 (봉투 아래쪽 절반)
DOOR_TO_CORRIDOR = {"Door_1_North": (0.0, -1.0), "Door_2_South": (0.0, 1.0), "Door_3_West": (1.0, 0.0)}

if not omni.timeline.get_timeline_interface().is_playing():
    raise RuntimeError("Play 중에 실행하세요")
door = getattr(builtins, "_scan_door", None) or os.environ.get("ECHO_SCAN_DOOR", "Door_3_West")
st = omni.usd.get_context().get_stage()
r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
    st.GetPrimAtPath(f"/World/Corridor_All/Doors/{door}")).ComputeAlignedRange()
lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
n = np.array(DOOR_TO_CORRIDOR[door] + (0.0,))
half = abs(float(np.dot(hi - lo, n))) / 2
zone = (lo + hi) / 2 + n * (half + BAG_ZONE_FROM_DOOR_M)
# 12-02: 점선 구역 중심(nav_spawn_bag 의 zone_center, 지도 정보)을 주면 그곳을 봄 (BAG_XY_OVERRIDE 로 옮긴 구역은 문 기준 계산과 다름)
_zxy = getattr(builtins, "_scan_zone_xy", None)
if _zxy is not None:
    zone[0], zone[1] = float(_zxy[0]), float(_zxy[1])
    builtins._scan_zone_xy = None
zone[2] = BAG_ZONE_Z_M

# 앞 동작 구독 정리 + 팔 스캔 자세 (pick_place_bags 의 FK/IK·ready 자세 함수 재사용, 파지 계획은 안 함)
for _k in ("_pick_sub", "_nav_reset_sub", "_nav_reset_upd", "_look_sub"):
    _s = getattr(builtins, _k, None)
    if _s is not None:
        _s.unsubscribe(); setattr(builtins, _k, None)


class _ScanOnly(Exception):
    pass


builtins._ScanOnly = _ScanOnly
builtins._scan_target_world = tuple(float(x) for x in zone)
builtins._bags = []
builtins._reposition_mode = False
builtins._tray_dir = np.array([1.0, 0.0, 0.0])
builtins._lite_demo = False
fp = str(Path(__file__).resolve().parent / "pick_place_bags.py")
try:
    exec(compile(open(fp, encoding="utf-8").read(), fp, "exec"), {"__name__": "__scan__", "__file__": fp})
except _ScanOnly:
    pass
finally:
    builtins._scan_target_world = None
print(f"[scan] {door} 구역 {np.round(zone, 3).tolist()} 바라보는 중 → '_m13_state' done 확인 후 인식")
