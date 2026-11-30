"""주행용 손목 카메라 내려다보기 자세로 팔 옮기기 (11-30 jhk, 사용자 승인: 후보 1번).

주행하는 동안 손목 D455 가 앞쪽 바닥을 대각선 아래로 보며 봉투를 찾음 (YOLO 추종의 '눈').
  자세 [0, -30, 50, 0, 110, 180]° — FK 계산값: 카메라 차체 기준 (0.149, -0.005, 1.368) m, 아래로 50°,
  바닥 보이는 범위 앞 0.40~3.82 m (중심 1.3 m), 팔·그리퍼 전체가 차체 위 영역(Nav2 footprint) 안, 그리퍼-차체 여유 0.45 m
  (계산: scratchpad drive_look_search.py — 관절 격자 탐색 + grasp_planner.tool_pose_clearance)
몸통 회전(봉투 쪽으로 고개 돌리기)은 builtins._look_pan_deg (기본 0) — 추종 노드가 바꿈.
"""
import builtins

import numpy as np
import omni.physx
import omni.timeline
from isaacsim.core.simulation_manager import SimulationManager

DRIVE_LOOK_DEG = [0.0, -30.0, 50.0, 0.0, 110.0, 180.0]
MOVE_S = 3.0                   # 옮기는 시간 (시뮬 s)
LOOK_SLIDE = (0.0, 0.0)          # 그리퍼 완전 열림: 반닫힘(0.06)이면 손가락 패드가 손목 카메라 화면 아래 양쪽을 가림 (11-30 확인)
HOME_FIRST_DEG = 10.0          # 지금 자세가 홈에서 이보다 멀면 홈을 거쳐서 감 (꼬인 자세에서 바로 가다 몸통에 걸리지 않게)

if not omni.timeline.get_timeline_interface().is_playing():
    raise RuntimeError("Play 중에 실행하세요")
for _k in ("_pick_sub", "_nav_reset_sub", "_nav_reset_upd", "_look_sub"):
    _s = getattr(builtins, _k, None)
    if _s is not None:
        _s.unsubscribe(); setattr(builtins, _k, None)

_v = SimulationManager.get_physics_sim_view().create_articulation_view("/World/arm_amr/base_link")
_dn = list(_v.shared_metatype.dof_names)
_ai = [_dn.index(f"joint_{i}") for i in range(1, 7)]
_si = [_dn.index("FingerNegativeSlide"), _dn.index("FingerPositiveSlide")]
_q0 = _v.get_dof_positions().reshape(-1)[_ai].astype(float)
_s0 = _v.get_dof_positions().reshape(-1)[_si].astype(float)
_goal = np.radians(DRIVE_LOOK_DEG)
_goal[0] = np.radians(float(getattr(builtins, "_look_pan_deg", 0.0) or 0.0))
_wps = ([_q0, np.zeros(6)] if float(np.max(np.abs(_q0))) > np.radians(HOME_FIRST_DEG) else [_q0]) + [_goal]
_L = {"t": 0.0, "seg": 0, "done": False}
builtins._m13_state = {"phase": "drive_look", "done": False}


def _look_step(dt):
    # 도착 후에도 계속: builtins._look_pan_deg 가 바뀌면 몸통(1번 관절)만 천천히 따라 돌림 (추종 중 고개 돌리기)
    if _L["done"]:
        pan = np.radians(float(getattr(builtins, "_look_pan_deg", 0.0) or 0.0))
        tg = _v.get_dof_position_targets().reshape(1, -1).copy()
        cur = float(tg[0, _ai[0]])
        tg[0, _ai[0]] = cur + float(np.clip(pan - cur, -0.6 * dt, 0.6 * dt))     # 최대 0.6 rad/s
        _v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))
        return
    _L["t"] += dt
    s = min(1.0, _L["t"] / MOVE_S); s = s * s * (3.0 - 2.0 * s)
    a, b = _wps[_L["seg"]], _wps[_L["seg"] + 1]
    tg = _v.get_dof_position_targets().reshape(1, -1).copy()
    tg[0, _ai] = a + (b - a) * s
    tg[0, _si] = _s0 + (np.array(LOOK_SLIDE) - _s0) * s
    _v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))
    if s >= 1.0:
        if _L["seg"] + 2 < len(_wps):
            _L["seg"] += 1; _L["t"] = 0.0; return
        err = float(np.degrees(np.max(np.abs(_v.get_dof_positions().reshape(-1)[_ai] - _goal))))
        if err < 1.5 or _L["t"] > MOVE_S + 5.0:
            _L["done"] = True
            builtins._m13_state = {"phase": "drive_look", "done": True, "err_deg": round(err, 2)}
            print(f"[look] 주행 내려다보기 자세 도착 (관절 오차 {err:.1f}°)", flush=True)


builtins._look_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_look_step)
print(f"[look] 주행 내려다보기 자세로 이동 {DRIVE_LOOK_DEG}°{' (홈 경유)' if len(_wps) > 2 else ''}")
