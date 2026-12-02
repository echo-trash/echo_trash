#!/usr/bin/env python3
"""복도 미션(jhk mission_runner)의 '파지·적재' 단계를 changro 점군 파지로 수행 (12-01 통합).

mission_runner 가 문 앞에 Arm·Tray 를 일렬로 세운 뒤 이 스크립트를 실행:
  ① 손목 카메라 관측 자세 (1축을 봉투 쪽으로) → ② 대기·좌·우 점군 → 표면 분석 → 복도 벽·문·장애물 회피 IK (후보 최대 3개)
  ③ 파지·들기 → 1축 회전 → Tray 바구니 위에서 놓기 → ④ 팔 접기(USD 처음 자세) → 바퀴 브레이크·제어 해제
진행 상태는 Isaac 의 builtins._m13_state (jhk nav_pick_bag 과 같은 형식) → mission_runner 가 그대로 확인.

사용 (mission_runner 가 자동 실행):  python3 changro_integration/pc_pick.py --door Door_1_North
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JHK_ROOT = HERE.parent
CLG_SRC = HERE                      # 같은 폴더의 closed_loop_grasp (changro 점군 파지 패키지)
sys.path.insert(0, str(CLG_SRC))

import closed_loop_grasp.wrist_surface_grasp as W  # noqa: E402
from closed_loop_grasp.config import GraspSystemConfig  # noqa: E402
from closed_loop_grasp.isaac_adapter import IsaacObservationSource, IsaacRemoteSession, ReplicatorMaskProvider  # noqa: E402

TARGET_JSON = JHK_ROOT / "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"
ENV_NEAR_M = 2.5            # 차체에서 이 거리 안의 벽·문·장애물만 (jhk pick_place_bags 와 같은 값)
WALL_MIN_HEIGHT_M = 0.5
WALL_BACK_THICK_M = 0.30
STOW_VMAX = 0.8             # 빈손 접기 속도 (rad/s)
STOW_TIMEOUT_S = 40.0       # 단계별 접기 최대 시간 (1축 최대 360° 를 0.8 rad/s 로 ~8 s, 렌더 지연 여유)

ENV_BOXES_CODE = r"""
import json, numpy as np, omni.usd
from pxr import Usd, UsdGeom
st = omni.usd.get_context().get_stage()
bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
bxy = np.array(__BXY__)
def rd(lo, hi, p):
    dx = max(lo[0] - p[0], 0, p[0] - hi[0]); dy = max(lo[1] - p[1], 0, p[1] - hi[1]); return (dx * dx + dy * dy) ** 0.5
out = []
d = st.GetPrimAtPath("/World/Corridor_All/Doors")
for p in (d.GetChildren() if d.IsValid() else []):
    r = bc.ComputeWorldBound(p).ComputeAlignedRange()
    if not r.IsEmpty() and rd(np.array(r.GetMin()), np.array(r.GetMax()), bxy) < __NEAR__:
        out.append([list(r.GetMin()), list(r.GetMax()), "door"])
root = st.GetPrimAtPath("/World/Corridor_All/Corridor"); seen = set()
for p in (Usd.PrimRange(root) if root.IsValid() else []):
    if not p.IsA(UsdGeom.Mesh): continue
    m = UsdGeom.Mesh(p); P = np.array(m.GetPointsAttr().Get() or [], dtype=float)
    if len(P) == 0: continue
    M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)
    Wp = (np.c_[P, np.ones(len(P))] @ M)[:, :3]
    idx = np.array(m.GetFaceVertexIndicesAttr().Get(), dtype=int); k = 0
    for c in m.GetFaceVertexCountsAttr().Get():
        f = Wp[idx[k:k + c]]; k += c
        lo, hi = f.min(0), f.max(0); ext = hi - lo
        if ext[2] < __WMH__: continue
        ax = 0 if ext[0] <= 0.02 else (1 if ext[1] <= 0.02 else -1)
        if ax < 0 or rd(lo, hi, bxy) > __NEAR__: continue
        key = tuple(np.round(np.r_[lo, hi], 2))
        if key in seen: continue
        seen.add(key); lo, hi = lo.copy(), hi.copy()
        if bxy[ax] < lo[ax]: hi[ax] = lo[ax] + __TH__
        else: lo[ax] = hi[ax] - __TH__
        out.append([lo.tolist(), hi.tolist(), "wall"])
ob = st.GetPrimAtPath("/World/Corridor_All/Obstacles")
for p in (Usd.PrimRange(ob) if ob.IsValid() else []):
    if not p.IsA(UsdGeom.Mesh): continue
    r = bc.ComputeWorldBound(p).ComputeAlignedRange()
    if not r.IsEmpty() and rd(np.array(r.GetMin()), np.array(r.GetMax()), bxy) < __NEAR__:
        out.append([list(r.GetMin()), list(r.GetMax()), "obstacle"])
print("@@" + json.dumps(out))
"""

HOME_Q_CODE = r"""
import json, math, omni.usd
from pxr import UsdPhysics
st = omni.usd.get_context().get_stage(); f = {}
for pr in st.Traverse():
    if str(pr.GetPath()).startswith("/World/arm_amr") and pr.GetName() in ("joint_1","joint_2","joint_3","joint_4","joint_5","joint_6") and pr.IsA(UsdPhysics.RevoluteJoint):
        t = UsdPhysics.DriveAPI(pr, "angular").GetTargetPositionAttr().Get()
        if t is not None: f[pr.GetName()] = math.radians(float(t))
print("@@" + json.dumps([f.get(f"joint_{i}") for i in range(1, 7)]))
"""

RELEASE_CODE = r"""
import builtins, numpy as np
c = builtins._clg
sub = getattr(builtins, "_clg_phys_sub", None)
if sub is not None:
    sub.unsubscribe(); builtins._clg_phys_sub = None
if c and c.get("v") is not None and c.get("hold_idx"):
    v = c["v"]; i0 = np.array([0], dtype=np.int32)
    k = v.get_dof_stiffnesses().copy(); d = v.get_dof_dampings().copy()
    k[0, c["hold_idx"]] = c["hold_k0"]; d[0, c["hold_idx"]] = c["hold_d0"]
    v.set_dof_stiffnesses(k, i0); v.set_dof_dampings(d, i0)
print("@@released")
"""


def at(out: str) -> str:
    return next(l for l in out.splitlines() if l.startswith("@@"))[2:]


def set_state(s, phase, done=False, result=None):
    s.run_code("import builtins\nbuiltins._m13_state = " + repr({"phase": phase, "done": done, "result": result}) + "\nprint('ok')")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--door", required=True)
    ap.add_argument("--host", default="10.10.0.1")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--remote-repo", default=__import__("os").environ.get("ECHO_REMOTE_ROOT", "/home/rokey/echo_trash_jhk_pc"))
    ap.add_argument("--out", default=str(JHK_ROOT / "logs/pc_pick"))
    a = ap.parse_args()
    out = Path(a.out) / a.door; out.mkdir(parents=True, exist_ok=True)
    s = IsaacRemoteSession(host=a.host, port=a.port, timeout=90)
    ok, res, attached = False, {"message": ""}, False
    try:
        set_state(s, "pc_prepare")
        t = json.loads(TARGET_JSON.read_text(encoding="utf-8"))
        t = t["doors"][a.door] if "doors" in t else t
        bag_path = t["bag"]["path"]
        W.BAG_BODY = bag_path
        Twb = W.T_world_base(s); Tbw = np.linalg.inv(Twb)
        bag_b = (Tbw @ np.r_[W.phys_pos(s, bag_path)[:3], 1])[:3]
        phi = math.atan2(bag_b[1], bag_b[0])
        print(f"[pc_pick] {a.door}: 봉투 {bag_path}, 차체 기준 ({bag_b[0]:.2f}, {bag_b[1]:.2f}) → 1축 {math.degrees(phi):.0f}° 관측 자세", flush=True)
        s.run_code("import builtins\nbuiltins._clg_look_q = " + repr([phi] + list(np.radians([-20.0, 105.0, 0.0, 60.0, -180.0]))) + "\nprint('ok')")
        set_state(s, "pc_attach")
        backend = s.attach(arm_root="/World/arm_amr", bag_prim=bag_path)     # 관측 자세로 이동 + 바퀴 브레이크
        attached = True
        arm = W.Arm(s)
        cfg = GraspSystemConfig()
        cam = IsaacObservationSource(s, ReplicatorMaskProvider(target_label="trash_bag"), cfg=cfg, obstacle_prims=[])
        # 주변 벽·문·장애물 → base_link 박스
        code = (ENV_BOXES_CODE.replace("__BXY__", repr([float(Twb[0, 3]), float(Twb[1, 3])])).replace("__NEAR__", str(ENV_NEAR_M))
                .replace("__WMH__", str(WALL_MIN_HEIGHT_M)).replace("__TH__", str(WALL_BACK_THICK_M)))
        boxes = json.loads(at(s.run_code(code)))
        W.OBST[:] = []
        for lo, hi, kind in boxes:
            C = np.array([[x, y, z, 1] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            Cb = (Tbw @ C.T).T[:, :3]
            W.OBST.append((Cb.min(0), Cb.max(0)))
        print(f"[pc_pick] 주변 장애물 {len(boxes)}개 (벽 {sum(b[2] == 'wall' for b in boxes)}, 문 {sum(b[2] == 'door' for b in boxes)}, "
              f"장애물 {sum(b[2] == 'obstacle' for b in boxes)})", flush=True)
        # Tray 바구니 (현재 위치 그대로)
        basket = W.find_tray(s, a.remote_repo, None)
        M = np.array(basket["M"]).T
        lo_l, hi_l = np.array(basket["lo"]), np.array(basket["hi"])
        corners = np.array([[x, y, z, 1] for x in (lo_l[0], hi_l[0]) for y in (lo_l[1], hi_l[1]) for z in (lo_l[2], hi_l[2])])
        cb = (Tbw @ M @ corners.T).T[:, :3]
        basket.update(M_np=M, c_base=cb.mean(0), top_base=float(cb[:, 2].max()), lo_l=lo_l, hi_l=hi_l)
        print(f"[pc_pick] Tray {basket['path']}: 중심(base) {np.round(cb.mean(0)[:2], 2).tolist()}, 윗면 z {basket['top_base']:.2f} m", flush=True)
        set_state(s, "pc_grasp_place")
        ok, res, _ = W.grasp_place(s, backend, arm, cam, Twb, basket, out)
        res = dict(res); res["message"] = res.get("message") or ("pc_pick 적재 성공" if ok else "pc_pick 실패")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        res = {"message": f"pc_pick 오류: {e}"}
    # 팔 접기 → 제어·브레이크 해제 (다음 주행을 위해 항상)
    stowed = True
    if attached:
        try:
            set_state(s, "pc_stow")
            arm = W.Arm(s)
            arm.grip(0.0, 0.8)
            hq = json.loads(at(s.run_code(HOME_Q_CODE)))
            if all(v is not None for v in hq):
                q = arm.q()
                hq = np.array(hq, dtype=float)
                # 1축 목표는 처음 자세와 같은 방향 중 지금 각도에서 가장 가까운 것 (±360° 범위 안) → 불필요한 한 바퀴 회전 방지
                lo1, hi1 = math.radians(-360.0), math.radians(360.0)
                cands = [hq[0] + k * 2 * math.pi for k in (-1, 0, 1) if lo1 <= hq[0] + k * 2 * math.pi <= hi1]
                hq[0] = min(cands, key=lambda a1: abs(a1 - q[0]))
                mid = q.copy(); mid[1:] = hq[1:]          # 먼저 팔을 접고(1축 유지) → 1축 돌림 (바구니·벽 쓸지 않게)
                e1 = arm.goto(mid, STOW_VMAX, timeout=STOW_TIMEOUT_S)
                err = arm.goto(hq, STOW_VMAX, timeout=STOW_TIMEOUT_S)
                stowed = err < 0.05
                print(f"[pc_pick] 팔 접기 {'완료' if stowed else '미완'} (접기 오차 {math.degrees(e1):.1f}°, 최종 {math.degrees(err):.1f}°, "
                      f"1축 {math.degrees(q[0]):.0f}° → {math.degrees(hq[0]):.0f}°)", flush=True)
            s.run_code(RELEASE_CODE)
        except Exception as e:  # noqa: BLE001
            stowed = False
            print(f"[pc_pick] 팔 접기/해제 실패: {e}", flush=True)
    result = {"success": bool(ok), "message": str(res.get("message", "")), "arm_not_stowed": not stowed,
              "need_reposition": False, "pc_pick": {k: v for k, v in res.items() if k in ("attempt", "bag_rise_m", "place_ok", "why")}}
    try:
        set_state(s, "pc_done", True, result)
    except Exception:  # noqa: BLE001
        pass
    json.dump(result, open(out / "result.json", "w"), indent=1, default=str)
    print(f"[pc_pick] 끝: {result}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
