"""
물리 튜닝 실험실 전용 파지·인양·미니바구니 하차·정량 측정 제어기
- 기존 demo_bag_pick의 grasp_planner.py / target_geometry.py를 읽기 전용으로 재사용
- Tier 1(강체), Tier 2(2분할 처짐), Tier 3(FEM 연체) 모두 동일한 파지 알고리즘으로 공정 비교
- 매 실험 완료 시 미끄러짐(mm), 접촉력(N), 낙하 횟수, 바구니 안착 시간(s), 튕김 높이(cm)를
  콘솔 및 lab_results.jsonl에 자동 기록
"""

import builtins
import datetime
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import omni.physx as _px
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation as _Rot


def _repo_root() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    candidates = []
    f = globals().get("__file__")
    if f:
        p = Path(f).resolve()
        candidates.extend([p] + list(p.parents))
    candidates.extend([Path.cwd()] + list(Path.cwd().parents))
    candidates.extend([Path.home() / "workspace" / "echo_trash", Path.home() / "echo_trash"])
    for cand in candidates:
        if (cand / "AGENTS.md").is_file() and (cand / "assets" / "robot").is_dir():
            return cand
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")


ROOT = _repo_root()
DEMO_DIR = ROOT / "assets/robot/mobile_manipulator/demo_bag_pick"
LAB_DIR = ROOT / "assets/robot/mobile_manipulator/demo_bag_physics_lab"
RESULTS_PATH = LAB_DIR / "lab_results.jsonl"

# 기존 demo_bag_pick 모듈 로드 (읽기 전용 재사용)
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))
for _m in ("target_geometry", "grasp_planner"):
    sys.modules.pop(_m, None)

_tg_spec = importlib.util.spec_from_file_location("target_geometry", DEMO_DIR / "target_geometry.py")
_tg_mod = importlib.util.module_from_spec(_tg_spec)
_tg_spec.loader.exec_module(_tg_mod)

_gp_spec = importlib.util.spec_from_file_location("grasp_planner", DEMO_DIR / "grasp_planner.py")
_gp_mod = importlib.util.module_from_spec(_gp_spec)
_gp_spec.loader.exec_module(_gp_mod)


# ---------------------------------------------------------------------------
# 로봇 기구학 & 제어 상수 (M0609C + 일자형 2FGP20)
# ---------------------------------------------------------------------------
ARM = getattr(builtins, "_arm_prim", "/World/arm_amr/m0609_2fgp20")
CHAIN = [
    "Model/base_link", "Model/link_1", "Model/link_2", "Model/link_3",
    "Model/link_4", "Model/link_5", "Model/link_6", "Model/tool0", "Tool_2FGP20/Housing",
]
ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
GRIP_OFF = np.array([0.295, 0.0, 0.0], dtype=float)  # Housing +X 방향 TCP 오프셋
SLIDE_TRANSIT = (0.060, -0.060)                      # 이동 중 오므린 폭
SLIDE_OPEN_MAX = (0.000, 0.000)                      # 최대 개방
SLIDE_MAX = 0.125                                    # [Step 2] 소형 봉투(12~16cm)까지 꽉 물 수 있도록 닫힘 한계 확장

TARGET_GRIP_FORCE_N = 85.0
FORCE_GAIN = 1e-5
FORCE_STEP_MAX = 0.00035
EARLY_CONTACT_FORCE_N = 5.0
DROP_LOSS_FORCE_N = 10.0
CLOSE_TIMEOUT_S = 2.5
SETTLE_OBSERVE_S = 1.6

BASKET_CENTER_XY = np.array([0.0, -0.70], dtype=float)
BASKET_HALF_XY = 0.24
BASKET_FLOOR_Z = 0.02
CARRY_TCP_Z = 0.92  # M0609 리치(0.9m) 안에서 몸쪽으로 당겨 올리는 안전 이송 높이 (m)

# 기존 구독 정리
for _k in ("_pick_sub", "_lab_pick_sub"):
    _s = getattr(builtins, _k, None)
    if _s is not None:
        try:
            _s.unsubscribe()
        except Exception:
            pass
        setattr(builtins, _k, None)

st = omni.usd.get_context().get_stage()


# ---------------------------------------------------------------------------
# FK / 고속 해석적 자코비안 IK
# ---------------------------------------------------------------------------
def gf2np(M):
    return np.array(M, dtype=float).T


def qrot(q):
    return gf2np(Gf.Matrix4d().SetRotate(Gf.Quatd(q)))[:3, :3]


def H(pos, q):
    M = np.eye(4, dtype=float)
    M[:3, :3] = qrot(q)
    M[:3, 3] = np.array(pos, dtype=float)
    return M


def axis_rot(ax, a):
    c, s = np.cos(a), np.sin(a)
    R = np.eye(4, dtype=float)
    if ax == "X":
        R[1:3, 1:3] = [[c, -s], [s, c]]
    elif ax == "Y":
        R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
    else:
        R[0:2, 0:2] = [[c, -s], [s, c]]
    return R


joints = {}
for p in Usd.PrimRange(st.GetPrimAtPath(ARM)):
    if p.IsA(UsdPhysics.Joint):
        j = UsdPhysics.Joint(p)
        b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
        b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        if b1:
            joints[b1[0]] = (p, b0[0] if b0 else None)

links_seq = []
for a, b in zip(CHAIN[:-1], CHAIN[1:]):
    p, b0 = joints[f"{ARM}/{b}"]
    j = UsdPhysics.Joint(p)
    J0 = H(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
    J1 = H(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
    if p.IsA(UsdPhysics.RevoluteJoint):
        rj = UsdPhysics.RevoluteJoint(p)
        links_seq.append((
            J0, np.linalg.inv(J1), rj.GetAxisAttr().Get(), p.GetName(),
            np.radians(rj.GetLowerLimitAttr().Get()), np.radians(rj.GetUpperLimitAttr().Get()),
        ))
    else:
        links_seq.append((J0, np.linalg.inv(J1), None, p.GetName(), 0.0, 0.0))

LO = np.array([x[4] for x in links_seq if x[2] is not None], dtype=float)
HI = np.array([x[5] for x in links_seq if x[2] is not None], dtype=float)
_AX_IDX = {"X": 0, "Y": 1, "Z": 2}


def fk(T_base, q):
    T = T_base.copy()
    i = 0
    out = [T.copy()]
    for J0, J1i, ax, _, _, _ in links_seq:
        if ax is not None:
            T = T @ J0 @ axis_rot(ax, q[i]) @ J1i
            i += 1
        else:
            T = T @ J0 @ J1i
        out.append(T.copy())
    return out


def _rotvec_fast(Re: np.ndarray) -> np.ndarray:
    tr = float(np.clip((Re[0, 0] + Re[1, 1] + Re[2, 2] - 1.0) * 0.5, -1.0, 1.0))
    th = float(np.arccos(tr))
    if th < 1e-6:
        return np.zeros(3, dtype=float)
    s = np.sin(th)
    if abs(s) < 1e-6:
        return _Rot.from_matrix(Re).as_rotvec()
    return (th / (2.0 * s)) * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=float)


def ik(T_base, T_goal, q0, iters=80):
    q = np.clip(np.array(q0, dtype=float), LO, HI)
    p_goal = T_goal[:3, 3]
    R_goal = T_goal[:3, :3]
    eye6 = 1e-4 * np.eye(6)
    for _ in range(iters):
        T = T_base.copy()
        j_pos = []
        j_ax = []
        ji = 0
        for J0, J1i, ax, _, _, _ in links_seq:
            if ax is not None:
                Tj = T @ J0
                j_pos.append(Tj[:3, 3].copy())
                j_ax.append(Tj[:3, _AX_IDX[ax]].copy())
                T = Tj @ axis_rot(ax, q[ji]) @ J1i
                ji += 1
            else:
                T = T @ J0 @ J1i
        p_ee = T[:3, 3]
        ep = p_goal - p_ee
        ew = 0.3 * _rotvec_fast(R_goal @ T[:3, :3].T)
        if (ep[0] * ep[0] + ep[1] * ep[1] + ep[2] * ep[2] < 1e-6) and (ew[0] * ew[0] + ew[1] * ew[1] + ew[2] * ew[2] < 9e-6):
            return q, True, np.concatenate([ep, ew])
        Jm = np.empty((6, 6), dtype=float)
        for k in range(6):
            ax_k = j_ax[k]
            Jm[:3, k] = np.cross(ax_k, p_ee - j_pos[k])
            Jm[3:, k] = 0.3 * ax_k
        e = np.concatenate([ep, ew])
        q = np.clip(q + Jm.T @ np.linalg.solve(Jm @ Jm.T + eye6, e), LO, HI)
    T_fin = fk(T_base, q)[-1]
    ep = p_goal - T_fin[:3, 3]
    ew = 0.3 * _rotvec_fast(R_goal @ T_fin[:3, :3].T)
    ok = (np.linalg.norm(ep) < 5e-3) and (np.linalg.norm(ew) < 0.015)
    return q, ok, np.concatenate([ep, ew])


# ---------------------------------------------------------------------------
# Tier 1 / 2 / 3 통합 봉투 트래커 (실시간 점군 + 중심/바닥 높이 추적)
# ---------------------------------------------------------------------------
class LabBagTracker:
    def __init__(self, stage: Usd.Stage, sim_view, bag_info: dict):
        self.stage = stage
        self.tier = int(bag_info["tier"])
        self.bag_info = bag_info
        self.rigid_views = []
        self.local_meshes = []
        self.tier1_provider = None
        self.deform_mesh = None

        if self.tier == 1:
            rv = sim_view.create_rigid_body_view(bag_info["path"])
            self.rigid_views = [rv]
            self.bag_key = bag_info["name"]
            self.tier1_provider = _tg_mod.UsdMeshGeometryProvider(
                stage,
                {self.bag_key: bag_info["path"]},
                {self.bag_key: rv},
            )
        elif self.tier == 2:
            for rpath in (bag_info["path"], bag_info.get("neck_path", "")):
                if rpath and stage.GetPrimAtPath(rpath).IsValid():
                    rv = sim_view.create_rigid_body_view(rpath)
                    pts_list = []
                    prim = stage.GetPrimAtPath(rpath)
                    M_root_inv = np.linalg.inv(gf2np(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)))
                    for p in Usd.PrimRange(prim):
                        if p.IsA(UsdGeom.Mesh):
                            m = UsdGeom.Mesh(p)
                            raw = m.GetPointsAttr().Get()
                            if raw:
                                Mw = gf2np(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0))
                                M_rel = M_root_inv @ Mw
                                arr = np.asarray(raw, dtype=float)
                                arr_h = np.hstack([arr, np.ones((len(arr), 1))])
                                pts_list.append((M_rel @ arr_h.T)[:3].T)
                    if pts_list:
                        all_pts = np.vstack(pts_list)
                        if len(all_pts) > 220:
                            idx = np.linspace(0, len(all_pts) - 1, 220, dtype=int)
                            all_pts = all_pts[idx]
                        self.rigid_views.append(rv)
                        self.local_meshes.append(all_pts)
        elif self.tier == 3:
            mprim = stage.GetPrimAtPath(bag_info["mesh_root"])
            self.deform_mesh = UsdGeom.Mesh(mprim)

    def _world_points(self) -> np.ndarray:
        if self.tier == 1:
            return self.tier1_provider.get_points_in_base_link(self.bag_key, np.eye(4, dtype=float))
        elif self.tier == 2:
            out = []
            for rv, lpts in zip(self.rigid_views, self.local_meshes):
                tf = rv.get_transforms().reshape(-1)
                x, y, z, qx, qy, qz, qw = [float(v) for v in tf[:7]]
                Tw = H([x, y, z], Gf.Quatd(qw, qx, qy, qz))
                pts_w = (Tw[:3, :3] @ lpts.T).T + Tw[:3, 3]
                out.append(pts_w)
            return np.vstack(out) if out else np.zeros((0, 3), dtype=float)
        else:
            raw = self.deform_mesh.GetPointsAttr().Get()
            if not raw:
                return np.zeros((0, 3), dtype=float)
            arr = np.asarray(raw, dtype=float)
            if len(arr) > 400:
                idx = np.linspace(0, len(arr) - 1, 400, dtype=int)
                arr = arr[idx]
            Mw = gf2np(UsdGeom.Xformable(self.deform_mesh.GetPrim()).ComputeLocalToWorldTransform(0))
            arr_h = np.hstack([arr, np.ones((len(arr), 1))])
            return (Mw @ arr_h.T)[:3].T

    def get_points_in_base(self, T_world_base: np.ndarray) -> np.ndarray:
        if self.tier == 1:
            return self.tier1_provider.get_points_in_base_link(self.bag_key, T_world_base)
        pts_w = self._world_points()
        if len(pts_w) == 0:
            return pts_w
        T_bw = np.linalg.inv(T_world_base)
        return (T_bw[:3, :3] @ pts_w.T).T + T_bw[:3, 3]

    def get_world_stats(self):
        pts_w = self._world_points()
        if len(pts_w) == 0:
            return np.zeros(3), 0.0
        return np.mean(pts_w, axis=0), float(np.min(pts_w[:, 2]))


# ---------------------------------------------------------------------------
# 시뮬레이션 뷰 & Articulation & 핑거 접촉력 센서 초기화
# ---------------------------------------------------------------------------
sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view("/World/arm_amr/base_link")
meta = v.shared_metatype
dofs = list(meta.dof_names)
lnk = list(meta.link_names)
L = lnk.index
ai = [dofs.index(j) for j in ARM_JOINTS]
si = [dofs.index("FingerNegativeSlide"), dofs.index("FingerPositiveSlide")]
# 바퀴/조향 DOF (차체 미끄러짐 방지용 브레이크 고정)
wheel_vel_idx = [i for i, n in enumerate(dofs) if "wheel" in n.lower()]
steer_pos_idx = [i for i, n in enumerate(dofs) if "steer" in n.lower()]


def _link_T(T_arr, name):
    t = T_arr[L(name)]
    x, y, z, w = t[3:7]
    return H(t[:3], Gf.Quatd(float(w), float(x), float(y), float(z)))


Tl0 = v.get_link_transforms().reshape(len(lnk), 7)
T_world_base = _link_T(Tl0, "base_link")
T_world_arm0 = _link_T(Tl0, "base_link_0")
T_base_arm0 = np.linalg.inv(T_world_base) @ T_world_arm0
q_init = v.get_dof_positions().reshape(-1)[ai].astype(float)
init_all_pos = v.get_dof_positions().reshape(-1).astype(float)

fwd = T_world_base[:3, 0] * np.array([1.0, 1.0, 0.0])
fwd /= np.linalg.norm(fwd)
side = getattr(builtins, "_tray_dir", np.array([0.0, -1.0, 0.0]))
yaw_turn = (np.arctan2(side[1], side[0]) - np.arctan2(fwd[1], fwd[0]) + np.pi) % (2 * np.pi) - np.pi

bag_info = builtins._bags[0]
tracker = LabBagTracker(st, sv, bag_info)
cfg = bag_info["preset"]

# 강체·연체 공통 핑거 순접촉력 센서 (필터 없이 손가락 자체의 전체 접촉력 측정 -> Tier 1/2/3 모두 동작)
_contact_sens = None
try:
    cand_sens = [sv.create_rigid_contact_view(f"{ARM}/Tool_2FGP20/{f}", []) for f in ("FingerNegative", "FingerPositive")]
    if all(x is not None and x.sensor_count == 1 for x in cand_sens):
        _contact_sens = cand_sens
except Exception as _ce:
    print("[Lab] 순접촉력 센서 생성 경고(위치오차/토크 폴백 사용):", _ce)

SIGN = np.array([1.0, -1.0], dtype=float)
FC = {"cmd": np.zeros(2), "filt": np.zeros(2), "peak": np.zeros(2)}


def _goal_world(grip_world, Rg):
    T = np.eye(4, dtype=float)
    T[:3, :3] = Rg
    T[:3, 3] = grip_world - Rg @ GRIP_OFF
    return T


GRID_SEEDS = [np.radians([0, a2, a3, 0, a5, 0]) for a2 in (20, 45, 70) for a3 in (60, 90, 120) for a5 in (-60, 0, 60)]


def solve_world(g_world, Rg, seed, iters=90):
    for s0 in [seed] + GRID_SEEDS:
        q, ok, _ = ik(T_world_arm0, _goal_world(g_world, Rg), s0, iters=iters)
        if ok:
            return q
    return None


def _plan_current_bag(q_cur):
    pts_b = tracker.get_points_in_base(T_world_base)
    if len(pts_b) < 20:
        return None, {"err": "too_few_pts"}, None
    cands, morph = _gp_mod.generate_grasp_candidates(pts_b)
    passed, rej = _gp_mod.pre_ik_safety_filter(cands)
    sol = _gp_mod.select_best_grasp_with_ik(passed, T_base_arm0, fk, ik, q_cur, iters=65)
    stats = {
        "morphology": morph["morphology"],
        "cands": len(cands),
        "passed": len(passed),
        "rej": rej,
    }
    if sol is None:
        return None, stats, _gp_mod.compute_amr_backoff_pose(pts_b, T_world_base)

    q_ready = sol["q_hover"].copy()
    q_ready[1] = max(float(LO[1]), q_ready[1] - 0.25)
    sol["q_ready"] = q_ready

    # M0609 리치(0.9m) 안에서 높이를 확보하려면 몸쪽(전방 0.48m)으로 살짝 당기며 들어 올려야 IK가 풀림
    Rg_down = np.column_stack([[0.0, 0.0, -1.0], side, np.cross([0.0, 0.0, -1.0], side)])
    lift_tcp_w = (T_world_base[:3, :3] @ sol["tcp_lift_base"]) + T_world_base[:3, 3]
    lift_high_w = np.array([min(float(lift_tcp_w[0]), 0.48), float(lift_tcp_w[1]), CARRY_TCP_Z], dtype=float)
    q_lift_high = solve_world(lift_high_w, Rg_down, sol["q_lift"])
    if q_lift_high is not None:
        sol["q_lift"] = q_lift_high

    q_carry = sol["q_lift"].copy()
    q_carry[0] = float(np.clip(q_carry[0] + yaw_turn, LO[0], HI[0]))
    sol["q_carry"] = q_carry

    # 미니 바구니 위(above: 0.90m, 살짝 안쪽) -> 드롭(drop: 0.72m) -> 후퇴(retreat: 0.92m)
    drop_pt = np.array([BASKET_CENTER_XY[0], BASKET_CENTER_XY[1], 0.72], dtype=float)
    above_pt = np.array([BASKET_CENTER_XY[0], BASKET_CENTER_XY[1] + 0.10, 0.90], dtype=float)
    retreat_pt = np.array([BASKET_CENTER_XY[0], BASKET_CENTER_XY[1] + 0.10, 0.95], dtype=float)

    q_above = solve_world(above_pt, Rg_down, q_carry)
    if q_above is None:
        q_above = q_carry.copy()
    q_drop = solve_world(drop_pt, Rg_down, q_above)
    if q_drop is None:
        q_drop = q_above.copy()
    q_retreat = solve_world(retreat_pt, Rg_down, q_above)
    if q_retreat is None:
        q_retreat = q_above.copy()
    print(f"[LabIK] lift_high={q_lift_high is not None} | above={q_above is not q_carry} | drop={q_drop is not q_above}")

    sol["q_above"] = q_above
    sol["q_drop"] = q_drop
    sol["q_retreat"] = q_retreat
    return sol, stats, None


# ---------------------------------------------------------------------------
# 상태머신 + 정량 지표 수집
# ---------------------------------------------------------------------------
S = {
    "phase": "init",
    "t": 0.0,
    "sol": None,
    "q_from": q_init.copy(),
    "q_to": q_init.copy(),
    "dur": 1.0,
    "slide_cmd": np.array(SLIDE_TRANSIT, dtype=float),
    "grip_force": 0.0,
    "drop_low_s": 0.0,
    "metrics": {
        "preset": cfg["name"],
        "tier": cfg["tier"],
        "pose_mode": cfg["pose_mode"],
        "mass_kg": cfg["mass_kg"],
        "grasp_success": False,
        "max_grip_force_n": 0.0,
        "close_time_s": 0.0,
        "max_slip_mm": 0.0,
        "drop_events": 0,
        "max_bounce_cm": 0.0,
        "settle_time_s": 0.0,
        "final_in_basket": False,
    },
    "lift_ref_offset": None,
    "release_min_z_hist": [],
    "release_prev_c": None,
    "settled_at": None,
    "logged": False,
}
builtins._lab_state = S


def _start_move(phase: str, q_cur: np.ndarray, q_target: np.ndarray, dur: float):
    S["phase"] = phase
    S["t"] = 0.0
    S["q_from"] = q_cur.copy()
    S["q_to"] = q_target.copy()
    S["dur"] = max(0.25, float(dur))


IDX0 = np.array([0], dtype=np.uint32)


def _apply_targets(q_arm: np.ndarray, slide_pair):
    pos_tgt = init_all_pos.copy()
    pos_tgt[ai] = q_arm
    pos_tgt[si[0]] = float(slide_pair[0])
    pos_tgt[si[1]] = float(slide_pair[1])
    for idx in steer_pos_idx:
        pos_tgt[idx] = 0.0
    v.set_dof_position_targets(pos_tgt.astype(np.float32).reshape(1, -1), IDX0)
    if wheel_vel_idx:
        vel_tgt = np.zeros(len(dofs), dtype=np.float32)
        v.set_dof_velocity_targets(vel_tgt.reshape(1, -1), IDX0)


def _read_finger_forces(dt: float) -> np.ndarray:
    if _contact_sens is not None:
        out = []
        for x in _contact_sens:
            f_vec = x.get_net_contact_forces(dt)[0]  # (3,) 강체·연체 구분 없이 손가락에 걸리는 순접촉력
            nrm = float(np.linalg.norm(f_vec))
            out.append(nrm if np.isfinite(nrm) else 0.0)
        return np.array(out, dtype=float)
    try:
        eff = v.get_dof_efforts().reshape(-1)
        return np.array([abs(float(eff[si[0]])), abs(float(eff[si[1]]))], dtype=float)
    except Exception:
        return np.zeros(2, dtype=float)


def _force_update(dt: float):
    meas = _read_finger_forces(dt)
    FC["filt"] = 0.8 * FC["filt"] + 0.2 * meas
    FC["peak"] = np.maximum(FC["peak"], meas)
    f_avg = float(0.5 * (FC["filt"][0] + FC["filt"][1]))
    S["grip_force"] = f_avg
    if float(np.max(meas)) > S["metrics"]["max_grip_force_n"]:
        S["metrics"]["max_grip_force_n"] = round(float(np.max(meas)), 2)

    dt_scale = float(np.clip(dt * 120.0, 0.5, 2.5))
    step_lim = FORCE_STEP_MAX * dt_scale * (3.0 if float(np.max(FC["filt"])) < 2.0 else 1.0)
    slide_cap = float(cfg.get("max_pinch_slide_m", SLIDE_MAX))
    FC["cmd"] = np.clip(
        FC["cmd"] + np.clip((TARGET_GRIP_FORCE_N - FC["filt"]) * FORCE_GAIN * dt_scale, -step_lim, step_lim),
        0.0,
        slide_cap,
    )
    S["slide_cmd"] = FC["cmd"] * SIGN
    return f_avg


def _write_result(note: str = "ok"):
    if S["logged"]:
        return
    S["logged"] = True
    m = dict(S["metrics"])
    m["timestamp"] = datetime.datetime.now().isoformat(timespec="seconds")
    m["note"] = note
    with open(RESULTS_PATH, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(m, ensure_ascii=False) + "\n")
    print("=" * 72)
    print(f"[LabResult] preset={m['preset']} (Tier {m['tier']}, {m['pose_mode']}) | note={note}")
    print(
        f"  파지성공={m['grasp_success']} | 바구니안착={m['final_in_basket']} | "
        f"최대힘={m['max_grip_force_n']}N | 닫힘={m['close_time_s']}s"
    )
    print(
        f"  이송중 최대미끄러짐={m['max_slip_mm']}mm | 낙하={m['drop_events']}회 | "
        f"바구니 튕김={m['max_bounce_cm']}cm | 안착시간={m['settle_time_s']}s"
    )
    print(f"  로그 누적: {RESULTS_PATH}")
    print("=" * 72)


def _interp_q(t_norm: float) -> np.ndarray:
    u = float(np.clip(t_norm, 0.0, 1.0))
    s = u * u * (3.0 - 2.0 * u)
    return S["q_from"] * (1.0 - s) + S["q_to"] * s


def on_step(dt: float):
    if S["phase"] == "done":
        # 완료 후에도 차체 바퀴 정지 유지
        _apply_targets(S["q_to"], SLIDE_TRANSIT)
        return

    q_cur = v.get_dof_positions().reshape(-1)[ai].astype(float)
    T_ee_w = fk(T_world_arm0, q_cur)[-1]
    tcp_w = (T_ee_w[:3, :3] @ GRIP_OFF) + T_ee_w[:3, 3]

    S["t"] += dt
    ph = S["phase"]

    if ph == "init":
        _apply_targets(q_cur, SLIDE_TRANSIT)
        if S["t"] < 0.40:
            return
        sol, stats, backoff = _plan_current_bag(q_cur)
        if sol is None:
            print(f"[Lab] 파지 후보 없음: stats={stats} backoff={backoff}")
            _write_result("no_grasp_candidate")
            S["phase"] = "done"
            return
        S["sol"] = sol
        print(
            f"[Lab] 파지 계획 완료 | morph={stats['morphology']} | "
            f"cands={stats['passed']}/{stats['cands']} | pitch={sol['pitch_deg']}° | "
            f"pre_slide={sol['pre_slide_m']}m"
        )
        _start_move("ready", q_cur, sol["q_ready"], 0.9)
        return

    sol = S["sol"]
    pre_slide = float(sol.get("pre_slide_m", 0.0))
    pre_open_pair = np.array([pre_slide, -pre_slide], dtype=float)

    if ph in ("ready", "hover"):
        q_cmd = _interp_q(S["t"] / S["dur"])
        S["slide_cmd"] = np.array(SLIDE_TRANSIT, dtype=float)
        _apply_targets(q_cmd, S["slide_cmd"])
        if S["t"] >= S["dur"]:
            if ph == "ready":
                _start_move("hover", q_cur, sol["q_hover"], 0.8)
            else:
                _start_move("to_pre", q_cur, sol["q_pre"], 0.9)

    elif ph == "to_pre":
        q_cmd = _interp_q(S["t"] / S["dur"])
        S["slide_cmd"] = pre_open_pair.copy()
        _apply_targets(q_cmd, S["slide_cmd"])
        if S["t"] >= S["dur"]:
            _start_move("approach", q_cur, sol["q_grasp"], 0.9)

    elif ph == "approach":
        path = sol.get("q_cart_path") or [sol["q_pre"], sol["q_grasp"]]
        u = float(np.clip(S["t"] / S["dur"], 0.0, 1.0))
        idx_f = u * (len(path) - 1)
        i0 = int(np.floor(idx_f))
        i1 = min(len(path) - 1, i0 + 1)
        a = idx_f - i0
        q_cmd = path[i0] * (1.0 - a) + path[i1] * a
        S["slide_cmd"] = pre_open_pair.copy()
        _apply_targets(q_cmd, S["slide_cmd"])

        f_now = float(np.max(_read_finger_forces(dt)))
        if (u >= 0.45 and f_now >= EARLY_CONTACT_FORCE_N) or S["t"] >= S["dur"]:
            FC["cmd"] = np.array([pre_slide, pre_slide], dtype=float)
            FC["filt"] = np.zeros(2)
            S["phase"] = "close"
            S["t"] = 0.0
            S["q_to"] = q_cur.copy()

    elif ph == "close":
        # Tier 1 / 2 / 3 모두 동일한 순접촉력 기반 힘 제어 (필터 없는 get_net_contact_forces)
        f = _force_update(dt)
        _apply_targets(S["q_to"], S["slide_cmd"])
        # 실제 손가락 위치가 명령보다 막혀 있는지(위치 오차)도 함께 참고
        cur_s = v.get_dof_positions().reshape(-1)[si]
        pos_stall = float(np.mean(np.abs(S["slide_cmd"] - cur_s))) >= 0.004
        closed_enough = (
            (f >= TARGET_GRIP_FORCE_N * 0.72 and S["t"] >= 0.55)
            or (pos_stall and f >= 25.0 and S["t"] >= 0.85)
            or (S["t"] >= CLOSE_TIMEOUT_S)
        )
        if closed_enough:
            S["metrics"]["close_time_s"] = round(S["t"], 2)
            bag_c, _ = tracker.get_world_stats()
            S["lift_ref_offset"] = bag_c - tcp_w
            _start_move("lift", q_cur, sol["q_lift"], 1.1)

    elif ph in ("lift", "carry", "above", "drop"):
        # [Step 1] 이송 중에는 close 종료 시점의 손가락 폭(S["slide_cmd"])을 고정(Hold)해
        # 힘 피드백 미세 진동과 이동 관성의 공진을 차단 (접촉력은 모니터링 전용으로만 읽기)
        meas = _read_finger_forces(dt)
        f = float(0.5 * (meas[0] + meas[1]))
        S["grip_force"] = f
        q_cmd = _interp_q(S["t"] / S["dur"])
        _apply_targets(q_cmd, S["slide_cmd"])

        bag_c, _ = tracker.get_world_stats()
        if S["lift_ref_offset"] is not None:
            slip_m = float(np.linalg.norm((bag_c - tcp_w) - S["lift_ref_offset"]))
            if slip_m * 1000.0 > S["metrics"]["max_slip_mm"]:
                S["metrics"]["max_slip_mm"] = round(slip_m * 1000.0, 1)
        if _contact_sens is not None and f < DROP_LOSS_FORCE_N:
            S["drop_low_s"] += dt
            if S["drop_low_s"] >= 0.25:
                S["metrics"]["drop_events"] += 1
                S["drop_low_s"] = 0.0
        else:
            S["drop_low_s"] = 0.0

        if S["t"] >= S["dur"]:
            if ph == "lift":
                _, min_z = tracker.get_world_stats()
                S["metrics"]["grasp_success"] = bool(min_z > 0.12)
                _start_move("carry", q_cur, sol["q_carry"], 1.3)
            elif ph == "carry":
                _start_move("above", q_cur, sol["q_above"], 1.0)
            elif ph == "above":
                _start_move("drop", q_cur, sol["q_drop"], 0.8)
            elif ph == "drop":
                S["phase"] = "release"
                S["t"] = 0.0
                S["q_to"] = q_cur.copy()

    elif ph == "release":
        S["slide_cmd"] = np.array(SLIDE_OPEN_MAX, dtype=float)
        _apply_targets(S["q_to"], S["slide_cmd"])
        if S["t"] >= 0.55:
            S["release_min_z_hist"] = []
            S["release_prev_c"] = None
            S["settled_at"] = None
            _start_move("settle", q_cur, sol["q_retreat"], SETTLE_OBSERVE_S)

    elif ph == "settle":
        q_cmd = _interp_q(min(1.0, S["t"] / 0.7))
        S["slide_cmd"] = np.array(SLIDE_TRANSIT, dtype=float)
        _apply_targets(q_cmd, S["slide_cmd"])

        bag_c, min_z = tracker.get_world_stats()
        S["release_min_z_hist"].append(min_z)
        if len(S["release_min_z_hist"]) > 5:
            z_arr = np.array(S["release_min_z_hist"])
            first_hit = np.where(z_arr <= BASKET_FLOOR_Z + 0.04)[0]
            if len(first_hit) > 0:
                after = z_arr[first_hit[0]:]
                bounce_cm = float(max(0.0, (np.max(after) - np.min(after)) * 100.0))
                if bounce_cm > S["metrics"]["max_bounce_cm"]:
                    S["metrics"]["max_bounce_cm"] = round(bounce_cm, 2)

        if S["release_prev_c"] is not None:
            speed = float(np.linalg.norm(bag_c - S["release_prev_c"]) / max(dt, 1e-4))
            if speed < 0.03 and S["t"] > 0.25 and S["settled_at"] is None:
                S["settled_at"] = round(S["t"], 2)
        S["release_prev_c"] = bag_c.copy()

        if S["t"] >= SETTLE_OBSERVE_S:
            S["metrics"]["settle_time_s"] = S["settled_at"] if S["settled_at"] is not None else round(SETTLE_OBSERVE_S, 2)
            in_x = abs(bag_c[0] - BASKET_CENTER_XY[0]) <= BASKET_HALF_XY
            in_y = abs(bag_c[1] - BASKET_CENTER_XY[1]) <= BASKET_HALF_XY
            in_z = bag_c[2] >= BASKET_FLOOR_Z - 0.02
            S["metrics"]["final_in_basket"] = bool(in_x and in_y and in_z)
            _write_result("completed")
            S["phase"] = "done"


def _on_step_safe(dt: float):
    try:
        on_step(dt)
    except Exception:
        import traceback
        tb = traceback.format_exc()
        builtins._lab_autoplay_err = tb
        Path("/tmp/lab_autoplay_err.txt").write_text(tb, encoding="utf-8")
        print("[LabControl ERROR]\n" + tb)
        S["phase"] = "done"


builtins._lab_pick_sub = _px.get_physx_interface().subscribe_physics_step_events(_on_step_safe)
print(f"[LabControl] 시작됨 | preset='{cfg['name']}' (Tier {cfg['tier']}) | Play 상태에서 자동 파지·하차·측정 진행")
