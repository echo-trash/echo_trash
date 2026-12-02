# 3단계(autoplay가 Play 시 실행): 형상 적응형 5단계 안전 파지 파이프라인 연동
# - Step 1: TargetGeometryProvider로 AMR base_link 기준 3D 표면 점군 추출 (USD pivot/Y-up 무관)
# - Step 2: Z-Slicing + 3D PCA 기반 형상·기울기 적응형 다중 파지 후보(T_grasp) 생성
# - Step 3: 거리 연동 접근 원뿔 & 전체 공구 OBB 스윕 볼륨 Pre-IK 충돌 필터
# - Step 4: (T_pre, T_grasp) 쌍 전신 이격 검증 IK 및 다중 기준 스코어링
# - Step 5: 직선 보간(Cartesian Linear) 하강 파지 및 도달 불가 시 REPOSITION_AMR 백오프 산출

import builtins
import importlib
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import omni.graph.core as _og
import omni.physx
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation as _Rot


def _repo_root() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    cands = []
    f = globals().get("__file__")
    if f:
        p = Path(f).resolve()
        cands.extend([p] + list(p.parents))
    cands.extend([Path.cwd()] + list(Path.cwd().parents))
    cands.extend([Path.home() / "workspace" / "echo_trash", Path.home() / "echo_trash"])
    for c in cands:
        if (c / "AGENTS.md").is_file() and (c / "assets" / "robot").is_dir():
            return c
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")


_DEMO_DIR = str(_repo_root() / "assets/robot/mobile_manipulator/demo_bag_pick")
if _DEMO_DIR not in sys.path:
    sys.path.insert(0, _DEMO_DIR)

def _load_fresh(_name: str):
    """Isaac(Kit) 은 켜 둔 동안 고친 모듈도 import 시 옛 .pyc 를 씀 (11-30 확인: pop + import 해도 새 함수 없음)
    → 소스를 직접 컴파일해 새 모듈로 등록 (Play 할 때마다 최신 플래너 반영)."""
    import types
    _fp = os.path.join(_DEMO_DIR, _name + ".py")
    _m = types.ModuleType(_name)
    _m.__file__ = _fp
    sys.modules[_name] = _m
    exec(compile(open(_fp, encoding="utf-8").read(), _fp, "exec"), _m.__dict__)
    return _m


importlib.invalidate_caches()
_tg_mod = _load_fresh("target_geometry")
_gp_mod = _load_fresh("grasp_planner")

# ---------------------------------------------------------------------------
# 주변 장애물 → 파지 계획에 전달 (11-30 사용자 승인: 그리퍼가 문에 걸려 차체가 끌려간 문제)
#   문 AABB 를 문 면 방향으로 DOOR_WALL_EXTEND_M 만큼 넓혀 문틀·주변 벽까지 덮음 (복도 벽은 메시 하나라 AABB 로 못 씀)
#   + 이번 문에서 그리퍼가 '봉투 말고' 닿았던 곳 (builtins._env_contact_pts, nav_pick_bag 가 문 바뀔 때 비움)
# ---------------------------------------------------------------------------
DOOR_WALL_EXTEND_M = 0.0          # 문 양옆으로 벽 취급할 길이 (11-30: 복도 벽면을 직접 넣으므로 0, 예전 0.8)
# 벽을 아는 파지 (11-30 사용자 승인): 복도 벽면 + 장애물도 장애물 목록에
WALL_MESH_ROOT = "/World/Corridor_All/Corridor"
OBSTACLE_ROOT = "/World/Corridor_All/Obstacles"
WALL_MIN_HEIGHT_M = 0.5           # 이보다 높은 수직면만 벽으로 (걸레받이·바닥 제외)
WALL_BACK_THICK_M = 0.30          # 벽면 뒤(로봇 반대쪽)로 두께를 줌 → 벽을 뚫고 나간 점도 '안'으로 잡힘
ENV_NEAR_M = 2.5                  # 차체에서 이 거리 안의 벽·장애물만 (계산량)
CONTACT_BOX_HALF_M = 0.05         # 닿았던 점 둘레 상자 반폭
BASE_DRAG_LIMIT_M = 0.05          # 파지 중 차체가 이만큼 밀리면 즉시 중단 (끌려감)
BASE_DRAG_LIMIT_DEG = 5.0
DRAG_DIAG_M, DRAG_DIAG_DEG = 0.01, 0.5   # [진단] 이만큼 밀리기 시작하면 원인 기록 (동작은 안 바꿈)
DRAG_DIAG_R = 0.08                        # [진단] 팔 링크 주변 이 반경 안의 다른 물체 = 닿은 것으로 봄


def _drag_diag(v, lnk):
    """[진단 11-30] 차체가 밀릴 때 원인 후보: ① 브레이크 풀림(주행 명령) ② 팔 몸통이 문·벽에 닿음"""
    out = {}
    try:
        import omni.graph.core as _og
        _c = "/World/arm_amr/steering_wheel_controller"
        out["brake"] = bool(_og.Controller.attribute(f"{_c}/wheel_brake.outputs:brakeEngaged").get())
        out["cmd"] = [round(float(_og.Controller.attribute(f"{_c}/cmd_watchdog.outputs:{k}").get()), 4)
                      for k in ("Linear_X", "Linear_Y", "Angular_Z")]
        _dn = list(v.shared_metatype.dof_names)
        out["wheel_k"] = float(np.min(v.get_dof_stiffnesses().reshape(-1)[[_dn.index(w) for w in ("fl_wheel", "rl_wheel", "rr_wheel", "fr_wheel")]]))
    except Exception as e:  # noqa: BLE001
        out["brake_err"] = str(e)[:80]
    try:
        from omni.physx import get_physx_scene_query_interface
        _sq = get_physx_scene_query_interface()
        _lt = v.get_link_transforms().reshape(len(lnk), 7)
        hits = {}
        for i, ln in enumerate(lnk):
            if not (ln.startswith("link_") or ln in ("tool0", "Housing") or "Finger" in ln):
                continue
            _found = []

            def _rep(h, _f=_found):
                pth = str(h.rigid_body)
                if "/World/arm_amr" not in pth:
                    _f.append(pth.replace("/World/", ""))
                return True
            _sq.overlap_sphere(DRAG_DIAG_R, tuple(float(x) for x in _lt[i, :3]), _rep, False)
            if _found:
                hits[ln] = sorted(set(_found))[:3]
        out["arm_touch"] = hits or "없음"
    except Exception as e:  # noqa: BLE001
        out["touch_err"] = str(e)[:80]
    return out
FREE_HOLD_S = 0.6                 # 닿음 감지 후 팔을 멈추고 그리퍼를 여는 시간 (걸린 것부터 풀기)


def _rect_dist_xy(lo, hi, xy) -> float:
    d = np.maximum(np.maximum(lo[:2] - xy, xy - hi[:2]), 0.0)
    return float(np.linalg.norm(d))


def _wall_boxes_world(base_xy: np.ndarray) -> list:
    """복도 메시의 수직 벽면(삼각형) → 얇은 상자. 로봇 반대쪽으로 WALL_BACK_THICK_M 두께 (축 정렬 벽만)"""
    _st = omni.usd.get_context().get_stage()
    root = _st.GetPrimAtPath(WALL_MESH_ROOT)
    out, seen = [], set()
    for p in (Usd.PrimRange(root) if root.IsValid() else []):
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        P = np.array(m.GetPointsAttr().Get() or [], dtype=float)
        if len(P) == 0:
            continue
        M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)
        W = (np.c_[P, np.ones(len(P))] @ M)[:, :3]
        idx = np.array(m.GetFaceVertexIndicesAttr().Get(), dtype=int)
        k = 0
        for c in m.GetFaceVertexCountsAttr().Get():
            f = W[idx[k:k + c]]; k += c
            lo, hi = f.min(0), f.max(0)
            ext = hi - lo
            if ext[2] < WALL_MIN_HEIGHT_M:
                continue
            ax_ = 0 if ext[0] <= 0.02 else (1 if ext[1] <= 0.02 else -1)   # 벽면에 수직인 축 (x=const 면이면 0)
            if ax_ < 0 or _rect_dist_xy(lo, hi, base_xy) > ENV_NEAR_M:
                continue
            key = tuple(np.round(np.r_[lo, hi], 2))
            if key in seen:
                continue
            seen.add(key)
            lo, hi = lo.copy(), hi.copy()
            if base_xy[ax_] < lo[ax_]:
                hi[ax_] = lo[ax_] + WALL_BACK_THICK_M      # 로봇이 작은 쪽 → 벽 뒤는 큰 쪽
            else:
                lo[ax_] = hi[ax_] - WALL_BACK_THICK_M
            out.append((lo, hi))
    return out


def _obstacle_boxes_world(base_xy: np.ndarray) -> list:
    """장애물(자전거·소화기·상자) 메시별 AABB (소화기 3개가 한 prim 이라 메시 단위)"""
    _st = omni.usd.get_context().get_stage()
    _bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    root = _st.GetPrimAtPath(OBSTACLE_ROOT)
    out = []
    for p in (Usd.PrimRange(root) if root.IsValid() else []):
        if not p.IsA(UsdGeom.Mesh):
            continue
        r = _bc.ComputeWorldBound(p).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        lo, hi = np.array(r.GetMin(), dtype=float), np.array(r.GetMax(), dtype=float)
        if _rect_dist_xy(lo, hi, base_xy) <= ENV_NEAR_M:
            out.append((lo, hi))
    return out


def _env_boxes_world(base_xy: Optional[np.ndarray] = None):
    _st = omni.usd.get_context().get_stage()
    _bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    out = []
    _doors = _st.GetPrimAtPath("/World/Corridor_All/Doors")
    if _doors.IsValid():
        for _d in _doors.GetChildren():
            _r = _bc.ComputeWorldBound(_d).ComputeAlignedRange()
            lo, hi = np.array(_r.GetMin(), dtype=float), np.array(_r.GetMax(), dtype=float)
            ax_ = 0 if (hi[0] - lo[0]) > (hi[1] - lo[1]) else 1        # 문 면이 뻗은 축
            lo[ax_] -= DOOR_WALL_EXTEND_M; hi[ax_] += DOOR_WALL_EXTEND_M
            out.append((lo, hi))
    for _p in getattr(builtins, "_env_contact_pts", None) or []:
        _p = np.asarray(_p, dtype=float)
        out.append((_p - CONTACT_BOX_HALF_M, _p + CONTACT_BOX_HALF_M))
    n_door_contact = len(out)
    if base_xy is not None:
        walls = _wall_boxes_world(np.asarray(base_xy, dtype=float)[:2])
        obst = _obstacle_boxes_world(np.asarray(base_xy, dtype=float)[:2])
        out += walls + obst
        print(f"[pick] 주변 장애물: 문·닿은 곳 {n_door_contact} + 벽면 {len(walls)} + 장애물 {len(obst)} (차체 {ENV_NEAR_M} m 안)", flush=True)
    return out


_gp_mod.ENV_BOXES_WORLD = _env_boxes_world()   # 차체 위치를 알면 아래에서 벽·장애물까지 다시 채움
print(f"[pick] 주변 장애물 {len(_gp_mod.ENV_BOXES_WORLD)}개 반영 (문+벽, 닿았던 곳 {len(getattr(builtins, '_env_contact_pts', None) or [])})", flush=True)

# ---------------------------------------------------------------------------
# 실행 및 제어 상수 (단위: m, rad, s, N)
# ---------------------------------------------------------------------------
ARM = getattr(builtins, "_arm_prim", "/World/arm_amr/m1013_2fgp20")
VARIANT = getattr(builtins, "_arm_variant", "m0609c")
M0609C = VARIANT == "m0609c"

LITE_DEMO = bool(getattr(builtins, "_lite_demo", True))   # 파지 단독 데모 중 불필요한 2대분 HD 카메라/PointCloud/라이다 세션 비활성화
                                     # (Nav2 와 같이 쓸 땐 builtins._lite_demo = False → 라이다 유지, nav_pick_bag.py)
PICK_ONLY = False                    # True = 집어 들고 HOLD_S 버티기까지만 수행
HOLD_S = 5.0

CARRY_Z = 1.15                       # 운반 시 파지점 월드 높이 (m)
DROP_EXTRA = 0.05                    # 트레이 테두리 위 추가 여유 높이 (m)
GRASP_DZ_DROP = -0.07 if M0609C else 0.0
GRASP_DEPTH_DROP = 0.015 if M0609C else 0.0

FORCE_GRIP = M0609C
FORCE_GAIN = 1e-5                    # m/N, 스텝당 접촉력 닫힘 보정 게인
FORCE_STEP_MAX = 0.00035             # m, 접촉 후 스텝당 최대 슬라이드 변화량
SLIDE_MAX = 0.085                    # m, 접촉력 제어 시 최대 닫힘 한계
CLOSE_TIMEOUT_S = 2.5
EARLY_CONTACT_FORCE_N = 5.0          # 직선 하강(approach) 중 조기 접촉 전환 임계값 (N)
GRIP_FORCE_N = 100.0                 # 핑거당 파지 목표 접촉력 (N). 11-30 사용자: 85 → 100 (팔 USD echo:targetPadForceN 85 대신 이 값 사용)
TILT_LIMIT_DEG = 10.0                # 차체 기울기 안전 인터락 (deg). 11-30 사용자: 5 → 10
EARLY_CONTACT_MIN_S = 0.45           # 직선 하강 45% 이후 조기 접촉 감시 시작

REPLAN_POS_THRESH_M = 0.040          # 실시간 추적: 봉투 이동 4 cm 이상 시 재탐색/재계획
REPLAN_ROT_THRESH_DEG = 15.0         # 실시간 추적: 봉투 회전 15° 이상 시 재탐색/재계획
REPLAN_INTERVAL_S = 0.45             # 실시간 재계획 최소 주기 (프레임 저하 방지)
RESCAN_HOLD_S = 0.50                 # 후진 후 탐색 자세에서 Mock 카메라 재인식 대기 시간 (s)
FLYBY_RAD = 0.14                     # ready/hover 경유점 연속 통과 여유 각도 (rad)
VMAX = 0.85                          # 빈손 관절 이동 최대 속도 (rad/s)
# 재배치 모드 (11-30, jhk): True 면 '못 잡음 / 미끄러짐' 때 제자리 재시도 대신 팔을 접고 AMR 재배치 요청을 결과로 남김
#  결과(S["result"]) = PickTrash.srv 응답 확장안: success / message / need_reposition / suggested_base_pose / reposition_reason
#  실제 이동은 코디네이터(Part 2 역할, pick_with_reposition.py)가 /arm_robot/cmd_vel 로 수행한 뒤 이 스크립트를 다시 실행
REPOSITION_MODE = bool(getattr(builtins, "_reposition_mode", False))
# 자리 미리 고르기 (12-02, WORKLOG 62, 사용자): YOLO 로 봉투를 찾은 직후, 다가가기 전에 '지금 자리에서 잡히는지' 계획만 세워 봄.
#   잡히면 result = {success, plan_only, need_reposition False} → 그대로 파지 / 안 잡히면 기존 재배치 계산으로 갈 자리 제안.
#   팔은 안 움직임 (nav_pick_bag 의 홈 되돌리기만). 점군 = YOLO 마스크 + depth (builtins._pc_scan, source 'yolo')
PLAN_ONLY = bool(getattr(builtins, "_plan_only", False))
TRAY_KEEPOUT_M = 0.80                 # Tray 차체 중심에서 이 반경 안 정차 금지 (두 차체 길이 0.752 m + 여유 5 cm)

ARMJ = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
CHAIN = [
    "Model/base_link", "Model/link_1", "Model/link_2", "Model/link_3",
    "Model/link_4", "Model/link_5", "Model/link_6", "Model/tool0", "Tool_2FGP20/Housing",
]
GRIP_OFF = np.array([0.295 if M0609C else 0.28, 0.0, 0.0], dtype=float)
OPEN = (0.0, 0.0)
SLIDE_TRANSIT = (0.060, -0.060)      # 이동 중(ready/hover) 차체 간섭 최소화용 반닫힘 폭
SLIDE_CLOSE = (0.12, -0.12)

for _k in ("_pick_sub", "_avoid_sub", "_fold_sub", "_drive_sub", "_look_sub"):   # _look_sub = 주행 내려다보기 자세 유지
    _sub = getattr(builtins, _k, None)
    if _sub is not None:
        _sub.unsubscribe()
        setattr(builtins, _k, None)

st = omni.usd.get_context().get_stage()
if LITE_DEMO:
    _heavy_nodes = (
        "FrontCamRenderProduct", "FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo",
        "LidarRenderProduct", "LidarScan", "LidarScanAssembler",
    )
    for _base in ("/World/arm_amr/ROS_Sensors", "/World/tray_amr/ROS_Sensors"):
        for _hn in _heavy_nodes:
            _hp = st.GetPrimAtPath(f"{_base}/{_hn}")
            if _hp.IsValid():
                _hp.SetActive(False)


# ---------------------------------------------------------------------------
# USD 관절 기구학 체인 (FK / 수치 감쇠 최소자승 IK)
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
    assert b0 == f"{ARM}/{a}", (b, b0)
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


_AX_IDX = {"X": 0, "Y": 1, "Z": 2}


def _rotvec_fast(Re: np.ndarray) -> np.ndarray:
    """scipy 호출 없이 순수 NumPy로 3x3 회전행렬의 회전벡터(axis * angle) 계산 (~6배 빠름)."""
    tr = float(np.clip((Re[0, 0] + Re[1, 1] + Re[2, 2] - 1.0) * 0.5, -1.0, 1.0))
    th = float(np.arccos(tr))
    if th < 1e-6:
        return np.zeros(3, dtype=float)
    s = np.sin(th)
    if abs(s) < 1e-6:
        # 180° 근방 특이 처리
        return _Rot.from_matrix(Re).as_rotvec()
    return (th / (2.0 * s)) * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=float)


def ik(T_base, T_goal, q0, iters=80):
    """해석적 기하 야코비안 기반 감쇠 최소자승 IK (유한차분 대비 ~10배 고속)."""
    q = q0.copy()
    p_goal = T_goal[:3, 3]
    R_goal = T_goal[:3, :3]
    eye6 = 1e-3 * np.eye(6, dtype=float)
    for _ in range(iters):
        T = T_base.copy()
        j_pos = []
        j_ax = []
        ji = 0
        for J0, J1i, ax, _, _, _ in links_seq:
            if ax is not None:
                Tj = T @ J0
                j_pos.append(Tj[:3, 3])
                j_ax.append(Tj[:3, _AX_IDX[ax]])
                T = Tj @ axis_rot(ax, q[ji]) @ J1i
                ji += 1
            else:
                T = T @ J0 @ J1i
        p_ee = T[:3, 3]
        ep = p_goal - p_ee
        ang = _rotvec_fast(R_goal @ T[:3, :3].T)
        ew = 0.3 * ang
        if (ep[0] * ep[0] + ep[1] * ep[1] + ep[2] * ep[2] < 1e-6) and (ew[0] * ew[0] + ew[1] * ew[1] + ew[2] * ew[2] < 9e-6):
            return q, True, np.concatenate([ep, ew])
        Jm = np.empty((6, 6), dtype=float)
        for k in range(6):
            ax_k = j_ax[k]
            Jm[:3, k] = np.cross(ax_k, p_ee - j_pos[k])
            Jm[3:, k] = 0.3 * ax_k
        e = np.concatenate([ep, ew])
        q = np.clip(q + Jm.T @ np.linalg.solve(Jm @ Jm.T + eye6, e), LO, HI)
    return q, False, np.concatenate([p_goal - fk(T_base, q)[-1][:3, 3], 0.3 * _rotvec_fast(R_goal @ fk(T_base, q)[-1][:3, :3].T)])


sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view("/World/arm_amr/base_link")
m = v.shared_metatype
dofs = list(m.dof_names)
lnk = list(m.link_names)
L = lnk.index
ai = [dofs.index(j) for j in ARMJ]
si = [dofs.index("FingerNegativeSlide"), dofs.index("FingerPositiveSlide")]


def link_T(T_arr, name):
    t = T_arr[L(name)]
    x, y, z, w = t[3:7]
    return H(t[:3], Gf.Quatd(float(w), float(x), float(y), float(z)))


Tl = v.get_link_transforms().reshape(len(lnk), 7)
q_now = v.get_dof_positions().reshape(-1)[ai].astype(float)
T_world_base = link_T(Tl, "base_link")
_gp_mod.ENV_BOXES_WORLD = _env_boxes_world(T_world_base[:2, 3])   # 문·닿은 곳 + 복도 벽면 + 장애물
T_world_arm0 = link_T(Tl, "base_link_0")
T_base_arm0 = np.linalg.inv(T_world_base) @ T_world_arm0

F0 = fk(T_world_arm0, q_now)
fk_err = {
    n.split("/")[-1]: round(float(np.linalg.norm(F0[i][:3, 3] - link_T(Tl, n.split("/")[-1])[:3, 3])) * 1000, 2)
    for i, n in enumerate(CHAIN) if n.split("/")[-1] in lnk and n != "Model/base_link"
}
print("FK 대조 (mm):", fk_err)

fwd = T_world_base[:3, 0] * np.array([1.0, 1.0, 0.0])
fwd /= np.linalg.norm(fwd)
side = builtins._tray_dir
if REPOSITION_MODE and builtins._bags:
    # 차가 옮겨지면 처음 스폰 때의 '오른쪽' 방향이 더는 맞지 않음 → 팔 바닥에서 투입 위치(바구니) 방향으로 다시 계산
    _to_drop = builtins._bags[0]["drop"][:2] - T_world_arm0[:2, 3]
    side = np.array([_to_drop[0], _to_drop[1], 0.0]) / max(1e-6, float(np.linalg.norm(_to_drop)))
R_front = np.column_stack([fwd, np.cross([0, 0, 1], fwd), [0, 0, 1]])
R_side = np.column_stack([side, np.cross([0, 0, 1], side), [0, 0, 1]])
yaw_turn = (np.arctan2(side[1], side[0]) - np.arctan2(fwd[1], fwd[0]) + np.pi) % (2 * np.pi) - np.pi


def goal_world(grip_world, Rg):
    T = np.eye(4, dtype=float)
    T[:3, :3] = Rg
    T[:3, 3] = grip_world - Rg @ GRIP_OFF
    return T


GRID_M1013 = [np.radians([0, a2, a3, 0, a5, 0]) for a2 in (20, 45, 70) for a3 in (60, 90, 120) for a5 in (-60, 0, 60)]


def solve_world(g, Rg, seed, local, avoid_singular=False, ref=None, iters=100, T_arm=None):
    T_arm = T_world_arm0 if T_arm is None else T_arm      # 재배치 후보 검사 때는 가상 팔 위치
    best = None
    ref = seed if ref is None else ref
    seeds = [seed] if local else [seed] + GRID_M1013
    for idx, s0 in enumerate(seeds):
        q, ok, _ = ik(T_arm, goal_world(g, Rg), s0, iters=iters)
        if ok and avoid_singular and abs(np.degrees(q[4])) < 10:
            continue
        if ok and local and np.max(np.abs(np.degrees(q - seed)[1:5])) > 85:
            continue
        if ok:
            if best is None or np.max(np.abs(q - ref)) < np.max(np.abs(best - ref)):
                best = q
            if idx == 0:
                return best
    return best


bag_views = {bg["name"]: sv.create_rigid_body_view(bg["path"]) for bg in builtins._bags}


def bag_pos():
    return {k: np.round(bv.get_transforms().reshape(-1)[:3], 3).tolist() for k, bv in bag_views.items()}


def tray_kg():
    return round(float(_og.Controller.attribute("/World/tray_amr/ROS_Sensors/WeightSensor.outputs:weightKg").get()), 2)


# ---------------------------------------------------------------------------
# Step 1 어댑터 초기화 및 5단계 통합 플래너 래퍼 (M0609C)
# ---------------------------------------------------------------------------
# [12-01 jhk] 손목 카메라 점군(pc_scan.py → builtins._pc_scan)이 이 봉투 것이면 카메라 점군 자리(PointCloudGeometryProvider) 사용,
#   아니면 예전처럼 봉투 3D 모델(USD 메시) 점군. 잡을 곳 계산부터 끝까지는 같은 코드 (플래너는 점군만 입력으로 씀)
_pcs = getattr(builtins, "_pc_scan", None)
if isinstance(_pcs, dict) and any(_pcs.get("bag_path") == bg["path"] for bg in builtins._bags) and len(_pcs.get("pts_world", [])) >= 50:
    geom_provider = _tg_mod.PointCloudGeometryProvider()
    for bg in builtins._bags:
        if bg["path"] == _pcs["bag_path"]:
            geom_provider.update_cloud_in_world(bg["name"], np.asarray(_pcs["pts_world"], dtype=float))
    GEOM_SOURCE = f"camera ({_pcs.get('door')}, 시점 {_pcs.get('views')}, 원본 {_pcs.get('n_raw')}점)"
else:
    geom_provider = _tg_mod.UsdMeshGeometryProvider(
        stage=st,
        bag_prim_paths={bg["name"]: bg["path"] for bg in builtins._bags},
        bag_rigid_views=bag_views,
    )
    GEOM_SOURCE = "usd_mesh"
print(f"[pick] 봉투 점군 출처: {GEOM_SOURCE}", flush=True)

_SHOW_IK_MARKERS = os.environ.get("ECHO_IK_MARKERS", "1").strip().lower() not in ("0", "false", "no", "off")
_MK_ROOT = "/World/IK_Targets"
if st.GetPrimAtPath(_MK_ROOT).IsValid():
    st.RemovePrim(_MK_ROOT)
if _SHOW_IK_MARKERS:
    UsdGeom.Xform.Define(st, _MK_ROOT)

_RAINBOW = {
    "ready": (1.0, 0.15, 0.15),     # 1. 빨강
    "hover": (1.0, 0.50, 0.10),     # 2. 주황
    "pre": (1.0, 0.90, 0.10),       # 3. 노랑
    "grasp": (0.15, 0.85, 0.25),    # 4. 초록
    "lift": (0.15, 0.55, 1.0),      # 5. 파랑
    "carry": (0.25, 0.20, 0.85),    # 6. 남색
    "above": (0.65, 0.20, 0.95),    # 7. 보라
    "drop": (0.95, 0.30, 0.80),     # 8. 분홍
    "retreat": (0.85, 0.90, 0.95),  # 9. 하양
}


def _set_marker(key: str, pos_w: np.ndarray, dir_w: np.ndarray, color: tuple, ok: bool = True):
    if not _SHOW_IK_MARKERS:
        return
    sp_path = f"{_MK_ROOT}/{key}"
    arr_path = f"{_MK_ROOT}/{key}_dir"
    col = color if ok else (0.05, 0.05, 0.05)
    sp_p = st.GetPrimAtPath(sp_path)
    if not sp_p.IsValid():
        sp = UsdGeom.Sphere.Define(st, sp_path)
        sp.CreateRadiusAttr(0.024 if ok else 0.040)
        sp.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        UsdGeom.Xformable(sp).AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos_w]))
        arr = UsdGeom.Cube.Define(st, arr_path)
        arr.CreateSizeAttr(1.0)
        arr.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        axf = UsdGeom.Xformable(arr)
        axf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in (pos_w + dir_w * 0.06)]))
        axf.AddRotateZOp().Set(float(np.degrees(np.arctan2(dir_w[1], dir_w[0]))))
        axf.AddScaleOp().Set(Gf.Vec3f(0.10, 0.012, 0.012))
    else:
        sp_p.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*[float(v) for v in pos_w]))
        UsdGeom.Sphere(sp_p).GetDisplayColorAttr().Set([Gf.Vec3f(*col)])
        arr_p = st.GetPrimAtPath(arr_path)
        if arr_p.IsValid():
            arr_p.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*[float(v) for v in (pos_w + dir_w * 0.06)]))
            arr_p.GetAttribute("xformOp:rotateZ").Set(float(np.degrees(np.arctan2(dir_w[1], dir_w[0]))))


def _set_backoff_marker(backoff_info: Optional[Dict], cur_base_xy: Optional[np.ndarray] = None):
    """차체 재배치가 필요할 때 바닥 목표 원판 + 차체 위 이동 방향 화살표를 표시."""
    if not _SHOW_IK_MARKERS:
        return
    bp = f"{_MK_ROOT}/amr_backoff"
    sh_p = f"{_MK_ROOT}/amr_backoff_shaft"
    tip_p = f"{_MK_ROOT}/amr_backoff_tip"
    if backoff_info is None:
        for _p in (bp, sh_p, tip_p):
            pr = st.GetPrimAtPath(_p)
            if pr.IsValid():
                UsdGeom.Imageable(pr).MakeInvisible()
        return

    xy = np.array(backoff_info["target_base_world_xy"], dtype=float)
    b_xy = cur_base_xy if cur_base_xy is not None else T_world_base[:2, 3]
    dv = xy - b_xy
    dist = float(np.linalg.norm(dv))
    u = dv / dist if dist > 1e-3 else fwd[:2]
    yaw_deg = float(np.degrees(np.arctan2(u[1], u[0])))
    arrow_len = float(np.clip(dist, 0.22, 0.55))
    # 색상: 너무 멀어 전진 필요 = 시안(하늘), 너무 가까워 후진 필요 = 주황빨강
    col = (1.0, 0.35, 0.15) if "close" in backoff_info.get("reason", "") else (0.1, 0.9, 0.95)

    prim = st.GetPrimAtPath(bp)
    if not prim.IsValid():
        cyl = UsdGeom.Cylinder.Define(st, bp)
        cyl.CreateRadiusAttr(0.20)
        cyl.CreateHeightAttr(0.015)
        cyl.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        UsdGeom.Xformable(cyl).AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), 0.02))
    else:
        UsdGeom.Imageable(prim).MakeVisible()
        UsdGeom.Cylinder(prim).GetDisplayColorAttr().Set([Gf.Vec3f(*col)])
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(float(xy[0]), float(xy[1]), 0.02))

    # 차체 상공(z=0.52m) 이동 방향 화살표 (막대 + 끝 구)
    mid_xy = b_xy + u * (0.5 * arrow_len)
    tip_xy = b_xy + u * (arrow_len + 0.04)
    sp_sh = st.GetPrimAtPath(sh_p)
    if not sp_sh.IsValid():
        cb = UsdGeom.Cube.Define(st, sh_p)
        cb.CreateSizeAttr(1.0)
        cb.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        xf = UsdGeom.Xformable(cb)
        xf.AddTranslateOp().Set(Gf.Vec3d(float(mid_xy[0]), float(mid_xy[1]), 0.52))
        xf.AddRotateZOp().Set(yaw_deg)
        xf.AddScaleOp().Set(Gf.Vec3f(arrow_len, 0.035, 0.035))
    else:
        UsdGeom.Imageable(sp_sh).MakeVisible()
        UsdGeom.Cube(sp_sh).GetDisplayColorAttr().Set([Gf.Vec3f(*col)])
        sp_sh.GetAttribute("xformOp:translate").Set(Gf.Vec3d(float(mid_xy[0]), float(mid_xy[1]), 0.52))
        sp_sh.GetAttribute("xformOp:rotateZ").Set(yaw_deg)
        sp_sh.GetAttribute("xformOp:scale").Set(Gf.Vec3f(arrow_len, 0.035, 0.035))

    sp_tip = st.GetPrimAtPath(tip_p)
    if not sp_tip.IsValid():
        sp = UsdGeom.Sphere.Define(st, tip_p)
        sp.CreateRadiusAttr(0.055)
        sp.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        UsdGeom.Xformable(sp).AddTranslateOp().Set(Gf.Vec3d(float(tip_xy[0]), float(tip_xy[1]), 0.52))
    else:
        UsdGeom.Imageable(sp_tip).MakeVisible()
        UsdGeom.Sphere(sp_tip).GetDisplayColorAttr().Set([Gf.Vec3f(*col)])
        sp_tip.GetAttribute("xformOp:translate").Set(Gf.Vec3d(float(tip_xy[0]), float(tip_xy[1]), 0.52))


def _make_ready_lookat_in_base(centroid_base: np.ndarray, q_ref: np.ndarray, iters: int = 50):
    """시작 단계(ready)부터 손목 D455 카메라가 점군 중심을 내려다보는 차체 외곽 안전 자세 생성."""
    d_xy = np.array([centroid_base[0], centroid_base[1], 0.0], dtype=float)
    dn = float(np.linalg.norm(d_xy))
    dfwd = d_xy / dn if dn > 0.15 else np.array([1.0, 0.0, 0.0])
    Rf = np.column_stack([dfwd, np.cross([0, 0, 1], dfwd), [0, 0, 1]])
    ready_tcp = dfwd * 0.55 + np.array([0.0, 0.0, 0.74])
    v_look = centroid_base - (ready_tcp - dfwd * 0.19 + np.array([0.0, 0.0, 0.115]))
    horiz = max(0.08, float(np.dot(v_look[:2], dfwd[:2])))
    g_pitch = float(np.clip(np.arctan2(-v_look[2], horiz) - np.radians(10.0), np.radians(25.0), np.radians(48.0)))
    cp, sp = np.cos(g_pitch), np.sin(g_pitch)
    R_r = Rf @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    T_r = np.eye(4, dtype=float)
    T_r[:3, :3] = R_r
    T_r[:3, 3] = ready_tcp - R_r @ GRIP_OFF
    q_r, ok_r, _ = ik(T_base_arm0, T_r, q_ref, iters=iters)
    if not ok_r:
        yaw_deg = float(np.degrees(np.arctan2(dfwd[1], dfwd[0])))
        q_r = np.radians([yaw_deg, 42.0, 72.0, 0.0, -45.0, -180.0])
    return q_r, ready_tcp, R_r[:, 0]


# ---------------------------------------------------------------------------
# 손목 카메라 스캔 자세 (11-30, 사용자: '쓰레기는 손목 카메라가 봐야 함')
#   builtins._scan_target_world = (x, y, z) 가 있으면 파지 대신: 그 점을 손목 D455 가 대각선 아래로 내려다보는
#   ready 자세(_make_ready_lookat_in_base, 파지 때와 같은 차체 외곽 안전 자세)로 팔만 옮기고 멈춤 → YOLO 가 그 영상으로 인식
#   끝나면 builtins._m13_state = {"phase": "scan_look", "done": True}. 호출한 쪽(wrist_scan.py)이 builtins._ScanOnly 예외로 여기서 멈춤
# ---------------------------------------------------------------------------
SCAN_MOVE_S = 3.0
if getattr(builtins, "_scan_target_world", None) is not None:
    _tw = np.array(list(builtins._scan_target_world) + [1.0], dtype=float)
    _cb = (np.linalg.inv(T_world_base) @ _tw)[:3]
    # IK 시작값 = 팔꿈치 위 자세 (파지 성공 때 ready 자세 [-85, -12, 114, -182, -37, 3]° 와 같은 갈래), 몸통만 목표 쪽으로.
    #   11-30 1차: 홈(0°, 특이 자세)에서 시작 → 팔꿈치가 아래로 꺾인 반대 갈래 해 [-84, 92, -114, -3, -200, -181]° 가 나와
    #   팔이 자기 차체를 눌러 멈춤 (관절 오차 62°). 파지는 hover 해를 시작값으로 써서 이 문제가 없었음
    _yaw_t = float(np.arctan2(_cb[1] - T_base_arm0[1, 3], _cb[0] - T_base_arm0[0, 3]))
    _seed = np.array([_yaw_t, np.radians(-12.0), np.radians(114.0), np.radians(-180.0), np.radians(-37.0), 0.0])
    _q_scan, _, _ = _make_ready_lookat_in_base(_cb, _seed, iters=80)
    # 갈래 확인: 어깨(j2)가 앞으로 60° 넘게 눕거나 팔꿈치(j3)가 음수면 반대 갈래 → 시작값(검증된 모양) 그대로 사용
    if _q_scan[1] > np.radians(60.0) or _q_scan[2] < 0.0:
        print(f"[scan] IK 가 반대 갈래 {np.round(np.degrees(_q_scan), 1).tolist()} → 기본 내려다보기 자세 사용", flush=True)
        _q_scan = _seed
    # 지금 자세가 홈(0°)에서 멀면(앞 동작이 꼬인 채 끝남) 먼저 홈을 거쳐서 감 → 꼬인 자세에서 바로 가다 몸통에 걸리지 않게
    _home = np.zeros(6)
    _wps = ([q_now.copy(), _home] if float(np.max(np.abs(q_now))) > np.radians(10.0) else [q_now.copy()]) + [np.asarray(_q_scan, dtype=float)]
    _SS = {"phase": "scan_look", "done": False, "t": 0.0, "wps": _wps, "seg": 0, "q1": _wps[-1]}
    builtins._m13_state = _SS
    print(f"[scan] 손목 카메라 스캔 자세로: 목표점 {np.round(_tw[:3], 3).tolist()} (차체 기준 {np.round(_cb, 3).tolist()}), "
          f"관절 {np.round(np.degrees(_SS['q1']), 1).tolist()}{' (홈 경유)' if len(_wps) > 2 else ''}", flush=True)

    def _scan_step(dt):
        _SS["t"] += dt
        s_ = min(1.0, _SS["t"] / SCAN_MOVE_S); s_ = s_ * s_ * (3.0 - 2.0 * s_)
        _a, _b = _SS["wps"][_SS["seg"]], _SS["wps"][_SS["seg"] + 1]
        tg_ = v.get_dof_position_targets().reshape(1, -1).copy()
        tg_[0, ai] = _a + (_b - _a) * s_
        tg_[0, si] = np.array(SLIDE_TRANSIT) * s_
        if s_ >= 1.0 and _SS["seg"] + 2 < len(_SS["wps"]):
            _SS["seg"] += 1; _SS["t"] = 0.0
            v.set_dof_position_targets(tg_, np.array([0], dtype=np.int32)); return
        v.set_dof_position_targets(tg_, np.array([0], dtype=np.int32))
        err_ = float(np.degrees(np.max(np.abs(v.get_dof_positions().reshape(-1)[ai] - _SS["q1"]))))
        if not _SS["done"] and s_ >= 1.0 and (err_ < 1.5 or _SS["t"] > SCAN_MOVE_S + 5.0):
            _SS["done"] = True
            print(f"[scan] 스캔 자세 도착 (관절 오차 {err_:.1f}°)", flush=True)

    builtins._pick_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_scan_step)
    raise builtins._ScanOnly("scan pose started")


TRANSIT_SAMPLES = 10              # 이동 구간 하나를 몇 점으로 나눠 검사할지
BAG_HANG_PTS = np.array([[dx, dy, dz] for dz in (-0.30, -0.15, 0.0) for dx, dy in ((0.13, 0), (-0.13, 0), (0, 0.13), (0, -0.13))])  # 쥔 봉투 부피 (TCP 기준 월드 오프셋)


def _transit_env_report(bname: str, P: dict) -> dict:
    """구간 사이 관절 보간 이동 중 팔 링크·(들고 있으면) 봉투 → 벽·장애물 최소 거리. 음수/작으면 RRT 가 필요한 구간"""
    segs = [("ready", "hover", False), ("hover", "pre", False), ("lift", "carry", True), ("carry", "above", True), ("above", "drop", True)]
    rep = {}
    for a, b, carrying in segs:
        qa, qb = P.get(a), P.get(b)
        if qa is None or qb is None:
            continue
        worst, worst_bag = 999.0, 999.0
        for t in np.linspace(0.0, 1.0, TRANSIT_SAMPLES):
            Ts = fk(T_base_arm0, qa + (qb - qa) * t)
            worst = min(worst, _gp_mod._env_arm_clearance(Ts, T_world_base))
            if carrying:
                tcp_w = (T_world_base @ np.append(Ts[-1][:3, :3] @ _gp_mod.TCP_IN_HOUSING + Ts[-1][:3, 3], 1.0))[:3]
                worst_bag = min(worst_bag, _gp_mod._env_min_clearance(tcp_w + BAG_HANG_PTS))
        rep[f"{a}->{b}"] = {"arm": round(worst, 3)} | ({"bag": round(worst_bag, 3)} if carrying else {})
    bad = {k: v_ for k, v_ in rep.items() if v_["arm"] < _gp_mod.ENV_ARM_CLEARANCE_M or v_.get("bag", 1.0) < 0.0}
    print(f"[pick] {bname} 이동 구간 벽·장애물 거리 (m): {rep}" + (f"  ⚠ 간섭 예상: {list(bad)}" if bad else "  (간섭 없음)"), flush=True)
    return rep


def plan_bag_from_pointcloud(bname: str, q_cur: np.ndarray, q_seed_hint: Optional[np.ndarray] = None, fast: bool = False):
    """Step 1~5 통합 호출: 표면 점군 추출 -> 다중 후보 생성 -> Pre-IK 필터 -> 전신 IK 스코어링."""
    Tl_now = v.get_link_transforms().reshape(len(lnk), 7)
    Tw_base = link_T(Tl_now, "base_link")
    pts_base = geom_provider.get_points_in_base_link(bname, Tw_base, floor_z_in_base=0.0)
    if len(pts_base) < 8:
        return None, {"error": "insufficient_points", "num_pts": len(pts_base)}, None

    cands, morph_info = _gp_mod.generate_grasp_candidates(pts_base)
    passed, rej = _gp_mod.pre_ik_safety_filter(cands, Tw_base)

    sol = None
    if passed:
        sol = _gp_mod.select_best_grasp_with_ik(
            passed_cands=passed,
            T_base_arm=T_base_arm0,
            fk_fn=fk,
            ik_fn=ik,
            q_current=q_cur,
            q_seed_hint=q_seed_hint,
            iters=55 if fast else 80,
            T_world_base=Tw_base,
            reject_counts=rej,
        )

    stats = {
        "morphology": morph_info["morphology"],
        "num_points": int(len(pts_base)),
        "total_cands": len(cands),
        "pre_ik_passed": len(passed),
        "rejected": rej,
    }

    if sol is None:
        backoff = _gp_mod.compute_amr_backoff_pose(pts_base, Tw_base)
        _set_backoff_marker(backoff, cur_base_xy=Tw_base[:2, 3])
        return None, stats, backoff

    _set_backoff_marker(None)
    q_ready, ready_tcp_b, ready_dir_b = _make_ready_lookat_in_base(
        morph_info["centroid"], sol["q_hover"], iters=35 if fast else 60
    )
    sol["q_ready"] = q_ready

    # base_link -> 월드 좌표로 시각화 마커 업데이트
    def _b2w_pt(pb):
        return (Tw_base @ np.append(pb, 1.0))[:3]

    def _b2w_dir(db):
        return Tw_base[:3, :3] @ db

    _set_marker(f"{bname}_ready", _b2w_pt(ready_tcp_b), _b2w_dir(ready_dir_b), _RAINBOW["ready"], True)
    _set_marker(f"{bname}_hover", _b2w_pt(sol["tcp_hover_base"]), _b2w_dir(sol["ax_base"]), _RAINBOW["hover"], True)
    _set_marker(f"{bname}_pre", _b2w_pt(sol["tcp_pre_base"]), _b2w_dir(sol["ax_base"]), _RAINBOW["pre"], True)
    _set_marker(f"{bname}_grasp", _b2w_pt(sol["tcp_grasp_base"]), _b2w_dir(sol["ax_base"]), _RAINBOW["grasp"], True)
    _set_marker(f"{bname}_lift", _b2w_pt(sol["tcp_lift_base"]), fwd, _RAINBOW["lift"], True)
    # [12-01] 카메라 점군일 때 팀원 표시처럼 '어디를 어느 방향으로 쥐는지' 를 점군 위에 그림
    #   하늘색 선 = 손가락 닫힘선(그리퍼 Y축, 손가락 벌림 폭), 자홍 점 = 쥐는 점(TCP). 점군(노랑·초록·파랑)은 pc_scan 이 이미 그려 둠
    if GEOM_SOURCE.startswith("camera"):
        try:
            from isaacsim.util.debug_draw import _debug_draw
            _dd = _debug_draw.acquire_debug_draw_interface()
            _cl = Tw_base[:3, :3] @ sol["T_grasp_base"][:3, 1]
            _t = _b2w_pt(sol["tcp_grasp_base"])
            _hw = 0.5 * (0.350 - 2.0 * float(sol.get("pre_slide_m", 0.0)))      # 손가락 벌린 폭의 절반 (최대 0.35 m)
            _dd.clear_lines()
            _dd.draw_lines([tuple((_t - _hw * _cl).tolist())], [tuple((_t + _hw * _cl).tolist())], [(0.2, 0.85, 1.0, 1.0)], [8])
            _dd.draw_points([tuple(_t.tolist())], [(1.0, 0.2, 1.0, 1.0)], [18])
            print(f"[pick] 파지 표시: 쥐는 점 {np.round(_t, 3).tolist()}, 닫힘선 {2 * _hw * 100:.0f} cm", flush=True)
        except Exception as _e:  # 표시 실패는 파지에 영향 없음
            print(f"[pick] 파지 표시 실패: {_e}", flush=True)

    stats.update(
        clearance_m=sol["clearance_m"],
        env_clearance_m=sol.get("env_clearance_m"),
        pitch_deg=sol["pitch_deg"],
        yaw_off_deg=sol["yaw_off_deg"],
        score=sol["score"],
    )
    return sol, stats, None


def _drop_reachable_from(T_hyp: np.ndarray) -> bool:
    """가상 정차 위치에서 바구니 투입까지 되는지 — 실제 계획(아래 M0609C 분기)과 똑같이 carry→above→drop→retreat 을 풀어 봄.
    (11-30: 예전엔 above 하나만 느슨하게 봐서, 재배치 후 실제 계획에서 above 실패 → 파지 시작 안 함)"""
    T_arm_h = T_hyp @ T_base_arm0
    D_ = builtins._bags[0]["drop"]
    fwd_h = T_hyp[:3, 0] * np.array([1.0, 1.0, 0.0])
    fwd_h /= np.linalg.norm(fwd_h)
    to_d = D_[:2] - T_arm_h[:2, 3]
    sd_ = np.array([to_d[0], to_d[1], 0.0]) / max(1e-6, float(np.linalg.norm(to_d)))
    R_fh = np.column_stack([fwd_h, np.cross([0, 0, 1], fwd_h), [0, 0, 1]])
    R_sd = np.column_stack([sd_, np.cross([0, 0, 1], sd_), [0, 0, 1]])
    yaw_h = (np.arctan2(sd_[1], sd_[0]) - np.arctan2(fwd_h[1], fwd_h[0]) + np.pi) % (2 * np.pi) - np.pi
    carry_ref = np.radians([0.0, -16.0, 113.0, 0.0, -7.0, -180.0])
    carry_pt = T_hyp[:3, 3] + fwd_h * 0.55 + np.array([0.0, 0.0, CARRY_Z])
    Dg_ = D_ + sd_ * GRASP_DEPTH_DROP + np.array([0.0, 0.0, GRASP_DZ_DROP + DROP_EXTRA])
    q_c = solve_world(carry_pt, R_fh, carry_ref, True, ref=carry_ref, T_arm=T_arm_h)
    if q_c is None:
        return False
    sd = q_c.copy()
    sd[0] += yaw_h
    q_a = solve_world(Dg_ + [0, 0, 0.15], R_sd, sd, True, T_arm=T_arm_h)
    if q_a is None:
        return False
    q_d = solve_world(Dg_, R_sd, q_a, True, T_arm=T_arm_h)
    if q_d is None:
        return False
    return solve_world(Dg_ - sd_ * 0.25 + [0, 0, 0.15], R_sd, q_d, True, T_arm=T_arm_h) is not None


def request_reposition(bname: str, q_cur: np.ndarray, reason: str, prefer_closer: bool = False) -> Dict:
    """현재 위치에서 못 잡을 때: 봉투 둘레 정차 후보를 플래너로 미리 평가해 PickTrash 응답 형태로 반환."""
    Tw_b = link_T(v.get_link_transforms().reshape(len(lnk), 7), "base_link")
    bag_xy = bag_views[bname].get_transforms().reshape(-1)[:2].astype(float)
    if (_pcs or {}).get("source") == "yolo" and GEOM_SOURCE.startswith("camera"):
        bag_xy = np.asarray(_pcs.get("center_xy") or np.median(np.asarray(_pcs["pts_world"])[:, :2], axis=0), dtype=float)   # 12-02: 정답 대신 YOLO 위치
    # 충돌 금지 구역 = Tray 차체 중심 기준 (spawn_bags 가 builtins._tray_xy 지정, 없으면 투입 지점)
    tray_xy = np.asarray(getattr(builtins, "_tray_xy", builtins._bags[0]["drop"][:2]), dtype=float)[:2]
    res = _gp_mod.search_reposition_base_pose(
        points_in_base_fn=lambda T_h: geom_provider.get_points_in_base_link(bname, T_h, floor_z_in_base=0.0),
        T_world_base=Tw_b, bag_world_xy=bag_xy, T_base_arm=T_base_arm0, fk_fn=fk, ik_fn=ik,
        q_current=q_cur, reason=reason, keepout_xy=[(tray_xy, TRAY_KEEPOUT_M)], extra_check_fn=_drop_reachable_from,
        visited_poses=list(getattr(builtins, "_repos_visited", [])), prefer_closer=prefer_closer,
        keep_yaw=bool(getattr(builtins, "_repos_inline", False)),   # 옆 파지 일렬: 차 방향 유지, 복도 따라 앞뒤만
    )
    res["success"] = False
    res["message"] = res.get("message", f"{reason}: AMR 재배치 필요")
    ok_n = sum(1 for t in res["tried"] if "score" in t)
    print(f"[reposition] {reason} -> 후보 {len(res['tried'])}곳 중 파지 가능 {ok_n}곳, 제안={res.get('suggested_base_pose')}, 예상={res.get('expected')}", flush=True)
    # 탈락 이유 집계 + 후보별 한 줄 (same_as_current/visited/keepout/drop_unreachable/no_points/no_grasp)
    from collections import Counter as _Ctr
    print(f"[reposition]  탈락 이유: {dict(_Ctr(t.get('skip', 'ok') for t in res['tried']))}", flush=True)
    for t in res["tried"]:
        print(f"[reposition]   d={t['dist_m']:.3f} b={t['bearing_deg']:+.0f}° xy={t['xy']} yaw={t['yaw_deg']} -> {t.get('skip', 'ok ' + str(t.get('score')))}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 안쪽부터 채우기 (11-30 사용자): nav_pick_bag 가 준 빈 칸 후보(안쪽 → 앞) 중 지금 자리에서 투입 경로가 풀리는 첫 칸
#   투입점이 바뀌면 팔 → 바구니 방향(side)도 그 칸 기준으로 다시 계산
# ---------------------------------------------------------------------------
if builtins._bags and len(builtins._bags[0].get("drop_cands") or []) > 1:
    _cands = builtins._bags[0]["drop_cands"]
    _pick_i = None
    for _i, _d in enumerate(_cands):
        builtins._bags[0]["drop"] = _d              # _drop_reachable_from 이 이 값을 읽음
        if _drop_reachable_from(T_world_base):
            _pick_i = _i
            break
    builtins._bags[0]["drop"] = _cands[_pick_i if _pick_i is not None else len(_cands) - 1]
    print(f"[pick] 투입 칸: 후보 {len(_cands)}개 중 {('%d번째' % (_pick_i + 1)) if _pick_i is not None else '닿는 칸 없음 → 마지막'} "
          f"({np.round(builtins._bags[0]['drop'], 3).tolist()})", flush=True)
    _to_drop = builtins._bags[0]["drop"][:2] - T_world_arm0[:2, 3]
    side = np.array([_to_drop[0], _to_drop[1], 0.0]) / max(1e-6, float(np.linalg.norm(_to_drop)))
    R_side = np.column_stack([side, np.cross([0, 0, 1], side), [0, 0, 1]])
    yaw_turn = (np.arctan2(side[1], side[0]) - np.arctan2(fwd[1], fwd[0]) + np.pi) % (2 * np.pi) - np.pi

# ---------------------------------------------------------------------------
# 초기 계획 수립 (트레이 적재 경로 포함)
# ---------------------------------------------------------------------------
SEQ, plan_ok, ik_report = [], True, {}
CART_PATHS = {}
INITIAL_BACKOFF = None

for bg in builtins._bags:
    n = bg["name"]
    D_ = bg["drop"]
    P = {}
    if M0609C:
        sol0, stats0, backoff0 = plan_bag_from_pointcloud(n, q_now, q_seed_hint=None, fast=False)
        # 운반 자세 방향: 기본은 차 정면. builtins._carry_toward_bag = True 면 봉투 쪽 (옆 파지용, 11-30)
        #   옆 파지에서 정면 운반이면 팔이 옆(봉투) → 정면 → 뒤(바구니) 약 270° 를 5 kg 들고 돌다 놓침 → 봉투 쪽 운반이면 옆 → 뒤 90°
        c_dir, R_carry, yaw_turn_c, j1_off = fwd, R_front, yaw_turn, 0.0
        if getattr(builtins, "_carry_toward_bag", False):
            _bv = np.array([bg["center"][0] - T_world_base[0, 3], bg["center"][1] - T_world_base[1, 3], 0.0])
            if np.linalg.norm(_bv) > 0.2:
                c_dir = _bv / np.linalg.norm(_bv)
                R_carry = np.column_stack([c_dir, np.cross([0, 0, 1], c_dir), [0, 0, 1]])
                j1_off = (np.arctan2(c_dir[1], c_dir[0]) - np.arctan2(fwd[1], fwd[0]) + np.pi) % (2 * np.pi) - np.pi
                yaw_turn_c = (np.arctan2(side[1], side[0]) - np.arctan2(c_dir[1], c_dir[0]) + np.pi) % (2 * np.pi) - np.pi
                print(f"[pick] 봉투 쪽 운반: 운반 방향 {np.degrees(j1_off):+.0f}° (차 기준), 바구니까지 회전 {np.degrees(yaw_turn_c):+.0f}°")
        carry_pt = T_world_base[:3, 3] + c_dir * 0.55 + np.array([0.0, 0.0, CARRY_Z])
        Dg = D_ + side * GRASP_DEPTH_DROP + np.array([0.0, 0.0, GRASP_DZ_DROP + DROP_EXTRA])
        carry_ref = np.radians([0.0, -16.0, 113.0, 0.0, -7.0, -180.0])
        carry_ref[0] += j1_off
        P["carry"] = solve_world(carry_pt, R_carry, carry_ref, True, ref=carry_ref)
        if P["carry"] is not None:
            sd = P["carry"].copy()
            sd[0] += yaw_turn_c
            P["above"] = solve_world(Dg + [0, 0, 0.15], R_side, sd, True)
            P["drop"] = solve_world(Dg, R_side, P["above"], True) if P["above"] is not None else None
            P["retreat"] = solve_world(Dg - side * 0.25 + [0, 0, 0.15], R_side, P["drop"], True) if P["drop"] is not None else None

        if not PICK_ONLY and P.get("carry") is not None:
            _set_marker(f"{n}_carry", carry_pt, c_dir, _RAINBOW["carry"], P.get("carry") is not None)
            _set_marker(f"{n}_above", Dg + [0, 0, 0.15], side, _RAINBOW["above"], P.get("above") is not None)
            _set_marker(f"{n}_drop", Dg, side, _RAINBOW["drop"], P.get("drop") is not None)
            _set_marker(f"{n}_retreat", Dg - side * 0.25 + [0, 0, 0.15], side, _RAINBOW["retreat"], P.get("retreat") is not None)

        if sol0 is not None:
            P.update(
                ready=sol0["q_ready"],
                hover=sol0["q_hover"],
                pre=sol0["q_pre"],
                grasp=sol0["q_grasp"],
                lift=sol0["q_lift"],
            )
            CART_PATHS[n] = sol0["q_cart_path"]
        else:
            # 초기 위치가 차체에 너무 가까워 백오프가 필요한 경우: 대기 시퀀스를 걸어 봉투/차체 이동 시 즉시 출발
            INITIAL_BACKOFF = backoff0
            print(f"[pick] 초기 위치 파지 불가 -> {backoff0}", flush=True)
            q_hold = q_now.copy()
            P.update(ready=q_hold, hover=q_hold, pre=q_hold, grasp=q_hold, lift=q_hold)
            CART_PATHS[n] = [q_hold, q_hold, q_hold, q_hold]

        ik_report[n] = {
            k: (np.round(np.degrees(q), 1).tolist() if isinstance(q, np.ndarray) else "실패")
            for k, q in P.items()
        }
        ik_report[n]["planner_stats"] = stats0
        if sol0 is not None:
            ik_report[n]["transit_env"] = _transit_env_report(n, P)
        if backoff0 is not None:
            ik_report[n]["backoff"] = backoff0

        if not PICK_ONLY and any(P.get(k) is None for k in ("carry", "above", "drop", "retreat")):
            plan_ok = False
            break

        _pre_s = sol0["pre_slide_m"] if sol0 is not None else 0.0
        _PRE_OPEN = (_pre_s, -_pre_s)
        SEQ += [
            (f"{n}:ready", P["ready"], SLIDE_TRANSIT),
            (f"{n}:hover", P["hover"], SLIDE_TRANSIT),
            (f"{n}:to_pre", P["pre"], _PRE_OPEN),
            (f"{n}:approach", P["grasp"], _PRE_OPEN),
            (f"{n}:close", P["grasp"], SLIDE_CLOSE),
            (f"{n}:lift", P["lift"], SLIDE_CLOSE),
        ]
        if PICK_ONLY:
            SEQ.append((f"{n}:hold", P["lift"], SLIDE_CLOSE))
        else:
            SEQ += [
                (f"{n}:carry", P["carry"], SLIDE_CLOSE),
                (f"{n}:above", P["above"], SLIDE_CLOSE),
                (f"{n}:drop", P["drop"], SLIDE_CLOSE),
                (f"{n}:release", P["drop"], OPEN),
                (f"{n}:retreat", P["retreat"], OPEN),
                (f"{n}:home", q_now.copy(), OPEN),
            ]
        continue

    # M1013A 기존 호환 분기
    C_ = bg["center"]
    P["grasp"] = solve_world(C_, R_front, q_now, False, avoid_singular=True)
    P["pre"] = solve_world(C_ - fwd * 0.30, R_front, P["grasp"], True) if P["grasp"] is not None else None
    P["lift"] = solve_world(C_ + [0, 0, 0.30], R_front, P["grasp"], True) if P["grasp"] is not None else None
    P["hover"] = solve_world(C_ - fwd * 0.30 + [0, 0, 0.35], R_front, P["pre"], True) if P["pre"] is not None else None
    P["carry"] = solve_world(C_ - fwd * 0.30 + [0, 0, 0.95], R_front, P["lift"], False) if P["lift"] is not None else None
    if P["carry"] is not None:
        sd = P["carry"].copy()
        sd[0] += yaw_turn
        P["above"] = solve_world(D_ + [0, 0, 0.15], R_side, sd, True)
        P["drop"] = solve_world(D_, R_side, P["above"], True) if P["above"] is not None else None
        P["retreat"] = solve_world(D_ - side * 0.25 + [0, 0, 0.15], R_side, P["drop"], True) if P["drop"] is not None else None
    ik_report[n] = {k: (np.round(np.degrees(q), 1).tolist() if q is not None else "실패") for k, q in P.items()}
    if any(P.get(k) is None for k in ("hover", "pre", "grasp", "lift", "carry", "above", "drop", "retreat")):
        plan_ok = False
        break
    SEQ += [
        (f"{n}:hover", P["hover"], OPEN), (f"{n}:to_pre", P["pre"], OPEN),
        (f"{n}:approach", P["grasp"], OPEN), (f"{n}:close", P["grasp"], SLIDE_CLOSE),
        (f"{n}:lift", P["lift"], SLIDE_CLOSE), (f"{n}:carry", P["carry"], SLIDE_CLOSE),
        (f"{n}:above", P["above"], SLIDE_CLOSE), (f"{n}:drop", P["drop"], SLIDE_CLOSE),
        (f"{n}:release", P["drop"], OPEN), (f"{n}:retreat", P["retreat"], OPEN),
        (f"{n}:home", q_now.copy(), OPEN),
    ]

if not PICK_ONLY:
    SEQ.append(("settle", q_now.copy(), OPEN))
print("IK & Planner:", ik_report)

# ---------------------------------------------------------------------------
# 핑거 접촉력 피드백 제어기 초기화
# ---------------------------------------------------------------------------
FC = None
if FORCE_GRIP and plan_ok:
    _fa = st.GetPrimAtPath(ARM).GetAttribute("echo:targetPadForceN")
    _usd_target = float(_fa.Get()) if _fa and _fa.Get() is not None else None
    _target = GRIP_FORCE_N
    print(f"[pick] 파지 목표 접촉력 {_target:.0f} N/핑거 (팔 USD 값 {_usd_target} N 대신 GRIP_FORCE_N)", flush=True)
    _bag_path = builtins._bags[0]["path"]
    _sens = [sv.create_rigid_contact_view(f"{ARM}/Tool_2FGP20/{f}", [_bag_path]) for f in ("FingerNegative", "FingerPositive")]
    if any(x is None or x.sensor_count != 1 or x.filter_count != 1 for x in _sens):
        raise RuntimeError("핑거 접촉력 센서 초기화 실패")
    FC = {
        "target": _target, "lo": max(50.0, _target - 10.0), "hi": _target + 10.0,
        "cmd": np.zeros(2), "filt": np.zeros(2), "stable": 0, "peak": np.zeros(2), "active": False,
    }
SIGN = np.array([1.0, -1.0], dtype=float)


def force_update(dt):
    meas = np.array([float(np.linalg.norm(x.get_contact_force_matrix(dt)[0, 0])) for x in _sens])
    if not np.all(np.isfinite(meas)):
        meas = np.zeros(2)
    FC["filt"] = 0.8 * FC["filt"] + 0.2 * meas
    FC["peak"] = np.maximum(FC["peak"], meas)
    dt_scale = float(np.clip(dt * 120.0, 0.5, 2.5))
    step_lim = FORCE_STEP_MAX * dt_scale * (3.0 if float(np.max(FC["filt"])) < 2.0 else 1.0)
    FC["cmd"] = np.clip(FC["cmd"] + np.clip((FC["target"] - FC["filt"]) * FORCE_GAIN * dt_scale, -step_lim, step_lim), 0.0, SLIDE_MAX)
    ok = np.all((FC["filt"] >= FC["lo"]) & (FC["filt"] <= FC["hi"]))
    FC["stable"] = FC["stable"] + 1 if ok else 0
    return FC["cmd"] * SIGN


def _pose_diff(tf_a: np.ndarray, tf_b: np.ndarray) -> Tuple[float, float]:
    """강체 포즈(7D) 간 위치 변화량(m)과 회전 변화량(deg) 계산."""
    dp = float(np.linalg.norm(tf_a[:3] - tf_b[:3]))
    ra = _Rot.from_quat(tf_a[3:7])
    rb = _Rot.from_quat(tf_b[3:7])
    dang = float(np.degrees(np.linalg.norm((ra.inv() * rb).as_rotvec())))
    return dp, dang


def _interp_piecewise(q_list: list, s: float) -> np.ndarray:
    """직선 하강 매듭점 리스트(q_cart_path)를 s in [0, 1] 구간에서 연속 보간."""
    n_seg = len(q_list) - 1
    if n_seg <= 0:
        return q_list[0]
    u = np.clip(s, 0.0, 1.0) * n_seg
    idx = min(int(np.floor(u)), n_seg - 1)
    frac = u - idx
    return q_list[idx] + (q_list[idx + 1] - q_list[idx]) * frac


S = {
    "phase": "init", "done": False, "log": [], "fk_err_mm": fk_err,
    "plan_ok": plan_ok, "ik_report": ik_report, "t": 0.0, "variant": VARIANT,
    "backoff": INITIAL_BACKOFF,
}
builtins._m13_state = S

if REPOSITION_MODE and plan_ok and INITIAL_BACKOFF is not None:
    # 처음 위치에서 후보가 하나도 없음 → 팔은 그대로(접힌 자세) 두고 재배치 요청만 남기고 끝냄
    S["result"] = request_reposition(builtins._bags[0]["name"], q_now, "no_grasp_at_current_pose")
    S["done"] = True
    plan_ok = False

if not plan_ok and not S.get("done"):
    # 계획 실패도 '끝'으로 알림 (11-30: 안 알려서 코디네이터가 무한 대기). 재배치 모드면 다른 자리 제안
    _why = "drop_unreachable" if any(ik_report.get(builtins._bags[0]["name"], {}).get(k) == "실패" for k in ("above", "drop", "retreat")) else "plan_failed"
    print(f"[pick] 계획 실패 ({_why}): {ik_report}", flush=True)
    if REPOSITION_MODE:
        try:
            S["result"] = request_reposition(builtins._bags[0]["name"], q_now, _why)
        except Exception as _ex:
            S["result"] = {"success": False, "need_reposition": False, "message": f"{_why} / 재배치 계산 실패: {_ex}"}
    else:
        S["result"] = {"success": False, "need_reposition": False, "message": _why}
    S["done"] = True

if PLAN_ONLY and not S.get("done"):
    # 12-02 자리 미리 고르기: 여기까지 왔으면 지금 자리에서 파지·투입 계획이 섬 → 움직이지 않고 '여기서 됨' 으로 끝
    S["result"] = {"success": True, "plan_only": True, "need_reposition": False, "message": "plan_ok_here",
                   "geom": GEOM_SOURCE}
    S["done"] = True
    plan_ok = False
    print(f"[pick] 자리 미리 고르기: 지금 자리에서 파지·투입 계획 OK (점군 {GEOM_SOURCE}) → 이동 없이 파지", flush=True)
elif PLAN_ONLY:
    print(f"[pick] 자리 미리 고르기: 지금 자리에서 안 됨 → 제안 {(S.get('result') or {}).get('suggested_base_pose')}", flush=True)

if plan_ok:
    _b0 = builtins._bags[0]["name"]
    _tf0 = bag_views[_b0].get_transforms().reshape(-1).astype(float)
    S.update(
        i=0, st=0.0, q_from=q_now.copy(), q_cmd=q_now.copy(), s_from=np.zeros(2),
        ref_bag_tf=_tf0.copy(), app_bag_pos=None, last_replan_t=-1.0,
        last_grasp_q=(SEQ[3][1].copy() if M0609C and INITIAL_BACKOFF is None else None),
        wait_unreachable=(INITIAL_BACKOFF is not None),
        rescan_mode=False, rescan_hold_t=0.0,
        stall_t=0.0, drop_cnt=0, retries=0, step_cnt=0,
        base0=(float(T_world_base[0, 3]), float(T_world_base[1, 3]), float(np.arctan2(T_world_base[1, 0], T_world_base[0, 0]))),
    )

    def _sync_bag_seq(bname: str, sol: Dict):
        _ps = sol.get("pre_slide_m", 0.0)
        _pre_open = (_ps, -_ps)
        _map = {
            "ready": (sol["q_ready"], SLIDE_TRANSIT),
            "hover": (sol["q_hover"], SLIDE_TRANSIT),
            "to_pre": (sol["q_pre"], _pre_open),
            "approach": (sol["q_grasp"], _pre_open),
            "close": (sol["q_grasp"], SLIDE_CLOSE),
            "lift": (sol["q_lift"], SLIDE_CLOSE),
        }
        CART_PATHS[bname] = sol["q_cart_path"]
        for _idx, (_sn, _sq, _ss) in enumerate(SEQ):
            if _sn.startswith(f"{bname}:"):
                _sk = _sn.split(":")[-1]
                if _sk in _map and _map[_sk][0] is not None:
                    SEQ[_idx] = (_sn, _map[_sk][0], _map[_sk][1])

    def _try_reposition(bname: str, qq_all: np.ndarray, reason: str, prefer_closer: bool = False) -> bool:
        """재배치 모드 공통 실패 처리: 재배치 위치 계산 → 그리퍼 열고 hover(봉투 위)로 뺀 뒤 home 으로 접기 → 결과 남김.
        True = 처리함 (호출한 곳은 바로 return), False = 재배치 불가 → 기존 제자리 재시도로 진행."""
        if not REPOSITION_MODE or "result" in S or S.get("repos_err"):
            return False
        try:
            res = request_reposition(bname, qq_all[ai].astype(float), reason, prefer_closer=prefer_closer)
        except Exception as _ex:
            import traceback
            S["repos_err"] = traceback.format_exc()     # 매 스텝 같은 예외 반복 방지
            print(f"[reposition] 계산 실패 -> 제자리 재시도로 진행: {_ex}", flush=True)
            return False
        if not res.get("need_reposition"):
            # 갈 자리가 0곳 → 횟수 남았어도 바로 포기 (팔 접고 '실패' 결과 → 코디네이터가 관리자 알림)
            print(f"[reposition] {reason}: 갈 만한 정차 위치 없음 -> 팔 접고 파지 포기", flush=True)
            res = {"success": False, "need_reposition": False, "reposition_reason": reason,
                   "message": f"{reason}: 갈 만한 정차 위치 없음 (no_reachable_base_pose)"}
        else:
            print(f"[pick] {S['phase']} {reason} -> 팔 접고 AMR 재배치 요청", flush=True)
        S["result"] = res
        # 지금 선 자리는 '서 봤던 자리'로 기록 (다음 재배치 후보에서 제외)
        _Tb = link_T(v.get_link_transforms().reshape(len(lnk), 7), "base_link")
        builtins._repos_visited = list(getattr(builtins, "_repos_visited", None) or []) + [
            (float(_Tb[0, 3]), float(_Tb[1, 3]), float(np.degrees(np.arctan2(_Tb[1, 0], _Tb[0, 0]))))]
        # 닿음·끌림이면: 먼저 팔 멈춤 + 그리퍼 열기 (걸린 채로 빼면 차체를 끌고 감) → 그다음 hover 로 빼서 접기
        if reason in ("contact_obstacle", "base_dragged"):
            S["free_hold"] = FREE_HOLD_S
        if FC is not None:
            FC["active"] = False
            FC["cmd"] = np.zeros(2)
            FC["filt"] = np.zeros(2)
            FC["stable"] = 0
        S["s_from"] = qq_all[si].copy()
        S["q_from"] = qq_all[ai].copy()
        S["q_cmd"] = qq_all[ai].copy()
        S["drop_cnt"] = 0.0
        S["stall_t"] = 0.0
        S["st"] = 0.0
        S["stowing"] = True                  # hover 도착 → home 으로 바로 (중간 단계·봉투 추적 생략)
        S["rescan_mode"] = False
        S["wait_unreachable"] = False
        for _ri, (_rn, _, _) in enumerate(SEQ):
            if _rn == f"{bname}:hover":
                S["i"] = _ri
                break
        # 접는 동안은 그리퍼를 열어 둠 (hover 단계 기본 폭 대신)
        SEQ[S["i"]] = (SEQ[S["i"]][0], SEQ[S["i"]][1], OPEN)
        return True

    def _contact_point_world():
        """지금 TCP(손가락 끝) 월드 위치 = 닿은 곳 근사."""
        _T = fk(T_world_arm0_now(), v.get_dof_positions().reshape(-1)[ai].astype(float))[-1]
        return (_T[:3, 3] + _T[:3, :3] @ GRIP_OFF).round(3).tolist()

    def T_world_arm0_now():
        return link_T(v.get_link_transforms().reshape(len(lnk), 7), "base_link_0")

    def on_step(dt):
        if S["done"]:
            return
        # 닿음 반응 ①② : 팔을 지금 자세에 고정 + 그리퍼 열기 (FREE_HOLD_S 동안) → 그다음 단계(hover 로 빼기)
        if S.get("free_hold", 0.0) > 0.0:
            S["free_hold"] -= dt
            _qq = v.get_dof_positions().reshape(-1)
            _tg = v.get_dof_position_targets().reshape(1, -1).copy()
            _tg[0, ai] = S["q_cmd"]
            _tg[0, si] = 0.0
            v.set_dof_position_targets(_tg, np.array([0], dtype=np.int32))
            if S["free_hold"] <= 0.0:
                S["q_from"] = _qq[ai].copy(); S["q_cmd"] = _qq[ai].copy(); S["s_from"] = _qq[si].copy(); S["st"] = 0.0
                print("[pick] 그리퍼 열고 멈춤 완료 -> 들어온 쪽(hover)으로 빼서 접기", flush=True)
            return
        S["t"] += dt
        S["st"] += dt
        # 차체 끌림 감시: 파지 중 차체가 밀리거나 돌면 = 팔이 어딘가 걸려 차를 끌고 있음 → 즉시 중단
        if (S["step_cnt"] % 6 == 0) and not S.get("stowing") and "result" not in S:
            _Tb = link_T(v.get_link_transforms().reshape(len(lnk), 7), "base_link")
            _d = float(np.hypot(_Tb[0, 3] - S["base0"][0], _Tb[1, 3] - S["base0"][1]))
            _y = abs(float(np.degrees((np.arctan2(_Tb[1, 0], _Tb[0, 0]) - S["base0"][2] + np.pi) % (2 * np.pi) - np.pi)))
            # [진단 11-30] 밀리기 시작(1 cm / 0.5°)한 순간 1번 + 중단 순간: 브레이크·주행 명령·팔 닿은 곳 기록
            if (_d > DRAG_DIAG_M or _y > DRAG_DIAG_DEG) and not S.get("drag_diag_done"):
                S["drag_diag_done"] = True
                print(f"[drag_diag] 밀림 시작 ({_d * 100:.1f} cm, {_y:.1f}°) at {S.get('phase')}: {_drag_diag(v, lnk)}", flush=True)
            if _d > BASE_DRAG_LIMIT_M or _y > BASE_DRAG_LIMIT_DEG:
                print(f"[drag_diag] 중단 순간 ({_d * 100:.1f} cm, {_y:.1f}°) at {S.get('phase')}: {_drag_diag(v, lnk)}", flush=True)
                _cp = _contact_point_world()
                builtins._env_contact_pts = list(getattr(builtins, "_env_contact_pts", None) or []) + [_cp]
                print(f"[pick] 차체 끌림 감지 ({_d * 100:.1f} cm, {_y:.1f}°) at {S.get('phase')} -> 팔 정지·그리퍼 열기, 닿은 곳 {_cp} 기록", flush=True)
                _qq0 = v.get_dof_positions().reshape(-1)
                _bn = SEQ[S["i"]][0].split(":")[0]
                if not _try_reposition(_bn, _qq0, "base_dragged"):
                    # 재배치 모드가 아니면 그 자리에 멈추고 실패로 끝냄 (차를 더 끌지 않게)
                    _tg = v.get_dof_position_targets().reshape(1, -1).copy(); _tg[0, ai] = _qq0[ai]; _tg[0, si] = 0.0
                    v.set_dof_position_targets(_tg, np.array([0], dtype=np.int32))
                    S["result"] = {"success": False, "need_reposition": False, "message": "base_dragged", "arm_not_stowed": True}
                    S["done"] = True
                return
        S["step_cnt"] += 1
        slow_tick = (S["step_cnt"] % 3 == 1)     # 60Hz 기준 20Hz 주기로 타겟 이동·차체 기울기 감시

        name, qg, sg = SEQ[S["i"]]
        S["phase"] = name
        kind = name.split(":")[-1]
        bname = name.split(":")[0]
        is_track = M0609C and kind in ("ready", "hover", "to_pre")
        is_approach = M0609C and kind == "approach"

        if (is_track or is_approach) and slow_tick and not S.get("stowing"):
            tf_now = bag_views[bname].get_transforms().reshape(-1).astype(float)
            dp, dang = _pose_diff(tf_now, S["ref_bag_tf"])
            if (dp >= REPLAN_POS_THRESH_M or dang >= REPLAN_ROT_THRESH_DEG) and (S["t"] - S["last_replan_t"] >= REPLAN_INTERVAL_S):
                S["last_replan_t"] = S["t"]
                S["ref_bag_tf"] = tf_now.copy()
                # 낮은 위치(to_pre/approach)에서 봉투가 움직이면 옆으로 바로 쳐서 굴리지 않고,
                # 먼저 안전 탐색 자세(ready)로 후진·상승해 Mock 카메라 재스캔을 수행함
                if kind in ("to_pre", "approach") and not S.get("rescan_mode"):
                    print(f"[pick] {name} 중 봉투 이동 감지(dp={dp*100:.1f}cm, rot={dang:.1f}°) -> 안전 후진 후 Mock 카메라 재탐색", flush=True)
                    S["rescan_mode"] = True
                    S["rescan_hold_t"] = 0.0
                    S["wait_unreachable"] = False
                    S["early_hits"] = 0
                    S["q_from"] = S["q_cmd"].copy()
                    for _ri, (_rn, _, _) in enumerate(SEQ):
                        if _rn == f"{bname}:ready":
                            S["i"] = _ri
                            break
                    S["st"] = 0.0
                    return
                if not S.get("rescan_mode"):
                    qq_cur = v.get_dof_positions().reshape(-1)[ai].astype(float)
                    sol_new, stats_new, backoff_new = plan_bag_from_pointcloud(
                        bname, qq_cur, q_seed_hint=S["last_grasp_q"], fast=True
                    )
                    if sol_new is not None:
                        S["last_grasp_q"] = sol_new["q_grasp"].copy()
                        S["wait_unreachable"] = False
                        S["backoff"] = None
                        _sync_bag_seq(bname, sol_new)
                        _, qg, sg = SEQ[S["i"]]
                        print(f"[pick] 실시간 재계획 반영: {stats_new}", flush=True)
                    else:
                        S["wait_unreachable"] = True
                        S["backoff"] = backoff_new
                        print(f"[pick] 안전 파지 불가 -> {backoff_new}", flush=True)

        # Mock 카메라 재탐색 모드: ready(탐색 높이) 도달 후 RESCAN_HOLD_S 동안 정지 스캔 -> 최신 점군으로 새 경로 확정
        if S.get("rescan_mode") and kind == "ready":
            qq_r = v.get_dof_positions().reshape(-1)[ai].astype(float)
            if float(np.max(np.abs(qg - S["q_cmd"]))) < 0.02 and float(np.max(np.abs(qq_r - qg))) < 0.08:
                S["rescan_hold_t"] += dt
                if S["rescan_hold_t"] >= RESCAN_HOLD_S:
                    S["rescan_mode"] = False
                    S["rescan_hold_t"] = 0.0
                    S["ref_bag_tf"] = bag_views[bname].get_transforms().reshape(-1).astype(float)
                    sol_new, stats_new, backoff_new = plan_bag_from_pointcloud(
                        bname, qq_r, q_seed_hint=S["last_grasp_q"], fast=False
                    )
                    if sol_new is not None:
                        S["last_grasp_q"] = sol_new["q_grasp"].copy()
                        S["wait_unreachable"] = False
                        S["backoff"] = None
                        _sync_bag_seq(bname, sol_new)
                        print(f"[pick] Mock 카메라 재탐색 완료 -> 새 경로 진입: {stats_new}", flush=True)
                        # ready 완료로 처리해 hover로 진입
                        S["q_from"] = S["q_cmd"].copy()
                        S["i"] += 1
                        S["st"] = 0.0
                        return
                    else:
                        S["wait_unreachable"] = True
                        S["backoff"] = backoff_new
                        print(f"[pick] 재탐색 결과 차체 이동 필요 -> {backoff_new}", flush=True)
                        return

        if (is_track or is_approach) and S.get("wait_unreachable"):
            return

        if is_approach and S["app_bag_pos"] is None:
            S["app_bag_pos"] = bag_views[bname].get_transforms().reshape(-1)[:3].astype(float)
        elif not is_approach:
            S["app_bag_pos"] = None

        slow = kind in ("carry", "above", "drop") or (FC is not None and FC["active"])
        Tdur = {"close": 1.2, "release": 0.8, "settle": 2.0, "hold": HOLD_S}.get(
            kind, max(0.9, float(np.max(np.abs(qg - S["q_from"]))) / (0.6 if slow else VMAX))
        )

        if FC is not None and kind == "release" and FC["active"]:
            FC["active"] = False
            S["s_from"] = FC["cmd"] * SIGN
            FC["cmd"] = np.zeros(2)
            FC["filt"] = np.zeros(2)
            FC["stable"] = 0

        if FC is not None and kind == "close":
            FC["active"] = True
            Tdur = CLOSE_TIMEOUT_S if FC["stable"] < 8 else max(0.0, S["st"] - 0.31)

        tg = v.get_dof_position_targets().reshape(1, -1).copy()
        if is_track:
            # T_pre까지는 속도 제한 추종 (목표 갱신 시에도 점프 없음)
            diff = qg - S["q_cmd"]
            S["q_cmd"] = S["q_cmd"] + np.clip(diff, -VMAX * dt, VMAX * dt)
            tg[0, ai] = S["q_cmd"]
            s = min(1.0, S["st"] / max(0.5, Tdur))
        elif is_approach and bname in CART_PATHS:
            # Step 5: T_pre -> T_grasp 직선 보간(Cartesian Linear) 하강
            s_lin = min(1.0, S["st"] / max(0.8, Tdur))
            s = s_lin * s_lin * (3.0 - 2.0 * s_lin)
            S["q_cmd"] = _interp_piecewise(CART_PATHS[bname], s)
            tg[0, ai] = S["q_cmd"]
        else:
            s = min(1.0, S["st"] / Tdur)
            s = s * s * (3.0 - 2.0 * s)
            S["q_cmd"] = S["q_from"] + (qg - S["q_from"]) * s
            tg[0, ai] = S["q_cmd"]

        if FC is not None and FC["active"]:
            tg[0, si] = force_update(dt)
        else:
            tg[0, si] = S["s_from"] + (np.array(sg) - S["s_from"]) * s
        v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))

        # 차체 기울기 TILT_LIMIT_DEG 안전 인터락
        tilt_ = S.get("last_tilt", 0.0)
        if slow_tick:
            T_ = v.get_link_transforms().reshape(len(lnk), 7)
            tilt_ = float(np.degrees(np.arccos(np.clip(link_T(T_, "base_link")[2, 2], -1.0, 1.0))))
            S["last_tilt"] = tilt_
            S["max_tilt"] = max(S.get("max_tilt", 0.0), tilt_)
            if tilt_ > TILT_LIMIT_DEG and not S.get("stowing"):
                # 재배치 모드: 너무 멀리 뻗어 차가 기움 → 봉투에 더 가까운 자리 우선으로 재배치 요청
                if _try_reposition(bname, v.get_dof_positions().reshape(-1), "base_tilt", prefer_closer=True):
                    S["log"].append({"phase": name, "TILT": round(tilt_, 2), "bags": bag_pos()})
                    return
            if tilt_ > TILT_LIMIT_DEG:
                qq_ = v.get_dof_positions().reshape(-1)
                tg[0, ai] = qq_[ai]
                v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))
                S["log"].append({"phase": name, "ABORT": f"차체 기울기 {tilt_:.1f}° > {TILT_LIMIT_DEG:.0f}°", "bags": bag_pos()})
                S["done"] = True
                S["aborted"] = name
                if "result" in S:
                    S["result"]["arm_not_stowed"] = True     # 팔을 못 접은 채 멈춤 → 코디네이터가 주행하지 않음
                return

        # 직선 하강 중 조기 접촉 감지 시 즉시 close 전환
        early_hit = False
        if FC is not None and is_approach and s >= EARLY_CONTACT_MIN_S:
            meas_app = np.array([float(np.linalg.norm(x.get_contact_force_matrix(dt)[0, 0])) for x in _sens])
            if np.all(np.isfinite(meas_app)) and np.max(meas_app) >= EARLY_CONTACT_FORCE_N:
                S["early_hits"] = S.get("early_hits", 0) + 1
                if S["early_hits"] >= 3:
                    early_hit = True
            else:
                S["early_hits"] = 0
        else:
            S["early_hits"] = 0

        qq = v.get_dof_positions().reshape(-1)

        # 운반 중 낙하 감지 (0.25s 이상 접촉력 < 10 N)
        if FC is not None and FC["active"] and kind in ("lift", "carry", "above") and S["st"] > 0.3:
            if float(np.min(FC["filt"])) < 10.0:
                S["drop_cnt"] = S.get("drop_cnt", 0.0) + dt
                if S["drop_cnt"] >= 0.25 and _try_reposition(bname, qq, "grasp_slip"):
                    return
                if S["drop_cnt"] >= 0.25 and S["retries"] < 3:
                    print(f"[pick] {name} 파지 유실 감지 -> 재계획 및 hover 복귀", flush=True)
                    FC["active"] = False
                    FC["cmd"] = np.zeros(2)
                    FC["filt"] = np.zeros(2)
                    FC["stable"] = 0
                    S["s_from"] = qq[si].copy()
                    S["q_from"] = qq[ai].copy()
                    S["q_cmd"] = qq[ai].copy()
                    S["retries"] += 1
                    S["drop_cnt"] = 0.0
                    S["st"] = 0.0
                    sol_r, _, backoff_r = plan_bag_from_pointcloud(bname, qq[ai], q_seed_hint=S["last_grasp_q"], fast=False)
                    if sol_r is not None:
                        _sync_bag_seq(bname, sol_r)
                        S["wait_unreachable"] = False
                    else:
                        S["wait_unreachable"] = True
                        S["backoff"] = backoff_r
                    for _ri, (_rn, _, _) in enumerate(SEQ):
                        if _rn == f"{bname}:hover":
                            S["i"] = _ri
                            break
                    return
            else:
                S["drop_cnt"] = 0

        q_err = float(np.max(np.abs(qq[ai] - qg)))
        cmd_done = float(np.max(np.abs(qg - S["q_cmd"]))) < 1e-3
        if is_track and kind in ("ready", "hover"):
            track_reached = (not S.get("rescan_mode")) and (float(np.max(np.abs(qg - S["q_cmd"]))) < FLYBY_RAD) and (q_err < FLYBY_RAD + 0.06)
        elif is_track and kind == "to_pre":
            # T_pre에서는 직선 하강 시작 전 정확히 정렬 및 그리퍼 개방 확인
            track_reached = cmd_done and (q_err < 0.05)
        elif is_approach:
            track_reached = (s >= 0.999) and (q_err < 0.06)
        else:
            track_reached = False

        # 관절 막힘 감지 (Pre-IK 필터를 뚫고 예기치 않게 막힌 경우 안전 복귀)
        if (is_track or is_approach) and (cmd_done or (is_approach and s >= 0.999)) and not track_reached:
            S["stall_t"] = S.get("stall_t", 0.0) + dt
            if S["stall_t"] >= 1.5 and S.get("stowing"):
                # 접다가 hover 에서 막힘 → 재계획하지 말고 바로 home 으로 (재배치 요청은 이미 남김)
                S["stall_t"] = 0.0
                S["q_from"] = qq[ai].copy()
                S["q_cmd"] = qq[ai].copy()
                S["st"] = 0.0
                for _ri, (_rn, _, _) in enumerate(SEQ):
                    if _rn == f"{bname}:home":
                        S["i"] = _ri
                        break
                return
            if S["stall_t"] >= 1.5 and _try_reposition(bname, qq, "joint_stall"):
                return
            if S["stall_t"] >= 1.5 and S["retries"] < 3:
                print(f"[pick] {name} 관절 오차 정체({np.degrees(q_err):.1f}°) -> 재계획 및 ready 복귀", flush=True)
                S["stall_t"] = 0.0
                S["retries"] += 1
                S["st"] = 0.0
                S["q_from"] = qq[ai].copy()
                S["q_cmd"] = qq[ai].copy()
                sol_r, _, backoff_r = plan_bag_from_pointcloud(bname, qq[ai], q_seed_hint=None, fast=False)
                if sol_r is not None:
                    _sync_bag_seq(bname, sol_r)
                    S["wait_unreachable"] = False
                else:
                    S["wait_unreachable"] = True
                    S["backoff"] = backoff_r
                for _ri, (_rn, _, _) in enumerate(SEQ):
                    if _rn == f"{bname}:ready":
                        S["i"] = _ri
                        break
                return
        else:
            S["stall_t"] = 0.0

        done_step = early_hit or track_reached or (not (is_track or is_approach) and S["st"] >= Tdur + 0.3)
        if done_step:
            if FC is not None and kind == "close" and float(np.min(FC["filt"])) < 35.0:
                # 한쪽 손가락만 힘이 걸림 = 봉투가 아니라 다른 것(문·벽)에 닿았을 가능성 → 닿은 곳 기록, 반응 ①~③ 후 재배치
                _one_side = float(np.max(FC["filt"])) >= 35.0
                if _one_side:
                    _cp = _contact_point_world()
                    builtins._env_contact_pts = list(getattr(builtins, "_env_contact_pts", None) or []) + [_cp]
                    print(f"[pick] 한쪽 손가락만 접촉 ({np.round(FC['filt'], 1).tolist()} N) -> 봉투 아닌 곳 닿음으로 판단, {_cp} 기록", flush=True)
                if _try_reposition(bname, qq, "contact_obstacle" if _one_side else "grip_force_low"):
                    return
            if FC is not None and kind == "close" and float(np.min(FC["filt"])) < 35.0 and S["retries"] < 3:
                print(f"[pick] {name} 파지 압력 부족({np.round(FC['filt'], 1).tolist()} N) -> 점군 재스캔 후 to_pre 재시도", flush=True)
                FC["active"] = False
                S["s_from"] = FC["cmd"] * SIGN
                FC["cmd"] = np.zeros(2)
                FC["filt"] = np.zeros(2)
                FC["stable"] = 0
                S["q_from"] = qq[ai].copy()
                S["q_cmd"] = qq[ai].copy()
                S["retries"] += 1
                S["st"] = 0.0
                S["early_hits"] = 0
                sol_r, _, backoff_r = plan_bag_from_pointcloud(bname, qq[ai], q_seed_hint=None, fast=False)
                if sol_r is not None:
                    _sync_bag_seq(bname, sol_r)
                    S["wait_unreachable"] = False
                else:
                    S["wait_unreachable"] = True
                    S["backoff"] = backoff_r
                for _ri, (_rn, _, _) in enumerate(SEQ):
                    if _rn == f"{bname}:to_pre":
                        S["i"] = _ri
                        break
                return

            S["log"].append({
                "phase": name,
                "q_err_deg": round(float(np.degrees(q_err)), 2),
                "early_contact": early_hit,
                "slides": np.round(qq[si], 3).tolist(),
                "bags": bag_pos(),
                "tilt_deg": round(tilt_, 2),
                "tray_kg": tray_kg(),
            })
            if FC is not None and FC["active"]:
                S["log"][-1].update(
                    pad_force_n=np.round(FC["filt"], 1).tolist(),
                    peak_force_n=np.round(FC["peak"], 1).tolist(),
                    force_stable=FC["stable"] >= 8,
                    t_phase=round(S["st"], 2),
                )
            print(f"[pick] {name} 완료: {S['log'][-1]}", flush=True)
            if early_hit and S["i"] + 1 < len(SEQ) and SEQ[S["i"] + 1][0].endswith(":close"):
                _next_name, _, _next_sg = SEQ[S["i"] + 1]
                SEQ[S["i"] + 1] = (_next_name, qq[ai].copy(), _next_sg)
                S["q_from"] = qq[ai].copy()
            else:
                S["q_from"] = S["q_cmd"].copy()
            S["s_from"] = np.array(sg, dtype=float)
            S["i"] += 1
            if S.get("stowing") and kind == "hover":
                for _ri, (_rn, _, _) in enumerate(SEQ):
                    if _rn == f"{bname}:home":
                        S["i"] = _ri
                        break
            S["st"] = 0.0
            S["early_hits"] = 0
            S["app_bag_pos"] = None
            if S["i"] >= len(SEQ):
                S["done"] = True
                if "result" not in S:
                    _kg = tray_kg()
                    S["result"] = {"success": _kg > 0.5, "need_reposition": False,
                                   "message": f"트레이 적재 {_kg} kg" if _kg > 0.5 else "트레이 무게 변화 없음"}
                print(f"[pick] 결과: { {k: v_ for k, v_ in S['result'].items() if k != 'tried'} }", flush=True)

    builtins._pick_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)
    print("pick started", len(SEQ), "steps")
