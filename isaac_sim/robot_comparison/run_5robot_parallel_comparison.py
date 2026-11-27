"""[Echo Trash] 깨끗한 비교 스테이지: 5종 로봇팔 병렬 배치 + 20L(5kg) 쓰레기봉투 동시 파지 비교.

2층 복도/구조물을 제거하고 깨끗한 Stage에 오직:
  - 5종 로봇팔 (Doosan M1013, UR10e, UR16e, FANUC CRX-20iA/L, UR17g_1300)
  - 동일 페데스탈(0.30m) + 동일 커스텀 2FGP20 곡면 그리퍼
  - 각 로봇 정면 20L(5.0kg) 묶인 쓰레기봉투 1개씩 (총 5개)
만 병렬로 배치하고, 봉투 안착 후 실제 BBox 중심을 측정해 5대 동시 파지·인양·유지 시뮬레이션을 수행합니다.

아키텍처 (Task / Controller 분리):
  - CleanComparisonTask: 새 Stage 구성, 5대 로봇·그리퍼·봉투 스폰, 정면 Elbow-Up 6-DOF IK, 실시간 BBox 관측
  - ParallelPickController: 5대 동시 SETTLE -> PRE_GRASP -> APPROACH -> CLOSE -> LIFT -> HOLD 및 PASS/FAIL 판정
"""

import builtins
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import omni.kit.app
import omni.kit.viewport.utility as vp_util
import omni.timeline
import omni.usd
from isaacsim.core.utils.stage import add_reference_to_stage
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

# ============================================================
# 상단 설정 상수 (단위: m, kg, s, rad / 도 단위는 _DEG)
# ============================================================
def _find_repo_root() -> Path:
    candidates: List[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[2])
    home = Path.home()
    candidates.extend([home / "echo_trash", home / "workspace" / "echo_trash"])
    for c in candidates:
        if (c / "assets").is_dir():
            return c
    return home / "echo_trash"


REPO_ROOT = _find_repo_root()
COMP_CACHE_ROOT = (
    REPO_ROOT / "assets/robots/comparison"
    if (REPO_ROOT / "assets/robots/comparison/UR10e").is_dir()
    else Path("/tmp/robot_comparison_cache/assets/robots/comparison")
)
GRIPPER_USD = REPO_ROOT / "assets/robots/grippers/2fgp20_custom/2fgp20_curved_gripper.usd"
GRIPPER_CAD_USD = REPO_ROOT / "assets/robots/grippers/2fgp20_custom/2FGP20_original_cad.usd"
BAG_USD = REPO_ROOT / "assets/props/full_trash_bag_tied/full-trash-bag-tied.usd"

ARENA_ROOT = "/World/RobotComparisonArena"
BASE_X = 0.0
SLOT_YS = [-5.0, -2.5, 0.0, 2.5, 5.0]  # 2.5m 간격 5대 일렬 배치
PEDESTAL_H = 0.30

# 20L / 5.0kg 묶인 봉투 스폰 설정 (전 로봇 동일)
BAG_SPAWN_X = 0.82            # 로봇 중심에서 정면(+X) 0.82m
BAG_WIDTH_M = 0.26
BAG_HEIGHT_M = 0.43
BAG_MASS_KG = 5.0

# 그리퍼 TCP 및 파지 파라미터
TCP_OFFSET_ALONG_X = 0.265    # Tool_2FGP20 원점 -> 손가락 파지 중심 (+X)
MIN_SAFE_GRASP_Z = 0.155      # 직립 20L 봉투 허리 파지 높이 (바닥 비충돌 안전)
LIFT_DELTA_Z = 0.48           # 파지 높이 대비 +0.48m 인양 목표
FINGER_OPEN_M = 0.0
FINGER_CLOSE_M = 0.116        # 26cm 봉투 단단히 감싸 파지

ROBOT_SPECS: List[Dict] = [
    {
        "name": "M1013",
        "label": "Doosan M1013 (10kg/1.30m)",
        "usd": str(COMP_CACHE_ROOT / "m1013.usd"),
        "base_link_hint": "base_link",
        "flange_hint": "link_6",
        "tool_rot_euler_xyz_deg": (0.0, -90.0, 0.0),
        "max_torque_nm": [346.0, 346.0, 163.0, 50.0, 50.0, 50.0],
        "home_seed_deg": [0.0, 15.0, 95.0, 0.0, -20.0, 0.0],
        "color_tag": (0.20, 0.55, 0.95),
    },
    {
        "name": "UR10e",
        "label": "UR10e (12.5kg/1.30m)",
        "usd": str(COMP_CACHE_ROOT / "UR10e/ur10e.usd"),
        "base_link_hint": "base_link",
        "flange_hint": "wrist_3_link",
        "tool_rot_euler_xyz_deg": (0.0, -90.0, 0.0),
        "max_torque_nm": [330.0, 330.0, 150.0, 56.0, 56.0, 56.0],
        "home_seed_deg": [0.0, -75.0, 110.0, -35.0, 90.0, 0.0],
        "color_tag": (0.20, 0.78, 0.78),
    },
    {
        "name": "UR16e",
        "label": "UR16e (16kg/0.90m)",
        "usd": str(COMP_CACHE_ROOT / "UR16e/ur16e.usd"),
        "base_link_hint": "base_link",
        "flange_hint": "wrist_3_link",
        "tool_rot_euler_xyz_deg": (0.0, -90.0, 0.0),
        "max_torque_nm": [330.0, 330.0, 150.0, 56.0, 56.0, 56.0],
        "home_seed_deg": [0.0, -70.0, 105.0, -35.0, 90.0, 0.0],
        "color_tag": (0.95, 0.65, 0.15),
    },
    {
        "name": "CRX20iAL",
        "label": "FANUC CRX-20iA/L (20kg/1.42m)",
        "usd": str(COMP_CACHE_ROOT / "crx20ia_l/simready_usd/crx20ia_l.usd"),
        "base_link_hint": "base_link",
        "flange_hint": "J6_link",
        "tool_rot_euler_xyz_deg": (0.0, 0.0, 0.0),
        "max_torque_nm": [750.0, 750.0, 350.0, 150.0, 110.0, 110.0],
        "home_seed_deg": [0.0, 20.0, -35.0, 0.0, 15.0, 0.0],
        "color_tag": (0.25, 0.80, 0.35),
    },
    {
        "name": "UR17g_1300",
        "label": "UR17g_1300 (17.5kg/1.30m)",
        "usd": str(COMP_CACHE_ROOT / "ur17g_1300/simready_usd/ur17g_1300.usda"),
        "base_link_hint": "base_link_inertia",
        "flange_hint": "wrist_3_link",
        "tool_rot_euler_xyz_deg": (0.0, -90.0, 0.0),
        "max_torque_nm": [433.0, 433.0, 204.0, 70.0, 70.0, 70.0],
        "home_seed_deg": [0.0, -75.0, 110.0, -35.0, 90.0, 0.0],
        "color_tag": (0.78, 0.38, 0.90),
    },
]


# ============================================================
# 범용 6-DOF USD 기구학 & 정면 Elbow-Up DLS IK 솔버
# ============================================================
def _gf_mat_to_np(m: Gf.Matrix4d) -> Tuple[np.ndarray, np.ndarray, float]:
    t = np.array([float(m[3][0]), float(m[3][1]), float(m[3][2])], dtype=float)
    r_scaled = np.array([[float(m[j][i]) for j in range(3)] for i in range(3)], dtype=float)
    sx = float(np.linalg.norm(r_scaled[:, 0]))
    scale = sx if sx > 1e-6 else 1.0
    rot = r_scaled / scale
    u, _, vt = np.linalg.svd(rot)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    return t, rot, scale


def _quat_to_rot_mat(q) -> np.ndarray:
    im = q.GetImaginary()
    return Rotation.from_quat([float(im[0]), float(im[1]), float(im[2]), float(q.GetReal())]).as_matrix()


def _make_T(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = rot
    T[:3, 3] = pos
    return T


def _inv_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=float)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


class UniversalUsdArmKinematics:
    def __init__(
        self,
        stage: Usd.Stage,
        base_prim: Usd.Prim,
        ordered_joints: List[Usd.Prim],
        flange_prim: Usd.Prim,
        tool_rot_in_flange: np.ndarray,
    ):
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        base_pos, base_rot, _ = _gf_mat_to_np(xc.GetLocalToWorldTransform(base_prim))
        self.T_world_base = _make_T(base_pos, base_rot)
        self.base_pos = base_pos.copy()

        self.joint_steps = []
        self.limits_lo = []
        self.limits_hi = []
        for jp in ordered_joints:
            j = UsdPhysics.RevoluteJoint(jp)
            b0_t = j.GetBody0Rel().GetTargets()
            b1_t = j.GetBody1Rel().GetTargets()
            b0_p = stage.GetPrimAtPath(b0_t[0]) if b0_t else base_prim
            b1_p = stage.GetPrimAtPath(b1_t[0]) if b1_t else flange_prim
            _, _, s0 = _gf_mat_to_np(xc.GetLocalToWorldTransform(b0_p))
            _, _, s1 = _gf_mat_to_np(xc.GetLocalToWorldTransform(b1_p))

            lp0 = np.array(list(j.GetLocalPos0Attr().Get()), dtype=float) * s0
            lr0 = _quat_to_rot_mat(j.GetLocalRot0Attr().Get())
            lp1 = np.array(list(j.GetLocalPos1Attr().Get()), dtype=float) * s1
            lr1 = _quat_to_rot_mat(j.GetLocalRot1Attr().Get())

            axis_str = str(j.GetAxisAttr().Get() or "Z").lower()
            lo = j.GetLowerLimitAttr().Get()
            hi = j.GetUpperLimitAttr().Get()
            lo_deg = max(float(lo) + 2.0, -355.0) if (lo is not None and math.isfinite(lo)) else -355.0
            hi_deg = min(float(hi) - 2.0, 355.0) if (hi is not None and math.isfinite(hi)) else 355.0
            self.joint_steps.append((_make_T(lp0, lr0), axis_str, _inv_T(_make_T(lp1, lr1))))
            self.limits_lo.append(math.radians(lo_deg))
            self.limits_hi.append(math.radians(hi_deg))

        self.limits_lo = np.array(self.limits_lo, dtype=float)
        self.limits_hi = np.array(self.limits_hi, dtype=float)
        self.T_flange_tool = _make_T(np.zeros(3), tool_rot_in_flange)
        self.tcp_in_tool = np.array([TCP_OFFSET_ALONG_X, 0.0, 0.0], dtype=float)

        f_pos_usd, _, _ = _gf_mat_to_np(xc.GetLocalToWorldTransform(flange_prim))
        f_pos_fk, _, _, _ = self.fk_full(np.zeros(6))
        self.fk_zero_err_m = float(np.linalg.norm(f_pos_usd - f_pos_fk))

    def fk_full(self, q_rad: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
        T = self.T_world_base.copy()
        link_positions: List[np.ndarray] = []
        for (T0, axis, T1_inv), qi in zip(self.joint_steps, q_rad):
            Rq = np.eye(4, dtype=float)
            Rq[:3, :3] = Rotation.from_euler(axis, float(qi)).as_matrix()
            T = T @ T0 @ Rq @ T1_inv
            link_positions.append(T[:3, 3].copy())
        flange_pos = T[:3, 3].copy()
        T_tool = T @ self.T_flange_tool
        tool_rot = T_tool[:3, :3].copy()
        tcp_pos = T_tool[:3, 3] + tool_rot @ self.tcp_in_tool
        return flange_pos, tool_rot, tcp_pos, link_positions

    def solve_horizontal_ik(
        self,
        target_tcp: np.ndarray,
        home_seed_deg: List[float],
        q_seed_deg: Optional[np.ndarray] = None,
        forced_r_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, float, float, int]:
        """정면(+X) 수평 접근 + Elbow-Up 우선 IK 풀이. (forced_r_idx로 branch flip 원천 차단!)"""
        r_candidates = [
            np.eye(3, dtype=float),
            np.diag([1.0, -1.0, -1.0]).astype(float),
        ]
        r_indices = [forced_r_idx] if forced_r_idx is not None else [0, 1]

        seeds_deg = [
            home_seed_deg,
            [0.0, 25.0, 85.0, 0.0, -20.0, 0.0],
            [0.0, 35.0, 80.0, 0.0, -25.0, 0.0],
            [0.0, -65.0, 105.0, -40.0, 90.0, 0.0],
            [0.0, -50.0, 95.0, -45.0, 90.0, 0.0],
            [0.0, -80.0, 120.0, -40.0, 90.0, 0.0],
            [0.0, -60.0, 90.0, -30.0, -90.0, 0.0],
            [0.0, 25.0, -45.0, 0.0, 20.0, 0.0],
            [0.0, 40.0, -55.0, 0.0, 15.0, 0.0],
        ]
        if q_seed_deg is not None:
            # 연속 궤적 유지 시 시드 1개만 최우선 사용 (branch flip 방지!)
            seeds_deg = [list(q_seed_deg)] + seeds_deg[:3]

        best_q = np.radians(q_seed_deg if q_seed_deg is not None else home_seed_deg)
        best_cost = 1e9
        best_pos_err = 1e9
        best_ori_err = 1e9
        best_r_idx = r_indices[0]

        for r_idx in r_indices:
            r_des = r_candidates[r_idx]
            for s_deg in seeds_deg:
                q = np.clip(np.radians(s_deg), self.limits_lo, self.limits_hi)
                for _ in range(110):
                    _, r_cur, tcp, lpos = self.fk_full(q)
                    ep = target_tcp - tcp
                    er = Rotation.from_matrix(r_des @ r_cur.T).as_rotvec()
                    pos_err = float(np.linalg.norm(ep))
                    ori_err = float(np.linalg.norm(er))

                    j1_pen = 0.5 if abs(math.degrees(q[0])) > 75.0 else 0.0
                    elbow_z = min(lpos[1][2], lpos[2][2])
                    low_elbow_pen = max(0.0, 0.36 - elbow_z) * 1.5
                    min_link_z = min(p[2] for p in lpos)
                    floor_pen = max(0.0, 0.12 - min_link_z) * 5.0
                    seed_dist_pen = 0.0
                    if q_seed_deg is not None:
                        seed_dist_pen = 0.06 * float(np.linalg.norm(q - np.radians(q_seed_deg)))

                    cost = pos_err + 0.18 * ori_err + j1_pen + low_elbow_pen + floor_pen + seed_dist_pen
                    if cost < best_cost:
                        best_cost = cost
                        best_q = q.copy()
                        best_pos_err = pos_err
                        best_ori_err = ori_err
                        best_r_idx = r_idx
                    if pos_err < 1.5e-3 and ori_err < 8e-3 and j1_pen == 0.0 and floor_pen == 0.0 and low_elbow_pen == 0.0:
                        if q_seed_deg is None or float(np.linalg.norm(q - np.radians(q_seed_deg))) < 1.6:
                            return np.degrees(q), pos_err, ori_err, r_idx

                    err_vec = np.concatenate([ep, 0.35 * er])
                    jac = np.zeros((6, 6), dtype=float)
                    eps = 1e-5
                    for i in range(6):
                        q_p = q.copy()
                        q_p[i] += eps
                        _, r_p, tcp_p, _ = self.fk_full(q_p)
                        jac[:3, i] = (tcp_p - tcp) / eps
                        jac[3:, i] = 0.35 * Rotation.from_matrix(r_p @ r_cur.T).as_rotvec() / eps
                    lam = 0.045
                    dq = jac.T @ np.linalg.solve(jac @ jac.T + (lam * lam) * np.eye(6), err_vec)
                    dq = np.clip(dq, -0.22, 0.22)
                    q = np.clip(q + dq, self.limits_lo, self.limits_hi)

        return np.degrees(best_q), best_pos_err, best_ori_err, best_r_idx


# ============================================================
# 1. Task: 깨끗한 Stage (2층 제거, 5대 로봇 + 5개 쓰레기봉투만!) 구성 & 관측
# ============================================================
class CleanComparisonTask:
    def __init__(self, stage: Usd.Stage):
        self.stage = stage
        self.units: List[Dict] = []

    def _repair_2fgp20_cad(self, tool_prim: Usd.Prim) -> None:
        cad_usd = str(GRIPPER_CAD_USD)
        for p in Usd.PrimRange(tool_prim):
            has_tmp = False
            for spec in p.GetPrimStack():
                if spec.hasReferences:
                    for item in spec.referenceList.GetAddedOrExplicitItems():
                        if "/tmp/" in item.assetPath:
                            has_tmp = True
                            break
            if has_tmp or (p.GetName() == "CAD" and p.GetParent().GetName() == "Housing" and not p.GetChildren()):
                p.GetReferences().ClearReferences()
                p.GetReferences().AddReference(cad_usd)

    def _make_box(self, path: str, pos, size, color, collider=True) -> None:
        c = UsdGeom.Cube.Define(self.stage, path)
        c.GetSizeAttr().Set(1.0)
        c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        xf = UsdGeom.Xformable(c.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        if collider:
            UsdPhysics.CollisionAPI.Apply(c.GetPrim()).CreateCollisionEnabledAttr(True)

    def _order_chain_joints(self, arm_prim: Usd.Prim, base_prim: Usd.Prim) -> List[Usd.Prim]:
        rev_joints = [
            p for p in Usd.PrimRange(arm_prim)
            if p.IsA(UsdPhysics.RevoluteJoint) and "Tool_2FGP20" not in str(p.GetPath())
        ]
        by_b0: Dict[str, List[Usd.Prim]] = {}
        for jp in rev_joints:
            b0 = UsdPhysics.RevoluteJoint(jp).GetBody0Rel().GetTargets()
            if b0:
                by_b0.setdefault(str(b0[0]), []).append(jp)
        ordered: List[Usd.Prim] = []
        curr = str(base_prim.GetPath())
        visited = set()
        for _ in range(10):
            cands = [jp for jp in by_b0.get(curr, []) if str(jp.GetPath()) not in visited]
            if not cands:
                break
            jp = cands[0]
            visited.add(str(jp.GetPath()))
            ordered.append(jp)
            b1 = UsdPhysics.RevoluteJoint(jp).GetBody1Rel().GetTargets()
            if not b1:
                break
            curr = str(b1[0])
        if len(ordered) != 6:
            ordered = sorted(rev_joints, key=lambda p: p.GetName())[:6]
        return ordered

    def _find_prim_by_name(self, root_prim: Usd.Prim, name_hint: str, require_rb: bool = True) -> Optional[Usd.Prim]:
        for p in Usd.PrimRange(root_prim):
            if p.GetName() == name_hint and (not require_rb or p.HasAPI(UsdPhysics.RigidBodyAPI)):
                return p
        for p in Usd.PrimRange(root_prim):
            if name_hint in p.GetName() and (not require_rb or p.HasAPI(UsdPhysics.RigidBodyAPI)):
                return p
        return None

    def setup_scene(self) -> None:
        UsdGeom.Xform.Define(self.stage, "/World")
        UsdGeom.Xform.Define(self.stage, ARENA_ROOT)

        # PhysicsScene (TGS 120Hz)
        sc = UsdPhysics.Scene.Define(self.stage, "/World/physicsScene")
        sc.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        sc.CreateGravityMagnitudeAttr().Set(9.81)
        px_sc = PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim())
        px_sc.CreateSolverTypeAttr().Set("TGS")
        px_sc.CreateTimeStepsPerSecondAttr().Set(120)

        # 균일 밝은 조명
        dome = UsdLux.DomeLight.Define(self.stage, "/World/EvenDomeLight")
        dome.CreateIntensityAttr(750.0)

        # 깔끔한 바닥 (상면 z = 0.0)
        self._make_box(
            f"{ARENA_ROOT}/ArenaFloor",
            (0.4, 0.0, -0.03),
            (6.0, 15.0, 0.06),
            (0.88, 0.90, 0.92),
            collider=True,
        )

        # 봉투 물리 재질 (실물 마찰 + Compliant Contact)
        bag_mat_path = f"{ARENA_ROOT}/BagPhysMat"
        bag_mat = UsdShade.Material.Define(self.stage, bag_mat_path)
        pm = UsdPhysics.MaterialAPI.Apply(bag_mat.GetPrim())
        pm.CreateStaticFrictionAttr(1.30)
        pm.CreateDynamicFrictionAttr(1.05)
        pm.CreateRestitutionAttr(0.0)
        px_pm = PhysxSchema.PhysxMaterialAPI.Apply(bag_mat.GetPrim())
        px_pm.CreateCompliantContactStiffnessAttr(6000.0)
        px_pm.CreateCompliantContactDampingAttr(420.0)
        bag_mat_bind = UsdShade.Material(bag_mat.GetPrim())

        # 봉투 시각 재질
        bag_vis_mat = UsdShade.Material.Define(self.stage, f"{ARENA_ROOT}/BagVisMat")
        sh = UsdShade.Shader.Define(self.stage, f"{ARENA_ROOT}/BagVisMat/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.92, 0.94, 0.97))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
        bag_vis_mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")

        self.units = []
        for idx, spec in enumerate(ROBOT_SPECS):
            slot_y = SLOT_YS[idx]
            slot_root = f"{ARENA_ROOT}/Slot_{idx+1}_{spec['name']}"
            UsdGeom.Xform.Define(self.stage, slot_root)

            # 1) 페데스탈 (0.30m, 상판을 5mm 낮춰 로봇 베이스와 초기 충돌 방지) + 식별 색상 띠
            self._make_box(
                f"{slot_root}/Pedestal",
                (BASE_X, slot_y, (PEDESTAL_H - 0.006) * 0.5),
                (0.48, 0.48, PEDESTAL_H - 0.006),
                (0.24, 0.26, 0.30),
                collider=True,
            )
            self._make_box(
                f"{slot_root}/ColorStrip",
                (BASE_X + 0.245, slot_y, PEDESTAL_H * 0.5),
                (0.02, 0.44, 0.08),
                spec["color_tag"],
                collider=False,
            )

            # 2) 로봇 로드
            arm_path = f"{slot_root}/Arm"
            add_reference_to_stage(usd_path=spec["usd"], prim_path=arm_path)
            arm_prim = self.stage.GetPrimAtPath(arm_path)
            xf_arm = UsdGeom.Xformable(arm_prim)
            xf_arm.ClearXformOpOrder()
            xf_arm.AddTranslateOp().Set(Gf.Vec3d(BASE_X, slot_y, PEDESTAL_H))

            # 중첩 ArticulationRoot 정리 -> arm_prim에 단일 적용
            for p in Usd.PrimRange(arm_prim):
                if p != arm_prim and p.HasAPI(UsdPhysics.ArticulationRootAPI):
                    p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            UsdPhysics.ArticulationRootAPI.Apply(arm_prim)
            px_art = PhysxSchema.PhysxArticulationAPI.Apply(arm_prim)
            px_art.CreateEnabledSelfCollisionsAttr().Set(False)
            px_art.CreateSolverPositionIterationCountAttr().Set(32)
            px_art.CreateSolverVelocityIterationCountAttr().Set(4)

            base_prim = self._find_prim_by_name(arm_prim, spec["base_link_hint"], require_rb=True)
            flange_prim = self._find_prim_by_name(arm_prim, spec["flange_hint"], require_rb=True)
            if base_prim is None or flange_prim is None:
                raise RuntimeError(f"[{spec['name']}] base/flange 미발견")

            # [핵심 수정] UR17g_1300의 smart_panel(플랜지 끝 부착물)이 2FGP20 Housing과 충돌 폭발하는 것 방지!
            for p in list(Usd.PrimRange(arm_prim)):
                if p.IsValid() and "smart_panel" in p.GetName().lower():
                    if p.IsA(UsdGeom.Imageable):
                        UsdGeom.Imageable(p).MakeInvisible()
                    p.SetActive(False)

            # [핵심 수정] 기존 내부 root_joint 비활성화 후 현재 페데스탈 좌표에 BaseFixed 생성
            for p in list(Usd.PrimRange(arm_prim)):
                if p.IsValid() and p.IsA(UsdPhysics.FixedJoint) and "root" in p.GetName().lower():
                    p.SetActive(False)
            fb = UsdPhysics.FixedJoint.Define(self.stage, f"{slot_root}/BaseFixed")
            fb.CreateBody1Rel().SetTargets([base_prim.GetPath()])
            fb.CreateLocalPos0Attr().Set(Gf.Vec3f(float(BASE_X), float(slot_y), float(PEDESTAL_H)))
            fb.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            fb.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            fb.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

            # 3) 2FGP20 곡면 그리퍼 로드 및 플랜지 장착
            tool_path = f"{arm_path}/Tool_2FGP20"
            add_reference_to_stage(usd_path=str(GRIPPER_USD), prim_path=tool_path)
            tool_prim = self.stage.GetPrimAtPath(tool_path)
            self._repair_2fgp20_cad(tool_prim)
            if tool_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                tool_prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)

            xc = UsdGeom.XformCache(Usd.TimeCode.Default())
            f_pos, f_rot, _ = _gf_mat_to_np(xc.GetLocalToWorldTransform(flange_prim))
            tool_rot_local = Rotation.from_euler("xyz", spec["tool_rot_euler_xyz_deg"], degrees=True).as_matrix()
            tool_rot_world = f_rot @ tool_rot_local
            q_xyzw = Rotation.from_matrix(tool_rot_world).as_quat()

            local_t = f_pos - np.array([BASE_X, slot_y, PEDESTAL_H], dtype=float)
            xf_tool = UsdGeom.Xformable(tool_prim)
            xf_tool.ClearXformOpOrder()
            xf_tool.AddTranslateOp().Set(Gf.Vec3d(float(local_t[0]), float(local_t[1]), float(local_t[2])))
            xf_tool.AddOrientOp().Set(Gf.Quatf(float(q_xyzw[3]), Gf.Vec3f(float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))))

            housing_prim = self._find_prim_by_name(tool_prim, "Housing", require_rb=True)
            wrist_joint = UsdPhysics.FixedJoint.Define(self.stage, f"{arm_path}/WristMount")
            wrist_joint.CreateBody0Rel().SetTargets([flange_prim.GetPath()])
            wrist_joint.CreateBody1Rel().SetTargets([housing_prim.GetPath()])
            ql_xyzw = Rotation.from_matrix(tool_rot_local).as_quat()
            wrist_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            wrist_joint.CreateLocalRot0Attr().Set(
                Gf.Quatf(float(ql_xyzw[3]), float(ql_xyzw[0]), float(ql_xyzw[1]), float(ql_xyzw[2]))
            )
            wrist_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            wrist_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

            # 4) 6축 관절 드라이브 설정 (실제 max_torque_nm 반영)
            joints = self._order_chain_joints(arm_prim, base_prim)
            drives: List[UsdPhysics.DriveAPI] = []
            stiff_base = [3000.0, 4200.0, 3200.0, 1200.0, 1200.0, 900.0]
            damp_base = [300.0, 420.0, 320.0, 120.0, 120.0, 90.0]
            for j_idx, jp in enumerate(joints):
                drv = UsdPhysics.DriveAPI.Get(jp, "angular") or UsdPhysics.DriveAPI.Apply(jp, "angular")
                drv.CreateTypeAttr("force")
                drv.CreateStiffnessAttr(stiff_base[j_idx])
                drv.CreateDampingAttr(damp_base[j_idx])
                drv.CreateMaxForceAttr(float(spec["max_torque_nm"][j_idx]))
                drives.append(drv)

            # 그리퍼 손가락 드라이브
            f_neg_drv = UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(f"{tool_path}/FingerNegativeSlide"), "linear")
            f_pos_drv = UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(f"{tool_path}/FingerPositiveSlide"), "linear")
            for fd in (f_neg_drv, f_pos_drv):
                if fd:
                    fd.CreateStiffnessAttr(22000.0)
                    fd.CreateDampingAttr(320.0)
                    fd.CreateMaxForceAttr(350.0)
                    fd.GetTargetPositionAttr().Set(0.0)

            # 5) 20L / 5.0 kg 묶인 쓰레기봉투 스폰 (원래 Z-up 직립 모델: raw size = 0.55 x 0.497 x 0.791m)
            bag_path = f"{slot_root}/TrashBag_20L_5kg"
            add_reference_to_stage(usd_path=str(BAG_USD), prim_path=bag_path)
            bag_prim = self.stage.GetPrimAtPath(bag_path)
            sx = BAG_WIDTH_M / 0.550
            sy = BAG_WIDTH_M / 0.497
            sz = BAG_HEIGHT_M / 0.791
            xf_bag = UsdGeom.Xformable(bag_prim)
            xf_bag.ClearXformOpOrder()
            xf_bag.AddTranslateOp().Set(Gf.Vec3d(BASE_X + BAG_SPAWN_X, slot_y, 0.004))
            xf_bag.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))

            UsdPhysics.RigidBodyAPI.Apply(bag_prim).CreateRigidBodyEnabledAttr(True)
            px_bag = PhysxSchema.PhysxRigidBodyAPI.Apply(bag_prim)
            px_bag.CreateSolverPositionIterationCountAttr().Set(16)
            px_bag.CreateSolverVelocityIterationCountAttr().Set(4)
            px_bag.CreateLinearDampingAttr().Set(0.8)
            px_bag.CreateAngularDampingAttr().Set(1.5)
            UsdPhysics.MassAPI.Apply(bag_prim).CreateMassAttr(BAG_MASS_KG)
            for p in Usd.PrimRange(bag_prim):
                if p.IsA(UsdGeom.Mesh):
                    UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
                    UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexDecomposition")
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(
                        bag_mat_bind, UsdShade.Tokens.weakerThanDescendants, "physics"
                    )
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(
                        bag_vis_mat, UsdShade.Tokens.strongerThanDescendants
                    )

            # 6) 기구학 초기화: 먼저 예상 파지점(GRASP)을 풀어 branch(r_idx)를 확정한 뒤,
            #    동일 branch에서 상공 대기(HOME)와 사전 정렬(PRE_GRASP)을 연속 시드로 계산 -> branch flip 0°!
            kin = UniversalUsdArmKinematics(self.stage, base_prim, joints, flange_prim, tool_rot_local)
            p_grasp_nom = np.array([BASE_X + BAG_SPAWN_X, slot_y, MIN_SAFE_GRASP_Z + 0.01], dtype=float)
            q_grasp_nom, _, _, r_idx_nom = kin.solve_horizontal_ik(p_grasp_nom, spec["home_seed_deg"])
            p_home = np.array([BASE_X + BAG_SPAWN_X - 0.16, slot_y, 0.56], dtype=float)
            q_home, err_home_p, _, _ = kin.solve_horizontal_ik(
                p_home, spec["home_seed_deg"], q_seed_deg=q_grasp_nom, forced_r_idx=r_idx_nom
            )
            for drv, q_deg in zip(drives, q_home):
                drv.GetTargetPositionAttr().Set(float(q_deg))

            unit = {
                "name": spec["name"],
                "label": spec["label"],
                "slot_y": slot_y,
                "home_seed_deg": spec["home_seed_deg"],
                "arm_path": arm_path,
                "flange_path": str(flange_prim.GetPath()),
                "bag_path": bag_path,
                "drives": drives,
                "f_neg_drv": f_neg_drv,
                "f_pos_drv": f_pos_drv,
                "kin": kin,
                "r_idx": r_idx_nom,
                "fk_zero_err_mm": round(kin.fk_zero_err_m * 1000.0, 2),
                "q_home": q_home,
                "q_pre": q_home.copy(),
                "q_grasp": q_grasp_nom.copy(),
                "q_lift": q_home.copy(),
                "ik_grasp_err_mm": 0.0,
                "ik_grasp_ori_deg": 0.0,
                "ik_lift_err_mm": 0.0,
                "bag_init_z": None,
                "bag_peak_z": 0.0,
                "bag_hold_end_z": 0.0,
            }
            self.units.append(unit)
            print(f"[Setup] {spec['name']:10s} | FK_zero_err={unit['fk_zero_err_mm']:5.2f}mm | r_idx={r_idx_nom} | home_err={err_home_p*1000:.1f}mm")

    def plan_live_grasp_from_settled_bags(self) -> None:
        """봉투가 바닥에 완전히 안착한 뒤 실제 월드 BBox 중심을 읽어 동일 branch로 연속 IK 계획!"""
        bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        for u in self.units:
            bp = self.stage.GetPrimAtPath(u["bag_path"])
            bb = bbc.ComputeWorldBound(bp).ComputeAlignedBox()
            mn, mx = bb.GetMin(), bb.GetMax()
            cx = 0.5 * (float(mn[0]) + float(mx[0]))
            cy = 0.5 * (float(mn[1]) + float(mx[1]))
            cz = 0.5 * (float(mn[2]) + float(mx[2]))
            u["bag_init_z"] = cz

            grasp_z = max(MIN_SAFE_GRASP_Z, min(cz - 0.02, 0.175))
            p_pre = np.array([cx - 0.25, cy, grasp_z + 0.03], dtype=float)
            p_grasp = np.array([cx, cy, grasp_z], dtype=float)
            p_lift = np.array([cx - 0.04, cy, grasp_z + LIFT_DELTA_Z], dtype=float)

            # 동일 branch(forced_r_idx) + 연속 시드(q_home -> q_pre -> q_grasp -> q_lift)로 뒤집힘 0° 보장!
            r_idx = u["r_idx"]
            q_pre, e_pre, _, _ = u["kin"].solve_horizontal_ik(p_pre, u["home_seed_deg"], q_seed_deg=u["q_home"], forced_r_idx=r_idx)
            q_grasp, e_grp, o_grp, _ = u["kin"].solve_horizontal_ik(p_grasp, u["home_seed_deg"], q_seed_deg=q_pre, forced_r_idx=r_idx)
            q_lift, e_lft, _, _ = u["kin"].solve_horizontal_ik(p_lift, u["home_seed_deg"], q_seed_deg=q_grasp, forced_r_idx=r_idx)

            u["q_pre"] = q_pre
            u["q_grasp"] = q_grasp
            u["q_lift"] = q_lift
            u["ik_grasp_err_mm"] = round(e_grp * 1000.0, 1)
            u["ik_grasp_ori_deg"] = round(math.degrees(o_grp), 1)
            u["ik_lift_err_mm"] = round(e_lft * 1000.0, 1)
            print(
                f"[Plan] {u['name']:10s} | bag=({cx:.2f},{cy:.2f},{cz:.2f}) | "
                f"IK_err: pre={e_pre*1000:4.1f}mm, grasp={u['ik_grasp_err_mm']:4.1f}mm "
                f"(ori={u['ik_grasp_ori_deg']:4.1f}deg), lift={u['ik_lift_err_mm']:4.1f}mm"
            )

    def get_observations(self) -> List[Dict]:
        bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        out = []
        for u in self.units:
            bp = self.stage.GetPrimAtPath(u["bag_path"])
            bb = bbc.ComputeWorldBound(bp).ComputeAlignedBox()
            mn, mx = bb.GetMin(), bb.GetMax()
            c = [0.5 * (float(mn[i]) + float(mx[i])) for i in range(3)]
            out.append({"name": u["name"], "bag_center": c})
        return out


# ============================================================
# 2. Controller: 5대 병렬 동시 파지·인양·유지 FSM
# ============================================================
class ParallelPickController:
    PHASES = [
        ("SETTLE", 1.2),
        ("PRE_GRASP", 1.5),
        ("APPROACH", 1.6),
        ("CLOSE_GRIP", 1.4),
        ("LIFT", 2.2),
        ("HOLD", 3.5),
        ("DONE", 999.0),
    ]

    def __init__(self, task: CleanComparisonTask):
        self.task = task
        self.phase_idx = 0
        self.phase_t = 0.0
        self.planned = False
        self.finished = False
        self.summary: List[Dict] = []

    @property
    def phase_name(self) -> str:
        return self.PHASES[self.phase_idx][0]

    @staticmethod
    def _interp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
        a = max(0.0, min(1.0, alpha))
        s = 0.5 * (1.0 - math.cos(math.pi * a))
        return q0 + (q1 - q0) * s

    def forward(self, obs_list: List[Dict], dt: float) -> None:
        if self.finished:
            return
        dt = max(0.0, min(dt, 0.05))
        self.phase_t += dt
        pname, dur = self.PHASES[self.phase_idx]
        alpha = min(1.0, self.phase_t / max(dur, 1e-6))

        for u, obs in zip(self.task.units, obs_list):
            bz = obs["bag_center"][2]
            if pname == "SETTLE":
                q_cmd = u["q_home"]
                grip_cmd = FINGER_OPEN_M
            elif pname == "PRE_GRASP":
                q_cmd = self._interp(u["q_home"], u["q_pre"], alpha)
                grip_cmd = FINGER_OPEN_M
            elif pname == "APPROACH":
                q_cmd = self._interp(u["q_pre"], u["q_grasp"], alpha)
                grip_cmd = FINGER_OPEN_M
            elif pname == "CLOSE_GRIP":
                q_cmd = u["q_grasp"]
                grip_cmd = FINGER_CLOSE_M * alpha
            elif pname == "LIFT":
                q_cmd = self._interp(u["q_grasp"], u["q_lift"], alpha)
                grip_cmd = FINGER_CLOSE_M
                u["bag_peak_z"] = max(u["bag_peak_z"], bz)
            elif pname == "HOLD":
                q_cmd = u["q_lift"]
                grip_cmd = FINGER_CLOSE_M
                u["bag_peak_z"] = max(u["bag_peak_z"], bz)
                u["bag_hold_end_z"] = bz
            else:
                q_cmd = u["q_lift"]
                grip_cmd = FINGER_CLOSE_M

            for drv, q_deg in zip(u["drives"], q_cmd):
                drv.GetTargetPositionAttr().Set(float(q_deg))
            if u["f_neg_drv"]:
                u["f_neg_drv"].GetTargetPositionAttr().Set(float(+grip_cmd))
            if u["f_pos_drv"]:
                u["f_pos_drv"].GetTargetPositionAttr().Set(float(-grip_cmd))

        if self.phase_t >= dur and self.phase_idx < len(self.PHASES) - 1:
            self.phase_idx += 1
            self.phase_t = 0.0
            print(f"[CompareCtrl] Phase -> {self.phase_name}")
            if self.phase_name == "PRE_GRASP" and not self.planned:
                self.planned = True
                self.task.plan_live_grasp_from_settled_bags()
            elif self.phase_name == "DONE":
                self._finalize_report()

    def _finalize_report(self) -> None:
        self.finished = True
        self.summary = []
        print("\n==================== 5종 로봇팔 20L(5kg) 병렬 파지 비교 결과 ====================")
        for u in self.task.units:
            z0 = u["bag_init_z"] if u["bag_init_z"] is not None else 0.0
            dz_peak = u["bag_peak_z"] - z0
            dz_hold = u["bag_hold_end_z"] - z0
            ik_ok = u["ik_grasp_err_mm"] < 25.0 and u["ik_lift_err_mm"] < 25.0
            lifted_ok = dz_peak >= 0.25
            held_ok = dz_hold >= 0.22

            if ik_ok and lifted_ok and held_ok:
                verdict = "PASS"
                reason = f"도달·파지·인양·3.5초 유지 성공 (최대 Δz={dz_peak*100:.1f}cm, 유지말기 Δz={dz_hold*100:.1f}cm)"
            elif not ik_ok:
                verdict = "FAIL (리치/IK 한계)"
                reason = f"봉투 도달 IK 오차 큼 (grasp={u['ik_grasp_err_mm']}mm, lift={u['ik_lift_err_mm']}mm)"
            elif not lifted_ok:
                verdict = "FAIL (파지/토크 부족)"
                reason = f"최대 인양 Δz={dz_peak*100:.1f}cm (파지 미달 또는 토크 부족)"
            else:
                verdict = "FAIL (유지 중 낙하)"
                reason = f"인양 Δz={dz_peak*100:.1f}cm 후 유지 말기 Δz={dz_hold*100:.1f}cm"

            rec = {
                "name": u["name"],
                "label": u["label"],
                "ik_grasp_err_mm": u["ik_grasp_err_mm"],
                "ik_lift_err_mm": u["ik_lift_err_mm"],
                "dz_peak_cm": round(dz_peak * 100.0, 1),
                "dz_hold_cm": round(dz_hold * 100.0, 1),
                "verdict": verdict,
                "reason": reason,
            }
            self.summary.append(rec)
            print(f"  - {u['label']:32s} | {verdict:18s} | {reason}")
        print("===============================================================================\n")


def setup_clean_arena():
    tl = omni.timeline.get_timeline_interface()
    if tl.is_playing():
        tl.stop()

    # 기존 엘리베이터 및 비교 구독 모두 해제
    for attr in ("_echo_elevator_sub", "_echo_compare_sub"):
        old_sub = getattr(builtins, attr, None)
        if old_sub is not None:
            try:
                old_sub.unsubscribe()
            except Exception:
                pass
            setattr(builtins, attr, None)

    # 2층 구조물 포함 기존 Stage 완전 초기화 -> 오직 로봇 5대 + 쓰레기봉투 5개만!
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    task = CleanComparisonTask(stage)
    task.setup_scene()
    ctrl = ParallelPickController(task)

    def _on_update(evt):
        if not tl.is_playing():
            return
        dt = float(evt.payload.get("dt", 1.0 / 60.0))
        ctrl.forward(task.get_observations(), dt)

    sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
        _on_update, name="echo_trash_robot_comparison"
    )
    builtins._echo_compare_sub = sub
    builtins._echo_compare_task = task
    builtins._echo_compare_ctrl = ctrl

    # 카메라를 5대 로봇 전체(M1013 ~ UR17g_1300)가 한눈에 꽉 차게 정면 사선으로 세팅
    vp = vp_util.get_active_viewport()
    cam_path = "/World/RobotComparisonArena/ArenaOverviewCam"
    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.GetFocalLengthAttr().Set(17.0)
    cxf = UsdGeom.Xformable(cam.GetPrim())
    cxf.ClearXformOpOrder()
    cxf.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(7.8, -3.2, 3.6),
            Gf.Vec3d(0.4, 0.0, 0.50),
            Gf.Vec3d(0, 0, 1),
        ).GetInverse()
    )
    vp.camera_path = cam_path
    print("[READY] 깨끗한 Stage에 로봇 5대 + 20L(5kg) 쓰레기봉투 5개 배치 완료!")


setup_clean_arena()
