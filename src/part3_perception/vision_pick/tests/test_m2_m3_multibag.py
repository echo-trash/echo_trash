#!/usr/bin/env python3
"""표준 쓰레기봉투 5종(trashbag_00~04) + legacy_bag20L 대상 M1+M2+M3 다중 모델 검증 & 4-패널 시각화.

특징:
- 캡처 직전 `hide_debug_markers()`로 뷰포트 3D 마커를 숨겨 YOLO/D455에 0% 간섭 보장
- 추정 완료 후 `show_grasp_debug_markers()`로 TCP 구체, 6-DoF 축, 2FGP20 패드 바, PRE_GRASP 마커 렌더링
- 봉투별 4-패널 리포트 저장: captures/vision_pick/report_<bag>.png

실행:
    # 5종 전체 일괄 검증
    python3 src/part3_perception/vision_pick/tests/test_m2_m3_multibag.py --host 10.10.0.2 --port 8226 --bag all
    # 특정 봉투만 검증
    python3 src/part3_perception/vision_pick/tests/test_m2_m3_multibag.py --host 10.10.0.2 --port 8226 --bag trashbag_00
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402
from src.part3_perception.vision_pick.config import VisionPickConfig  # noqa: E402
from src.part3_perception.vision_pick.experiment_logger import ExperimentLogger  # noqa: E402
from src.part3_perception.vision_pick.grasp_pose_estimator import (  # noqa: E402
    compute_world_xy_pca,
    estimate_grasp_single_frame,
    filter_out_robot_self_points,
    fuse_multiframe_estimates,
    normalize_pi_yaw,
)
from src.part3_perception.vision_pick.perception_yolo import YoloSegPerceptor  # noqa: E402
from src.part3_perception.vision_pick.sensor_interface import (  # noqa: E402
    SensorFrame,
    filter_valid_depth,
    make_alignment_overlay_image,
)
from src.part3_perception.vision_pick.tests.test_m1_sensor_isaac import sync_vision_pick_to_msi  # noqa: E402
from src.part3_perception.vision_pick.transforms import invert_se3, transform_points  # noqa: E402

# (상대 USD 경로, 메쉬 필터 키워드, 정규화 목표 높이 m [None이면 어셋 원본 크기 1.0 그대로 사용])
BAGS: Dict[str, Tuple[str, str, float | None]] = {
    "trashbag_00": ("assets/props/full_trash_bag_tied/full-trash-bag-tied.usd", "", None),
    "trashbag_01": ("assets/props/trashbag_2k.gltf/trashbag_2k.usd", "", 0.34),
    "trashbag_02": ("assets/props/trash_bags_pack/scene.usd", "Bag02", 0.34),
    "trashbag_03": ("assets/props/trash_bags_pack/scene.usd", "Bag00", 0.34),
    "trashbag_04": ("assets/props/trash_bags_pack/scene.usd", "Bag03", 0.34),
    "legacy_bag20L": ("LEGACY", "", 0.45),
}


def setup_base_scene(host: str, port: int) -> None:
    """개방형 무광 회색 바닥 + 최신 Arm AMR(z=0.62m) + OBSERVE_REFINE 자세 세팅 (1회)."""
    code = """
import builtins, carb, numpy as np, omni.timeline, omni.usd
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

carb.settings.get_settings().set("/app/omni.graph.scriptnode/opt_in", True)
tl = omni.timeline.get_timeline_interface()
tl.stop()
for _k in ("_pick_sub", "_avoid_sub", "_fold_sub", "_drive_sub", "_ap_tl_sub", "_ap_upd_sub"):
    _s = getattr(builtins, _k, None)
    if _s is not None:
        try: _s.unsubscribe()
        except Exception: pass
        setattr(builtins, _k, None)
old_s = getattr(builtins, "_vp_sensor", None)
if old_s is not None:
    try: old_s.close()
    except Exception: pass
    builtins._vp_sensor = None

ctx = omni.usd.get_context()
ctx.new_stage()
st = ctx.get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)

ps = UsdPhysics.Scene.Define(st, "/physicsScene")
ps.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
ps.CreateGravityMagnitudeAttr(9.81)
pxs = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
pxs.CreateTimeStepsPerSecondAttr(60)
pxs.CreateEnableGPUDynamicsAttr(True)
pxs.CreateBroadphaseTypeAttr("GPU")

st.DefinePrim("/World", "Xform")
UsdLux.DomeLight.Define(st, "/World/DomeLight").CreateIntensityAttr(560.0)
key = UsdLux.DistantLight.Define(st, "/World/SoftKeyLight")
key.CreateIntensityAttr(400.0)
key.CreateAngleAttr(45.0)
UsdGeom.XformCommonAPI(key.GetPrim()).SetRotate(Gf.Vec3f(35.0, 15.0, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)

floor = UsdGeom.Cube.Define(st, "/World/GrayFloor")
floor.CreateSizeAttr(1.0)
f_xf = UsdGeom.XformCommonAPI(floor.GetPrim())
f_xf.SetTranslate(Gf.Vec3d(0.0, 0.0, -0.50))
f_xf.SetScale(Gf.Vec3f(16.0, 16.0, 1.00))
UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
_fmat = UsdShade.Material.Define(st, "/World/GrayFloorMat")
_fsh = UsdShade.Shader.Define(st, "/World/GrayFloorMat/Shader")
_fsh.CreateIdAttr("UsdPreviewSurface")
_fsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.36, 0.36, 0.36))
_fsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.88)
_fmat.CreateSurfaceOutput().ConnectToSource(_fsh.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI(floor).Bind(_fmat)

REPO = "/home/rokey/echo_trash"
arm_prim = st.DefinePrim("/World/arm_amr", "Xform")
arm_prim.GetReferences().AddReference(f"{REPO}/assets/robot/mobile_manipulator/mobile_manipulator_m0609c_jhk.usd")
axf = UsdGeom.Xformable(arm_prim)
axf.ClearXformOpOrder()
axf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
axf.AddRotateZOp().Set(0.0)

for _hn in ("FrontCamRenderProduct", "FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo",
            "LidarRenderProduct", "LidarScan", "LidarScanAssembler"):
    _hp = st.GetPrimAtPath(f"/World/arm_amr/ROS_Sensors/{_hn}")
    if _hp.IsValid():
        _hp.SetActive(False)
# 단독 cmd_vel 제어 시 OmniGraph 기본 0-속도 브레이크 덮어쓰기 방지
for _gn in ("steering_wheel_controller", "ROS_Odometry"):
    _gp = st.GetPrimAtPath(f"/World/arm_amr/{_gn}")
    if _gp.IsValid():
        _gp.SetActive(False)

set_camera_view(eye=[1.6, -1.6, 1.2], target=[0.4, 0.0, 0.3])
print("BASE_SCENE_OK")
"""
    res = exec_remote(code, host=host, port=port, timeout=45.0)
    if res.get("traceback"):
        raise RuntimeError("\n".join(res["traceback"]))


def spawn_bag_and_observe(
    host: str,
    port: int,
    bag_name: str,
    bag_x: float,
    bag_yaw_deg: float,
    physics_mode: str = "rigid",
) -> None:
    rel_usd, mesh_kw, norm_h = BAGS[bag_name]
    if physics_mode == "soft":
        # Tier 3 FEM 연체 (tier3_half_full_tuned 프리셋: Young's=240kPa, Poisson=0.30, Damping=0.15)
        body_code = f"""
from pxr import Vt, UsdShade, Sdf
from omni.physx.scripts import deformableUtils

_src_path = f"{{REPO}}/{rel_usd}" if "{rel_usd}" != "LEGACY" else f"{{REPO}}/isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd"
_tmp_ref = st.DefinePrim("/World/_tmp_soft_src", "Xform")
if "{rel_usd}" == "LEGACY":
    _tmp_ref.GetReferences().AddReference(_src_path, "/World/CurvedGripper_TestBags/M1013_Row2/TiedBagModel")
else:
    _tmp_ref.GetReferences().AddReference(_src_path)
_kw = "{mesh_kw}"
_src_mesh = None
for _ch in Usd.PrimRange(_tmp_ref):
    if _ch.IsA(UsdGeom.Mesh):
        if (not _kw) or (_kw in _ch.GetName()) or (_kw in str(_ch.GetPath())):
            _src_mesh = UsdGeom.Mesh(_ch)
            break
if _src_mesh is None:
    raise RuntimeError("FEM 연체 대상 메쉬를 찾지 못했습니다")

_raw_pts = np.array(_src_mesh.GetPointsAttr().Get(), dtype=float)
_M_src = np.array(UsdGeom.Xformable(_src_mesh.GetPrim()).ComputeLocalToWorldTransform(0), dtype=float).T
_pw0 = (_M_src @ np.hstack([_raw_pts, np.ones((len(_raw_pts), 1))]).T).T[:, :3]
_fcounts = list(_src_mesh.GetFaceVertexCountsAttr().Get())
_findices = list(_src_mesh.GetFaceVertexIndicesAttr().Get())
st.RemovePrim("/World/_tmp_soft_src")

_h0 = float((_pw0.max(0) - _pw0.min(0))[2])
_norm_h = {repr(norm_h)}
_sc = 1.0 if (_norm_h is None) else (float(_norm_h) / max(_h0, 1e-4))
_c0 = 0.5 * (_pw0.min(0) + _pw0.max(0))
_p_norm = np.column_stack([
    (_pw0[:, 0] - _c0[0]) * _sc,
    (_pw0[:, 1] - _c0[1]) * _sc,
    (_pw0[:, 2] - _pw0[:, 2].min()) * _sc,
])
# Z 회전 적용
_ry = np.radians({float(bag_yaw_deg):.2f})
_cr, _sr = float(np.cos(_ry)), float(np.sin(_ry))
_p_rot = np.column_stack([
    _p_norm[:, 0] * _cr - _p_norm[:, 1] * _sr + {float(bag_x):.3f},
    _p_norm[:, 0] * _sr + _p_norm[:, 1] * _cr,
    _p_norm[:, 2] + 0.005,
])

_dm = UsdGeom.Mesh.Define(st, "/World/test_bags/active_bag/body")
_dm.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in _p_rot]))
_dm.CreateFaceVertexCountsAttr(Vt.IntArray(_fcounts))
_dm.CreateFaceVertexIndicesAttr(Vt.IntArray(_findices))
_dm.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

_vmat = UsdShade.Material.Define(st, "/World/test_bags/SoftVisMat")
_vpbr = UsdShade.Shader.Define(st, "/World/test_bags/SoftVisMat/PBR")
_vpbr.CreateIdAttr("UsdPreviewSurface")
_vpbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.10, 0.11, 0.13))
_vpbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.38)
_vmat.CreateSurfaceOutput().ConnectToSource(_vpbr.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI.Apply(_dm.GetPrim()).Bind(_vmat)

_dmat_path = "/World/test_bags/TrashbagDeformableMat"
deformableUtils.add_deformable_body_material(
    st, _dmat_path,
    youngs_modulus=280000.0,
    poissons_ratio=0.30,
    elasticity_damping=0.15,
    damping_scale=0.85,
    density=120.0,
    dynamic_friction=2.0,
)
deformableUtils.add_physx_deformable_body(
    st, _dm.GetPath(),
    collision_simplification=True,
    simulation_hexahedral_resolution=10,
    solver_position_iteration_count=24,
    vertex_velocity_damping=0.008,
    self_collision=False,
)
_pc = PhysxSchema.PhysxCollisionAPI.Apply(_dm.GetPrim())
_pc.CreateContactOffsetAttr(0.003)
_pc.CreateRestOffsetAttr(0.0)
UsdShade.MaterialBindingAPI.Apply(_dm.GetPrim()).Bind(
    UsdShade.Material(st.GetPrimAtPath(_dmat_path)),
    UsdShade.Tokens.weakerThanDescendants, "physics",
)
_skip_rigid_xform = True
"""
    elif rel_usd == "LEGACY":
        body_code = """
bag_body.GetReferences().AddReference(
    f"{REPO}/isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd",
    "/World/CurvedGripper_TestBags/M1013_Row2/TiedBagModel",
)
UsdPhysics.RigidBodyAPI.Apply(bag_body)
UsdPhysics.MassAPI.Apply(bag_body).CreateMassAttr(3.0)
_tmeshes = [p for p in Usd.PrimRange(bag_body) if p.IsA(UsdGeom.Mesh) and p.IsActive()]
_skip_rigid_xform = False
"""
    else:
        body_code = f"""
from pxr import UsdShade
bag_body.GetReferences().AddReference(f"{{REPO}}/{rel_usd}")
_kw = "{mesh_kw}"
_tmeshes = []
for _ch in list(Usd.PrimRange(bag_body)):
    if _ch.IsA(UsdGeom.Mesh):
        _hit = (not _kw) or (_kw in _ch.GetName()) or (_kw in str(_ch.GetPath()))
        if _hit:
            _tmeshes.append(_ch)
        else:
            _ch.SetActive(False)
_pmat = UsdShade.Material.Define(st, "/World/test_bags/RigidPhysMat")
_pm = UsdPhysics.MaterialAPI.Apply(_pmat.GetPrim())
_pm.CreateStaticFrictionAttr(1.2)
_pm.CreateDynamicFrictionAttr(1.0)
_pm.CreateRestitutionAttr(0.0)
_pxm = PhysxSchema.PhysxMaterialAPI.Apply(_pmat.GetPrim())
_pxm.CreateFrictionCombineModeAttr("max")
for _ch in _tmeshes:
    UsdPhysics.CollisionAPI.Apply(_ch)
    UsdPhysics.MeshCollisionAPI.Apply(_ch).CreateApproximationAttr("convexHull")
    UsdShade.MaterialBindingAPI.Apply(_ch).Bind(_pmat, UsdShade.Tokens.strongerThanDescendants, "physics")
UsdPhysics.RigidBodyAPI.Apply(bag_body)
UsdPhysics.MassAPI.Apply(bag_body).CreateMassAttr(3.0)
_prb = PhysxSchema.PhysxRigidBodyAPI.Apply(bag_body)
_prb.CreateSolverPositionIterationCountAttr(24)
_prb.CreateSolverVelocityIterationCountAttr(8)
_prb.CreateLinearDampingAttr(0.8)
_prb.CreateAngularDampingAttr(2.5)
_skip_rigid_xform = False
"""
    code = f"""
import builtins, sys, numpy as np, omni.timeline, omni.usd
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
for _m in list(sys.modules):
    if _m.startswith("vision_pick"):
        del sys.modules[_m]
from vision_pick.config import VisionPickConfig
from vision_pick.debug_viz import hide_debug_markers

tl = omni.timeline.get_timeline_interface()
tl.stop()
old_s = getattr(builtins, "_vp_sensor", None)
if old_s is not None:
    try: old_s.close()
    except Exception: pass
    builtins._vp_sensor = None

st = omni.usd.get_context().get_stage()
hide_debug_markers()
if st.GetPrimAtPath("/World/test_bags"):
    st.RemovePrim("/World/test_bags")

REPO = "/home/rokey/echo_trash"
st.DefinePrim("/World/test_bags", "Xform")
bag_root = st.DefinePrim("/World/test_bags/active_bag", "Xform")
if "{physics_mode}" != "soft":
    bag_body = st.DefinePrim("/World/test_bags/active_bag/body", "Xform")
{body_code}

if not _skip_rigid_xform:
    def _wpts():
        arr = []
        for _m in _tmeshes:
            if not _m.IsActive(): continue
            _raw = UsdGeom.Mesh(_m).GetPointsAttr().Get()
            if not _raw: continue
            _pts = np.array(_raw, dtype=float)
            _M = np.array(UsdGeom.Xformable(_m).ComputeLocalToWorldTransform(0), dtype=float).T
            arr.append((_M @ np.hstack([_pts, np.ones((len(_pts), 1))]).T).T[:, :3])
        return np.vstack(arr)

    _pw0 = _wpts()
    _h0 = float((_pw0.max(0) - _pw0.min(0))[2])
    _norm_h = {repr(norm_h)}
    _scale = 1.0 if (_norm_h is None) else (float(_norm_h) / max(_h0, 1e-4))
    bxf = UsdGeom.Xformable(bag_root)
    b_t = bxf.AddTranslateOp()
    bxf.AddRotateZOp().Set({float(bag_yaw_deg):.2f})
    bxf.AddScaleOp().Set(Gf.Vec3f(_scale, _scale, _scale))
    _pw1 = _wpts()
    _c1 = (_pw1.min(0) + _pw1.max(0)) / 2.0
    b_t.Set(Gf.Vec3d({float(bag_x):.3f} - float(_c1[0]), 0.0 - float(_c1[1]), 0.005 - float(_pw1[:, 2].min())))
print("SPAWN_OK")
"""
    res = exec_remote(code, host=host, port=port, timeout=30.0)
    if res.get("traceback"):
        raise RuntimeError("\n".join(res["traceback"]))

    # Stop 완료 후 별도 틱에서 Play 시작 (같은 틱 Stop+Play 시 PhysX 미초기화 방지)
    time.sleep(0.35)
    exec_remote("import omni.timeline; omni.timeline.get_timeline_interface().play()", host=host, port=port, timeout=10.0)

    # physics_sim_view 준비 대기
    for _ in range(20):
        time.sleep(0.35)
        chk = exec_remote(
            "from isaacsim.core.simulation_manager import SimulationManager; print('PV:', SimulationManager.get_physics_sim_view() is not None)",
            host=host, port=port, timeout=10.0,
        )
        if "PV: True" in (chk.get("output") or ""):
            break

    # OBSERVE_REFINE 자세 이동 + 센서 초기화 + 디버그 마커 숨김 보장
    obs_code = """
import builtins, sys, numpy as np
from isaacsim.core.simulation_manager import SimulationManager
if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.config import VisionPickConfig
from vision_pick.sensor_interface import IsaacD455SensorInterface
from vision_pick.debug_viz import hide_debug_markers

hide_debug_markers()
cfg = VisionPickConfig()
v = SimulationManager.get_physics_sim_view().create_articulation_view(cfg.robot.base_link_path)
dofs = list(v.shared_metatype.dof_names)
ai = [dofs.index(j) for j in cfg.robot.arm_joints]
tg = v.get_dof_position_targets().reshape(1, -1).copy()
tg[0, ai] = np.radians(cfg.motion.observe_joints_deg)
v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))
builtins._vp_sensor = IsaacD455SensorInterface(cfg.camera, cfg.robot)
builtins._vp_sensor.initialize()
print("OBSERVE_READY")
"""
    res2 = exec_remote(obs_code, host=host, port=port, timeout=20.0)
    if res2.get("traceback"):
        raise RuntimeError("\n".join(res2["traceback"]))
    time.sleep(2.6)


def save_4panel_report(
    bag_name: str,
    cfg: VisionPickConfig,
    first_frame: SensorFrame,
    first_seg,
    fused,
    gt_pts_world: np.ndarray,
    out_path: Path,
) -> None:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts_w = transform_points(first_frame.T_world_cam_opt, first_seg.pts_opt)
    pts_b = transform_points(first_frame.T_base_cam_opt, first_seg.pts_opt)
    pts_w = pts_w[filter_out_robot_self_points(pts_b, cfg.robot)]
    pts_w = pts_w[pts_w[:, 2] >= (cfg.estimator.floor_z_m + cfg.estimator.floor_point_margin_m)]
    m1_overlay = make_alignment_overlay_image(first_frame.rgb_u8, first_frame.depth_m, first_frame.valid_mask)

    m2_vis = first_frame.rgb_u8.copy()
    removed = first_seg.raw_mask & (~first_seg.eroded_mask)
    m2_vis[removed] = (m2_vis[removed].astype(np.float32) * 0.35 + np.array([255, 50, 50]) * 0.65).astype(np.uint8)
    m2_vis[first_seg.valid_depth_mask] = (
        m2_vis[first_seg.valid_depth_mask].astype(np.float32) * 0.55 + np.array([40, 230, 80]) * 0.45
    ).astype(np.uint8)
    x1, y1, x2, y2 = first_seg.bbox_xyxy
    cv2.rectangle(m2_vis, (x1, y1), (x2, y2), (255, 220, 0), 2)

    T_opt_w = invert_se3(first_frame.T_world_cam_opt)
    yaw = fused.yaw_world_rad
    u_minor = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    p_c = fused.pos_world_m
    proj_pts = transform_points(T_opt_w, np.stack([p_c, p_c - u_minor * 0.165, p_c + u_minor * 0.165], axis=0))
    uv = (first_frame.K @ proj_pts.T).T
    uv = (uv[:, :2] / uv[:, 2:3]).astype(int)
    cv2.line(m2_vis, tuple(uv[1]), tuple(uv[2]), (0, 255, 255), 3)
    cv2.circle(m2_vis, tuple(uv[0]), 7, (255, 230, 0), -1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), dpi=120)
    fig.patch.set_facecolor("#181a1f")

    axes[0, 0].imshow(m1_overlay)
    axes[0, 0].set_title(f"M1 Alignment (Valid={first_frame.valid_ratio*100:.1f}%)", color="white", fontsize=11)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(m2_vis)
    axes[0, 1].set_title(f"M2 YOLO v6 (conf={first_seg.conf:.2f}, k={first_seg.erode_kernel_px}px)", color="white", fontsize=11)
    axes[0, 1].axis("off")

    ax = axes[1, 0]
    ax.set_facecolor("#22252c")
    step = max(1, len(pts_w) // 3000)
    sc = ax.scatter(pts_w[::step, 0], pts_w[::step, 1], c=pts_w[::step, 2], cmap="viridis", s=4, alpha=0.85)
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    u_major = np.array([-np.sin(yaw), np.cos(yaw)])
    u_min2 = np.array([np.cos(yaw), np.sin(yaw)])
    ax.arrow(p_c[0], p_c[1], u_min2[0] * 0.14, u_min2[1] * 0.14, head_width=0.015, color="#00ff88", lw=2.2)
    ax.arrow(p_c[0], p_c[1], u_major[0] * 0.18, u_major[1] * 0.18, head_width=0.015, color="#ffaa00", lw=1.8)
    for sgn in (-1.0, 1.0):
        pad_c = p_c[:2] + sgn * u_min2 * (cfg.estimator.max_gripper_open_m * 0.5)
        p1, p2 = pad_c - u_major * 0.045, pad_c + u_major * 0.045
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#00e5ff", lw=5, solid_capstyle="round")
    ax.scatter([p_c[0]], [p_c[1]], c="yellow", s=100, edgecolors="black", zorder=6)
    if len(gt_pts_world) > 0:
        gt_c = 0.5 * (gt_pts_world.min(axis=0) + gt_pts_world.max(axis=0))
        ax.scatter([gt_c[0]], [gt_c[1]], c="red", marker="x", s=100, lw=2.5, zorder=7)
    ax.set_aspect("equal", "box")
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.25)
    ax.set_title(
        f"M3 XY: Yaw={np.degrees(yaw):.1f}°, W={fused.width_minor_m*100:.1f}cm, Std={np.max(fused.std_pos_world_m)*100:.2f}cm",
        color="white", fontsize=11,
    )

    ax = axes[1, 1]
    ax.set_facecolor("#22252c")
    ax.scatter(pts_w[::step, 0], pts_w[::step, 2], c="#4fc3f7", s=3, alpha=0.55)
    cam_z = float(first_frame.T_world_cam_opt[2, 3])
    ax.axhline(fused.z_surface_m, color="#ffeb3b", ls="--", lw=1.8, label=f"z_surf={fused.z_surface_m:.3f}m")
    ax.axhline(p_c[2], color="#00ff88", ls="-", lw=2.2, label=f"z_grasp={p_c[2]:.3f}m")
    ax.axhline(cfg.estimator.floor_z_m + cfg.estimator.finger_floor_clearance_m, color="#ff5252", ls=":", lw=1.6, label="floor clamp")
    ax.axhline(cam_z - cfg.camera.min_depth_m, color="#ff9800", ls="-.", lw=1.5, label="Min-Z cutoff")
    ax.scatter([p_c[0]], [p_c[2]], c="yellow", s=100, edgecolors="black", zorder=6)
    ax.set_ylim(-0.02, max(0.55, cam_z - cfg.camera.min_depth_m + 0.08))
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, facecolor="#181a1f", labelcolor="white")
    ax.set_title("M3 XZ Profile", color="white", fontsize=11)

    fig.suptitle(f"[{bag_name}] Est TCP=[{p_c[0]:.3f}, {p_c[1]:.3f}, {p_c[2]:.3f}]m | Stable={fused.is_stable}", color="white", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), facecolor=fig.get_facecolor())
    plt.close(fig)


def eval_one_bag(host: str, port: int, bag_name: str, cfg: VisionPickConfig, perceptor: YoloSegPerceptor, out_dir: Path) -> Dict:
    spawn_bag_and_observe(host, port, bag_name, bag_x=0.72, bag_yaw_deg=25.0)

    estimates = []
    first_frame = None
    first_seg = None
    gt_pts_world = None
    T_wb_last, T_wa_last = None, None

    for _ in range(cfg.estimator.num_frames):
        grab_code = """
import builtins, sys, json, base64, zlib, numpy as np, omni.usd
from pxr import Usd, UsdGeom
from isaacsim.core.simulation_manager import SimulationManager

if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.config import VisionPickConfig
from vision_pick.debug_viz import hide_debug_markers
from vision_pick.transforms import physx_pose7_xyzw_to_mat

hide_debug_markers()
cfg = VisionPickConfig()
sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view(cfg.robot.base_link_path)
lnks = list(v.shared_metatype.link_names)
Tl = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
T_world_arm = physx_pose7_xyzw_to_mat(Tl[lnks.index(cfg.robot.arm_base_link_name)])
frame = builtins._vp_sensor.capture(v)

st = omni.usd.get_context().get_stage()
bag_body = st.GetPrimAtPath("/World/test_bags/active_bag/body")
bv = sv.create_rigid_body_view("/World/test_bags/active_bag/body")
btf = bv.get_transforms().reshape(-1).astype(float)
T_cur = physx_pose7_xyzw_to_mat(btf)
T0 = np.array(UsdGeom.Xformable(bag_body).ComputeLocalToWorldTransform(0), dtype=float).T
U_s, _, Vt_s = np.linalg.svd(T0[:3, :3])
R_pure = U_s @ Vt_s
if np.linalg.det(R_pure) < 0:
    U_s[:, -1] *= -1.0
    R_pure = U_s @ Vt_s
T0_pure = np.eye(4, dtype=float)
T0_pure[:3, :3] = R_pure
T0_pure[:3, 3] = T0[:3, 3]
T0_inv = np.linalg.inv(T0_pure)
gt_arr = []
for p in Usd.PrimRange(bag_body):
    if p.IsA(UsdGeom.Mesh) and p.IsActive():
        raw = UsdGeom.Mesh(p).GetPointsAttr().Get()
        if raw:
            pts = np.array(raw, dtype=float)
            M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), dtype=float).T
            pl = (T0_inv @ M @ np.hstack([pts, np.ones((len(pts), 1))]).T).T[:, :3]
            gt_arr.append((T_cur @ np.hstack([pl, np.ones((len(pl), 1))]).T).T[:, :3])
gt_pts = np.vstack(gt_arr).astype(np.float32)

payload = {
    "rgb_shape": list(frame.rgb_u8.shape),
    "K": frame.K.tolist(),
    "T_world_cam_opt": frame.T_world_cam_opt.tolist(),
    "T_base_cam_opt": frame.T_base_cam_opt.tolist(),
    "T_world_base": frame.T_world_base.tolist(),
    "T_world_arm": T_world_arm.tolist(),
    "timestamp_s": frame.timestamp_s,
    "rgb_b64": base64.b64encode(zlib.compress(frame.rgb_u8.tobytes(), 6)).decode("ascii"),
    "depth_b64": base64.b64encode(zlib.compress(frame.depth_m.tobytes(), 6)).decode("ascii"),
    "gt_pts_shape": list(gt_pts.shape),
    "gt_pts_b64": base64.b64encode(zlib.compress(gt_pts.tobytes(), 6)).decode("ascii"),
}
print("MB_JSON:" + json.dumps(payload))
"""
        r = exec_remote(grab_code, host=host, port=port, timeout=20.0)
        if r.get("traceback"):
            raise RuntimeError("\n".join(r["traceback"]))
        line = [l for l in r.get("output", "").splitlines() if l.startswith("MB_JSON:")][-1]
        d = json.loads(line[len("MB_JSON:"):])

        H, W, _ = d["rgb_shape"]
        rgb_u8 = np.frombuffer(zlib.decompress(base64.b64decode(d["rgb_b64"])), dtype=np.uint8).reshape(H, W, 3)
        depth_m = np.frombuffer(zlib.decompress(base64.b64decode(d["depth_b64"])), dtype=np.float32).reshape(H, W)
        _, valid_mask, valid_ratio = filter_valid_depth(depth_m, cfg.camera.min_depth_m, cfg.camera.max_depth_m)
        frame = SensorFrame(
            rgb_u8=rgb_u8, depth_m=depth_m, valid_mask=valid_mask, valid_ratio=valid_ratio,
            K=np.array(d["K"], dtype=np.float64),
            T_world_cam_opt=np.array(d["T_world_cam_opt"], dtype=np.float64),
            T_base_cam_opt=np.array(d["T_base_cam_opt"], dtype=np.float64),
            T_world_base=np.array(d["T_world_base"], dtype=np.float64),
            timestamp_s=float(d["timestamp_s"]),
        )
        T_wa = np.array(d["T_world_arm"], dtype=np.float64)
        T_wb_last, T_wa_last = frame.T_world_base, T_wa
        if gt_pts_world is None:
            gt_pts_world = np.frombuffer(
                zlib.decompress(base64.b64decode(d["gt_pts_b64"])), dtype=np.float32
            ).reshape(d["gt_pts_shape"]).astype(np.float64)

        seg = perceptor.detect(frame)
        if seg is None:
            continue
        est = estimate_grasp_single_frame(frame, seg, T_wa, cfg.estimator, robot_cfg=cfg.robot)
        if est is None:
            continue
        estimates.append(est)
        if first_frame is None:
            first_frame, first_seg = frame, seg

    if not estimates:
        return {"bag": bag_name, "ok": False, "reason": "YOLO/M3 failed"}

    fused = fuse_multiframe_estimates(estimates, T_wb_last, T_wa_last, cfg.estimator)
    assert fused is not None

    # 캡처 완료 후에만 뷰포트 3D 디버그 마커 표시 (YOLO/카메라 무간섭!)
    show_code = f"""
import sys, numpy as np
if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.debug_viz import show_grasp_debug_markers
show_grasp_debug_markers(
    pos_world_m=np.array({fused.pos_world_m.tolist()}),
    R_world_housing=np.array({fused.T_world_tcp[:3, :3].tolist()}),
    pre_grasp_offset_z_m={cfg.motion.pre_grasp_offset_z_m},
    gripper_open_m={cfg.estimator.max_gripper_open_m},
)
print("SHOW_OK")
"""
    exec_remote(show_code, host=host, port=port, timeout=15.0)

    # GT 복셀 균일 비교
    vox = np.floor(gt_pts_world / 0.01).astype(np.int64)
    _, uidx = np.unique(vox, axis=0, return_index=True)
    gt_u = gt_pts_world[np.sort(uidx)]
    gt_c = 0.5 * (gt_u.min(axis=0) + gt_u.max(axis=0))
    gt_yaw, gt_w, _ = compute_world_xy_pca(gt_u)
    err_xy_cm = float(np.linalg.norm(fused.pos_world_m[:2] - gt_c[:2]) * 100.0)
    err_yaw_deg = float(abs(np.degrees(normalize_pi_yaw(fused.yaw_world_rad - gt_yaw))))
    std_cm = float(np.max(fused.std_pos_world_m) * 100.0)

    rep_path = out_dir / f"report_{bag_name}.png"
    save_4panel_report(bag_name, cfg, first_frame, first_seg, fused, gt_pts_world, rep_path)
    return {
        "bag": bag_name,
        "ok": True,
        "conf": round(first_seg.conf, 3),
        "n_pts": len(first_seg.pts_opt),
        "depth_min_m": round(first_seg.depth_min_m, 3),
        "width_cm": round(fused.width_minor_m * 100.0, 1),
        "fits_2fgp20": fused.width_minor_m <= cfg.estimator.max_gripper_open_m,
        "err_xy_cm": round(err_xy_cm, 2),
        "err_yaw_deg": round(err_yaw_deg, 1),
        "std_cm": round(std_cm, 3),
        "stable": fused.is_stable,
        "report": str(rep_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="표준 봉투 5종 M1+M2+M3 다중 모델 검증 & 시각화")
    ap.add_argument("--host", default="10.10.0.2")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--bag", default="all", choices=["all"] + list(BAGS.keys()))
    ap.add_argument("--model", default="v6", help="YOLO 모델 버전 (v6, v2 또는 .pt 파일 경로)")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "captures/vision_pick"))
    args = ap.parse_args()

    from dataclasses import replace
    model_map = {
        "v6": str(REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v6.pt"),
        "v2": str(REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v2.pt"),
    }
    model_path = model_map.get(args.model, args.model)
    model_tag = args.model if args.model in model_map else Path(model_path).stem

    base_cfg = VisionPickConfig()
    cfg = replace(base_cfg, perception=replace(base_cfg.perception, yolo_model_path=model_path))
    sync_vision_pick_to_msi(args.host, args.port)
    setup_base_scene(args.host, args.port)

    perceptor = YoloSegPerceptor(cfg.perception)
    perceptor.load()

    targets: List[str] = ["trashbag_00", "trashbag_01", "trashbag_02", "trashbag_03", "trashbag_04"] if args.bag == "all" else [args.bag]
    logger = ExperimentLogger(tag=f"multibag_{model_tag}_{args.bag}", base_dir=args.out_dir)
    out_dir = logger.run_dir

    print(f"\n=== 표준 봉투 모델별 M1+M2+M3 검증 시작 (YOLO={model_tag}, run={logger.run_id}) ===")
    results = []
    for b in targets:
        r = eval_one_bag(args.host, args.port, b, cfg, perceptor, out_dir)
        results.append(r)
        if r["ok"]:
            print(
                f"  [{b:11s}] conf={r['conf']:.2f} | depth_min={r['depth_min_m']:.3f}m | "
                f"W={r['width_cm']:4.1f}cm(fits={r['fits_2fgp20']}) | XY_err={r['err_xy_cm']:4.2f}cm | "
                f"Yaw_err={r['err_yaw_deg']:4.1f}° | std={r['std_cm']:.3f}cm | -> {r['report']}"
            )
        else:
            print(f"  [{b:11s}] FAIL: {r['reason']}")
    sp = logger.save_summary(results, cfg=cfg, extra_meta={"model": model_tag, "model_path": model_path})
    print(f"\n[아카이브 저장 완료] {sp} (누적: {logger.runs_dir / 'history.csv'})")


if __name__ == "__main__":
    main()
