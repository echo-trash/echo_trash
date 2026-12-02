#!/usr/bin/env python3
"""M2(perception_yolo) + M3(grasp_pose_estimator) Isaac Sim 실측 검증 테스트.

통과 기준 (파지_알고리즘_포함.md Phase 1 - M2 & M3):
- M2: 침식 전/후 마스크 비교 이미지 저장, 추출 3D 포인트 깊이가 > 0.52m이고 바닥보다 물체 높이만큼 짧음
- M3: 씬 내 GT 물체 Prim 포즈 대비 위치 오차 < 2cm, 단축 Yaw 오차 < 10°, 다중프레임(N=5) 표준편차 < 1.5cm,
      Isaac Sim 뷰포트에 추정 6-DoF 파지 좌표축(Debug Axis + Sphere) 렌더링 검증

실행:
    python3 src/part3_perception/vision_pick/tests/test_m2_m3_isaac.py --host 10.10.0.2 --port 8226
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import zlib
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402
from src.part3_perception.vision_pick.config import VisionPickConfig  # noqa: E402
from src.part3_perception.vision_pick.grasp_pose_estimator import (  # noqa: E402
    compute_world_xy_pca,
    estimate_grasp_single_frame,
    fuse_multiframe_estimates,
    normalize_pi_yaw,
)
from src.part3_perception.vision_pick.perception_yolo import (  # noqa: E402
    YoloSegPerceptor,
    save_mask_comparison_image,
)
from src.part3_perception.vision_pick.sensor_interface import (  # noqa: E402
    SensorFrame,
    filter_valid_depth,
)
from src.part3_perception.vision_pick.tests.test_m1_sensor_isaac import sync_vision_pick_to_msi  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="M2 + M3 Isaac Sim 실측 단위 테스트")
    ap.add_argument("--host", default="10.10.0.2")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--bag-x", type=float, default=0.72)
    ap.add_argument("--bag-y", type=float, default=0.0)
    ap.add_argument("--bag-yaw-deg", type=float, default=25.0)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "captures/vision_pick"))
    args = ap.parse_args()

    cfg = VisionPickConfig()
    print("[M2/M3 Test] 1/4 Syncing vision_pick package to MSI...")
    sync_vision_pick_to_msi(args.host, args.port)

    # 1) 테스트 씬 세팅 + Bag02 배치 + OBSERVE_REFINE 자세 이동
    setup_code = f"""
import builtins, carb, numpy as np, omni.timeline, omni.usd
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

carb.settings.get_settings().set("/app/omni.graph.scriptnode/opt_in", True)
tl = omni.timeline.get_timeline_interface()
tl.stop()
for _k in ("_pick_sub", "_avoid_sub", "_fold_sub", "_drive_sub", "_ap_tl_sub", "_ap_upd_sub"):
    _s = getattr(builtins, _k, None)
    if _s is not None:
        try: _s.unsubscribe()
        except Exception: pass
        setattr(builtins, _k, None)

ctx = omni.usd.get_context()
ctx.new_stage()
st = ctx.get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)

ps = UsdPhysics.Scene.Define(st, "/physicsScene")
ps.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
ps.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim()).CreateTimeStepsPerSecondAttr(60)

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
arm_prim.GetReferences().AddReference(f"{{REPO}}/assets/robot/mobile_manipulator/mobile_manipulator_m0609c_jhk.usd")
axf = UsdGeom.Xformable(arm_prim)
axf.ClearXformOpOrder()
axf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
axf.AddRotateZOp().Set(0.0)

for _hn in ("FrontCamRenderProduct", "FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo",
            "LidarRenderProduct", "LidarScan", "LidarScanAssembler"):
    _hp = st.GetPrimAtPath(f"/World/arm_amr/ROS_Sensors/{{_hn}}")
    if _hp.IsValid():
        _hp.SetActive(False)

st.DefinePrim("/World/test_bags", "Xform")
bag_root = st.DefinePrim("/World/test_bags/bag02", "Xform")
bag_body = st.DefinePrim("/World/test_bags/bag02/body", "Xform")
bag_body.GetReferences().AddReference(f"{{REPO}}/assets/props/trash_bags_pack/scene.usd")
_tmeshes = []
for _ch in list(Usd.PrimRange(bag_body)):
    if _ch.IsA(UsdGeom.Mesh):
        if "Bag02" in _ch.GetName() or "Bag02" in str(_ch.GetPath()):
            _tmeshes.append(_ch)
        else:
            _ch.SetActive(False)
for _ch in _tmeshes:
    UsdPhysics.CollisionAPI.Apply(_ch)
    UsdPhysics.MeshCollisionAPI.Apply(_ch).CreateApproximationAttr("convexHull")
UsdPhysics.RigidBodyAPI.Apply(bag_body)
UsdPhysics.MassAPI.Apply(bag_body).CreateMassAttr(3.0)

def _wpts():
    arr = []
    for _m in _tmeshes:
        _pts = np.array(UsdGeom.Mesh(_m).GetPointsAttr().Get(), dtype=float)
        _M = np.array(UsdGeom.Xformable(_m).ComputeLocalToWorldTransform(0), dtype=float).T
        arr.append((_M @ np.hstack([_pts, np.ones((len(_pts), 1))]).T).T[:, :3])
    return np.vstack(arr)

_pw0 = _wpts()
_scale = 0.34 / max(float((_pw0.max(0) - _pw0.min(0))[2]), 1e-4)
bxf = UsdGeom.Xformable(bag_root)
b_t = bxf.AddTranslateOp()
bxf.AddRotateZOp().Set({float(args.bag_yaw_deg):.2f})
bxf.AddScaleOp().Set(Gf.Vec3f(_scale, _scale, _scale))
_pw1 = _wpts()
_c1 = (_pw1.min(0) + _pw1.max(0)) / 2.0
b_t.Set(Gf.Vec3d({float(args.bag_x):.3f} - float(_c1[0]), {float(args.bag_y):.3f} - float(_c1[1]), 0.005 - float(_pw1[:, 2].min())))

set_camera_view(eye=[1.6, -1.6, 1.2], target=[0.4, 0.0, 0.3])
tl.play()
print("M23_SCENE_OK")
"""
    print("[M2/M3 Test] 2/4 Setting up scene & moving arm to OBSERVE_REFINE pose (z≈0.90m)...")
    res1 = exec_remote(setup_code, host=args.host, port=args.port, timeout=45.0)
    if res1.get("traceback"):
        raise RuntimeError("\n".join(res1["traceback"]))
    time.sleep(0.8)

    # OBSERVE_REFINE 자세 명령 + Replicator 1회 초기화
    move_code = """
import builtins, sys, numpy as np
from isaacsim.core.simulation_manager import SimulationManager
if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
for _m in list(sys.modules):
    if _m.startswith("vision_pick"):
        del sys.modules[_m]
from vision_pick.config import VisionPickConfig
from vision_pick.sensor_interface import IsaacD455SensorInterface
cfg = VisionPickConfig()
v = SimulationManager.get_physics_sim_view().create_articulation_view(cfg.robot.base_link_path)
dofs = list(v.shared_metatype.dof_names)
ai = [dofs.index(j) for j in cfg.robot.arm_joints]
tg = v.get_dof_position_targets().reshape(1, -1).copy()
tg[0, ai] = np.radians(cfg.motion.observe_joints_deg)
v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))
old_s = getattr(builtins, "_vp_sensor", None)
if old_s is not None:
    try: old_s.close()
    except Exception: pass
builtins._vp_sensor = IsaacD455SensorInterface(cfg.camera, cfg.robot)
builtins._vp_sensor.initialize()
print("MOVING")
"""
    res2 = exec_remote(move_code, host=args.host, port=args.port, timeout=20.0)
    if res2.get("traceback"):
        raise RuntimeError("\n".join(res2["traceback"]))
    time.sleep(2.2)

    # 2) N=5 연속 프레임 취득 + GT 메쉬 정점 월드 좌표 취득
    print(f"[M2/M3 Test] 3/4 Capturing N={cfg.estimator.num_frames} frames & running local YOLO-Seg (v6) + M3 PCA...")
    perceptor = YoloSegPerceptor(cfg.perception)
    perceptor.load()

    estimates = []
    first_frame = None
    first_seg = None
    gt_pts_world = None
    T_world_base_last = None
    T_world_arm_last = None

    for k in range(cfg.estimator.num_frames):
        grab_code = """
import builtins, sys, json, base64, zlib, numpy as np, omni.usd
from pxr import Usd, UsdGeom
from isaacsim.core.simulation_manager import SimulationManager

if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.config import VisionPickConfig
from vision_pick.sensor_interface import IsaacD455SensorInterface
from vision_pick.transforms import physx_pose7_xyzw_to_mat

cfg = VisionPickConfig()
sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view(cfg.robot.base_link_path)
lnks = list(v.shared_metatype.link_names)
Tl = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
T_world_arm = physx_pose7_xyzw_to_mat(Tl[lnks.index(cfg.robot.arm_base_link_name)])

sensor = builtins._vp_sensor
frame = sensor.capture(v)

# GT 메쉬 월드 정점 (PhysX 실시간 강체 포즈 반영)
st = omni.usd.get_context().get_stage()
bag_body = st.GetPrimAtPath("/World/test_bags/bag02/body")
bv = sv.create_rigid_body_view("/World/test_bags/bag02/body")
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
print("M23_JSON:" + json.dumps(payload))
"""
        r = exec_remote(grab_code, host=args.host, port=args.port, timeout=20.0)
        if r.get("traceback"):
            raise RuntimeError("\n".join(r["traceback"]))
        line = [l for l in r.get("output", "").splitlines() if l.startswith("M23_JSON:")][-1]
        d = json.loads(line[len("M23_JSON:"):])

        H, W, _ = d["rgb_shape"]
        rgb_u8 = np.frombuffer(zlib.decompress(base64.b64decode(d["rgb_b64"])), dtype=np.uint8).reshape(H, W, 3)
        depth_m = np.frombuffer(zlib.decompress(base64.b64decode(d["depth_b64"])), dtype=np.float32).reshape(H, W)
        _, valid_mask, valid_ratio = filter_valid_depth(depth_m, cfg.camera.min_depth_m, cfg.camera.max_depth_m)

        frame = SensorFrame(
            rgb_u8=rgb_u8,
            depth_m=depth_m,
            valid_mask=valid_mask,
            valid_ratio=valid_ratio,
            K=np.array(d["K"], dtype=np.float64),
            T_world_cam_opt=np.array(d["T_world_cam_opt"], dtype=np.float64),
            T_base_cam_opt=np.array(d["T_base_cam_opt"], dtype=np.float64),
            T_world_base=np.array(d["T_world_base"], dtype=np.float64),
            timestamp_s=float(d["timestamp_s"]),
        )
        T_world_arm = np.array(d["T_world_arm"], dtype=np.float64)
        T_world_base_last = frame.T_world_base
        T_world_arm_last = T_world_arm
        if gt_pts_world is None:
            gt_pts_world = np.frombuffer(
                zlib.decompress(base64.b64decode(d["gt_pts_b64"])), dtype=np.float32
            ).reshape(d["gt_pts_shape"]).astype(np.float64)

        seg = perceptor.detect(frame)
        if seg is None:
            print(f"  [frame {k+1}] YOLO 검출 실패")
            continue
        est = estimate_grasp_single_frame(frame, seg, T_world_arm, cfg.estimator)
        if est is None:
            print(f"  [frame {k+1}] M3 추정 실패")
            continue
        estimates.append(est)
        if first_frame is None:
            first_frame, first_seg = frame, seg
        time.sleep(0.1)

    if not estimates:
        raise RuntimeError("유효한 M2/M3 추정 결과가 0개입니다.")

    fused = fuse_multiframe_estimates(estimates, T_world_base_last, T_world_arm_last, cfg.estimator)
    assert fused is not None

    # GT 기준 계산: 정점 밀집 편향(매듭 부분 고밀도)을 제거하기 위해 1cm 균일 복셀 + PhysX 실시간 포즈 기준
    vox_idx = np.floor(gt_pts_world / 0.01).astype(np.int64)
    _, u_idx = np.unique(vox_idx, axis=0, return_index=True)
    gt_uniform = gt_pts_world[np.sort(u_idx)]
    gt_bbox_center = 0.5 * (gt_uniform.min(axis=0) + gt_uniform.max(axis=0))
    gt_z_top = float(np.percentile(gt_uniform[:, 2], cfg.estimator.z_surface_percentile))
    gt_z_grasp = max(gt_z_top - cfg.estimator.d_insert_m, cfg.estimator.floor_z_m + cfg.estimator.finger_floor_clearance_m)
    gt_pos = np.array([gt_bbox_center[0], gt_bbox_center[1], gt_z_grasp], dtype=np.float64)
    gt_yaw, gt_w, gt_l = compute_world_xy_pca(gt_uniform)

    err_xy_cm = float(np.linalg.norm(fused.pos_world_m[:2] - gt_pos[:2]) * 100.0)
    err_3d_cm = float(np.linalg.norm(fused.pos_world_m - gt_pos) * 100.0)
    err_yaw_deg = float(abs(np.degrees(normalize_pi_yaw(fused.yaw_world_rad - gt_yaw))))
    std_max_cm = float(np.max(fused.std_pos_world_m) * 100.0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_path = out_dir / "m2_mask_comparison.png"
    save_mask_comparison_image(first_frame.rgb_u8, first_seg, comp_path)

    # 3) Isaac Sim 뷰포트에 추정 6-DoF 파지 좌표축(Debug Axis + Sphere) 렌더링
    print("[M2/M3 Test] 4/4 Rendering estimated 6-DoF grasp Debug Axis in Isaac Sim viewport...")
    p_w = fused.pos_world_m.tolist()
    R_w = fused.T_world_tcp[:3, :3]
    x_dir = R_w[:, 0].tolist()
    y_dir = R_w[:, 1].tolist()
    z_dir = R_w[:, 2].tolist()
    viz_code = f"""
import omni.usd, numpy as np
from pxr import Gf, UsdGeom
st = omni.usd.get_context().get_stage()
root = "/World/DebugGraspPose"
if st.GetPrimAtPath(root):
    st.RemovePrim(root)
st.DefinePrim(root, "Xform")
p = np.array({p_w}, dtype=float)
sp = UsdGeom.Sphere.Define(st, root + "/center")
sp.CreateRadiusAttr(0.022)
sp.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.9, 0.0)])
UsdGeom.XformCommonAPI(sp.GetPrim()).SetTranslate(Gf.Vec3d(*p.tolist()))

for name, dvec, col in [
    ("axis_x_approach", np.array({x_dir}), (1.0, 0.1, 0.1)),
    ("axis_y_jaw_close", np.array({y_dir}), (0.1, 1.0, 0.1)),
    ("axis_z_normal", np.array({z_dir}), (0.1, 0.4, 1.0)),
]:
    c = UsdGeom.Cylinder.Define(st, root + "/" + name)
    c.CreateRadiusAttr(0.006)
    c.CreateHeightAttr(0.16)
    c.CreateDisplayColorAttr([Gf.Vec3f(*col)])
    d = dvec / np.linalg.norm(dvec)
    mid = p + d * 0.08
    q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*d.tolist())).GetQuat()
    xf = UsdGeom.Xformable(c.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*mid.tolist()))
    xf.AddOrientOp().Set(Gf.Quatf(float(q.GetReal()), *[float(x) for x in q.GetImaginary()]))
print("VIZ_OK")
"""
    exec_remote(viz_code, host=args.host, port=args.port, timeout=15.0)

    cam_z = float(first_frame.T_world_cam_opt[2, 3])
    print("\n=== M2 (perception_yolo) & M3 (grasp_pose_estimator) 실측 결과 ===")
    print(f"  카메라 높이: {cam_z:.3f} m (권장 0.60~0.90m, 봉투 꼭대기까지 ~{cam_z - gt_z_top:.3f} m)")
    print(f"  [M2] YOLO conf={first_seg.conf:.3f}, 침식 커널={first_seg.erode_kernel_px}px (폴백={first_seg.used_fallback}), 유효 점={len(first_seg.pts_opt)}")
    print(f"  [M2] 추출 깊이: min={first_seg.depth_min_m:.3f}m (>0.52m), p25={first_seg.depth_p25_m:.3f}m, median={first_seg.depth_median_m:.3f}m (바닥={cam_z:.3f}m)")
    print(f"  [M3] 다중 프레임 융합: {len(estimates)}/{cfg.estimator.num_frames} 프레임, std_max={std_max_cm:.3f} cm (is_stable={fused.is_stable})")
    print(f"  [M3] GT  파지점: pos={np.round(gt_pos, 4).tolist()} m, yaw={np.degrees(gt_yaw):.1f}° (폭={gt_w:.3f}m)")
    print(f"  [M3] 추정 파지점: pos={np.round(fused.pos_world_m, 4).tolist()} m, yaw={np.degrees(fused.yaw_world_rad):.1f}° (폭={fused.width_minor_m:.3f}m)")
    print(f"  [M3] 오차: XY={err_xy_cm:.2f} cm, 3D={err_3d_cm:.2f} cm (목표 <2cm), Yaw={err_yaw_deg:.2f}° (목표 <10°)")
    print(f"  저장된 M2 마스크 비교 이미지: {comp_path}")


if __name__ == "__main__":
    main()
