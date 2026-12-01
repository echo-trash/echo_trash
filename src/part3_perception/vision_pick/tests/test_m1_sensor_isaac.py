#!/usr/bin/env python3
"""M1(sensor_interface) Isaac Sim 실측 단위 테스트.

통과 기준 (파지.md Phase 1 - M1):
1. D455 RGB(640x480) 및 Aligned Depth(640x480) 프레임 정상 수신
2. 유효 깊이 비율(%) 및 min/median/max 깊이 출력 (D455 Min-Z 0.52m 이상 필터링 확인)
3. RGB 엣지(초록) + Depth 엣지(빨강) 오버레이 이미지 저장으로 정합 오차 육안 검증

실행:
    python3 src/part3_perception/vision_pick/tests/test_m1_sensor_isaac.py --host 10.10.0.2 --port 8226
"""

from __future__ import annotations

import argparse
import base64
import http.server
import json
import socket
import sys
import threading
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402
from src.part3_perception.vision_pick.sensor_interface import (  # noqa: E402
    filter_valid_depth,
    make_alignment_overlay_image,
)


def sync_vision_pick_to_msi(host: str, port: int) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect((host, port))
    my_ip = s.getsockname()[0]
    s.close()

    class _Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(REPO_ROOT), **kw)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer((my_ip, 0), _Handler)
    http_port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    pkg = "src/part3_perception/vision_pick"
    files = [
        (f"{pkg}/__init__.py", "/tmp/vision_pick_pkg/vision_pick/__init__.py"),
        (f"{pkg}/config.py", "/tmp/vision_pick_pkg/vision_pick/config.py"),
        (f"{pkg}/transforms.py", "/tmp/vision_pick_pkg/vision_pick/transforms.py"),
        (f"{pkg}/sensor_interface.py", "/tmp/vision_pick_pkg/vision_pick/sensor_interface.py"),
        (f"{pkg}/perception_yolo.py", "/tmp/vision_pick_pkg/vision_pick/perception_yolo.py"),
        (f"{pkg}/grasp_pose_estimator.py", "/tmp/vision_pick_pkg/vision_pick/grasp_pose_estimator.py"),
        (f"{pkg}/kinematics_ik.py", "/tmp/vision_pick_pkg/vision_pick/kinematics_ik.py"),
        (f"{pkg}/base_positioning.py", "/tmp/vision_pick_pkg/vision_pick/base_positioning.py"),
        (f"{pkg}/motion_controller.py", "/tmp/vision_pick_pkg/vision_pick/motion_controller.py"),
        (f"{pkg}/debug_viz.py", "/tmp/vision_pick_pkg/vision_pick/debug_viz.py"),
        (
            "assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd",
            "/home/rokey/echo_trash/assets/robot/mobile_manipulator/mobile_manipulator_m0609c_jhk.usd",
        ),
    ]
    code = f"""
import importlib, os, shutil, urllib.request
shutil.rmtree("/tmp/vision_pick_pkg/vision_pick/__pycache__", ignore_errors=True)
os.makedirs("/tmp/vision_pick_pkg/vision_pick", exist_ok=True)
for src, dst in {files!r}:
    urllib.request.urlretrieve(f"http://{my_ip}:{http_port}/" + src, dst)
importlib.invalidate_caches()
print("SYNC_M1_OK")
"""
    res = exec_remote(code, host=host, port=port, timeout=30.0)
    srv.shutdown()
    if res.get("traceback"):
        raise RuntimeError("\n".join(res["traceback"]))


def main() -> None:
    ap = argparse.ArgumentParser(description="M1 sensor_interface Isaac Sim 단위 테스트")
    ap.add_argument("--host", default="10.10.0.2")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "captures/vision_pick"))
    args = ap.parse_args()

    print("[M1 Test] 1/3 Syncing vision_pick package + latest Arm AMR USD to MSI...")
    sync_vision_pick_to_msi(args.host, args.port)

    # 1) 개방형 무광 회색 바닥 + 최신 Arm AMR(z=0.62m) + Bag02(x=0.78m) 세팅 & OBSERVE_REFINE 정지 자세
    setup_code = """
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
dome = UsdLux.DomeLight.Define(st, "/World/DomeLight")
dome.CreateIntensityAttr(560.0)
dome.CreateColorAttr(Gf.Vec3f(0.96, 0.97, 1.0))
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

# 표준 봉투 trashbag_02 (Bag02) x=0.78m 배치 (비대상 메쉬 SetActive(False))
st.DefinePrim("/World/test_bags", "Xform")
bag_root = st.DefinePrim("/World/test_bags/bag02", "Xform")
bag_body = st.DefinePrim("/World/test_bags/bag02/body", "Xform")
bag_body.GetReferences().AddReference(f"{REPO}/assets/props/trash_bags_pack/scene.usd")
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
bxf.AddScaleOp().Set(Gf.Vec3f(_scale, _scale, _scale))
_pw1 = _wpts()
_c1 = (_pw1.min(0) + _pw1.max(0)) / 2.0
b_t.Set(Gf.Vec3d(0.78 - float(_c1[0]), 0.0 - float(_c1[1]), 0.005 - float(_pw1[:, 2].min())))

set_camera_view(eye=[1.6, -1.6, 1.2], target=[0.4, 0.0, 0.3])
tl.play()
print("M1_SCENE_OK")
"""
    print("[M1 Test] 2/3 Setting up test scene & moving arm to OBSERVE_REFINE pose...")
    res1 = exec_remote(setup_code, host=args.host, port=args.port, timeout=45.0)
    if res1.get("traceback"):
        raise RuntimeError("\n".join(res1["traceback"]))

    import time
    time.sleep(0.8)

    # 2) 팔을 OBSERVE_REFINE 자세로 이동 -> 정지 안정화 -> M1 capture 실행
    capture_code = """
import sys, time, json, base64, zlib, numpy as np
import omni.kit.app
from isaacsim.core.simulation_manager import SimulationManager

if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
for _m in list(sys.modules):
    if _m.startswith("vision_pick"):
        del sys.modules[_m]

from vision_pick.config import VisionPickConfig
from vision_pick.sensor_interface import IsaacD455SensorInterface

cfg = VisionPickConfig()
sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view(cfg.robot.base_link_path)
dofs = list(v.shared_metatype.dof_names)
ai = [dofs.index(j) for j in cfg.robot.arm_joints]

# OBSERVE_REFINE 자세 설정 (바닥 봉투를 0.65~0.85m 거리에서 내려다봄)
q_obs = np.radians(cfg.motion.observe_joints_deg)
tg = v.get_dof_position_targets().reshape(1, -1).copy()
tg[0, ai] = q_obs
v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))

sensor = IsaacD455SensorInterface(cfg.camera, cfg.robot)
sensor.initialize()
print("M1_MOVING_TO_OBSERVE")
"""
    res2 = exec_remote(capture_code, host=args.host, port=args.port, timeout=20.0)
    if res2.get("traceback"):
        raise RuntimeError("\n".join(res2["traceback"]))

    # 팔 이동 및 Stop-and-Capture 정지 안정화 대기 (stationary=True 확인)
    for _ in range(20):
        time.sleep(0.35)
        chk = exec_remote(
            """
import sys
from isaacsim.core.simulation_manager import SimulationManager
if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.config import VisionPickConfig
from vision_pick.sensor_interface import IsaacD455SensorInterface
cfg = VisionPickConfig()
v = SimulationManager.get_physics_sim_view().create_articulation_view(cfg.robot.base_link_path)
ok, jv, bv = IsaacD455SensorInterface(cfg.camera, cfg.robot).is_robot_stationary(v)
print(f"STAT:{int(ok)}:{jv:.4f}:{bv:.4f}")
""",
            host=args.host,
            port=args.port,
            timeout=10.0,
        )
        out_c = (chk.get("output") or "").strip()
        if "STAT:1:" in out_c:
            time.sleep(0.35)  # stop_settle_s 추가 안정화
            break

    grab_code = """
import sys, json, base64, zlib, numpy as np
from isaacsim.core.simulation_manager import SimulationManager

if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.config import VisionPickConfig
from vision_pick.sensor_interface import IsaacD455SensorInterface

cfg = VisionPickConfig()
sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view(cfg.robot.base_link_path)

sensor = IsaacD455SensorInterface(cfg.camera, cfg.robot)
sensor.initialize()
ok_stat, jvel, bvel = sensor.is_robot_stationary(v)
frame = sensor.capture(v)
sensor.close()

vals = frame.depth_m[frame.valid_mask]
payload = {
    "stationary": ok_stat,
    "max_joint_vel_rad_s": round(jvel, 5),
    "base_speed": round(bvel, 5),
    "rgb_shape": list(frame.rgb_u8.shape),
    "depth_shape": list(frame.depth_m.shape),
    "valid_ratio_pct": round(frame.valid_ratio * 100.0, 2),
    "depth_min_m": round(float(np.min(vals)), 4) if len(vals) else None,
    "depth_median_m": round(float(np.median(vals)), 4) if len(vals) else None,
    "depth_max_m": round(float(np.max(vals)), 4) if len(vals) else None,
    "cam_world_pos_m": np.round(frame.T_world_cam_opt[:3, 3], 4).tolist(),
    "cam_opt_z_world": np.round(frame.T_world_cam_opt[:3, 2], 4).tolist(),
    "K": np.round(frame.K, 2).tolist(),
    "rgb_b64": base64.b64encode(zlib.compress(frame.rgb_u8.tobytes(), 6)).decode("ascii"),
    "depth_b64": base64.b64encode(zlib.compress(frame.depth_m.tobytes(), 6)).decode("ascii"),
}
print("M1_JSON:" + json.dumps(payload))
"""
    print("[M1 Test] 3/3 Capturing aligned RGB-D frame & verifying alignment...")
    res3 = exec_remote(grab_code, host=args.host, port=args.port, timeout=20.0)
    if res3.get("traceback"):
        raise RuntimeError("\n".join(res3["traceback"]))

    import zlib
    out_text = res3.get("output", "")
    line = [l for l in out_text.splitlines() if l.startswith("M1_JSON:")][-1]
    data = json.loads(line[len("M1_JSON:"):])

    H, W, _ = data["rgb_shape"]
    rgb_u8 = np.frombuffer(zlib.decompress(base64.b64decode(data["rgb_b64"])), dtype=np.uint8).reshape(H, W, 3)
    depth_m = np.frombuffer(zlib.decompress(base64.b64decode(data["depth_b64"])), dtype=np.float32).reshape(H, W)
    _, valid_mask, _ = filter_valid_depth(depth_m)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import cv2
    cv2.imwrite(str(out_dir / "m1_rgb.png"), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
    overlay_path = out_dir / "m1_rgb_depth_alignment_overlay.png"
    make_alignment_overlay_image(rgb_u8, depth_m, valid_mask, save_path=overlay_path)

    print("\n=== M1 (sensor_interface) 단위 테스트 결과 ===")
    print(f"  정지 촬영(Stop-and-Capture): stationary={data['stationary']} (jvel={data['max_joint_vel_rad_s']} rad/s, base={data['base_speed']} m/s)")
    print(f"  프레임 크기: RGB={data['rgb_shape']}, Depth={data['depth_shape']}")
    print(f"  유효 깊이 비율: {data['valid_ratio_pct']}% (min={data['depth_min_m']} m, median={data['depth_median_m']} m, max={data['depth_max_m']} m)")
    print(f"  카메라 월드 위치: {data['cam_world_pos_m']} m (Optical +Z 방향: {data['cam_opt_z_world']})")
    print(f"  내부 파라미터 K: {data['K']}")
    print(f"  저장된 검증 이미지:")
    print(f"    - {out_dir / 'm1_rgb.png'}")
    print(f"    - {overlay_path}")


if __name__ == "__main__":
    main()
