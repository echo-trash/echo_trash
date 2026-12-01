#!/usr/bin/env python3
"""origin/jhk 통합 데모(복도 + Arm AMR + Tray AMR 바구니 적재)에 vision_pick(D455 + YOLO) 비전 점군 연동 실행기.

동작 방식 (기존 jhk 파일 0줄 수정 — 비침습 어댑터 주입):
1. origin/jhk의 복도 씬(corridor_env.usd), 최신 Arm AMR(z=0.62m), Tray AMR(일렬 배치) 및 봉투 스폰
2. 팔을 OBSERVE_REFINE 자세로 이동 -> 정지 안정화 -> vision_pick M1(Aligned D455) + M2(YOLO v6/v2,
   적응형 침식, 손가락 오탐 차단) + M3(3D Self-Body Filter)로 실제 비전 3D 점군(pts_base) 추출
3. 바닥 접지 보강(가시 상면 점군의 z=0.03m 바닥 투영) 후 target_geometry.PointCloudGeometryProvider 생성
4. jhk의 pick_place_bags.py 실행 시 UsdMeshGeometryProvider(GT) 대신 비전 PointCloudGeometryProvider를 주입
   -> jhk의 벽/장애물 회피 + 5단계 파지 플래너 + Tray AMR 바구니 적재(carry->above->drop->retreat->home) E2E 수행!

실행 예:
    python3 src/part3_perception/vision_pick/run_jhk_demo_with_vision.py --host 10.10.0.2 --port 8226
    python3 src/part3_perception/vision_pick/run_jhk_demo_with_vision.py --host 10.10.0.2 --port 8226 --model v2
"""

from __future__ import annotations

import argparse
import base64
import http.server
import json
import socket
import sys
import threading
import time
import zlib
from dataclasses import replace
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402
from src.part3_perception.vision_pick.config import VisionPickConfig  # noqa: E402
from src.part3_perception.vision_pick.experiment_logger import ExperimentLogger  # noqa: E402
from src.part3_perception.vision_pick.grasp_pose_estimator import (  # noqa: E402
    estimate_grasp_single_frame,
    filter_out_robot_self_points,
)
from src.part3_perception.vision_pick.perception_yolo import YoloSegPerceptor  # noqa: E402
from src.part3_perception.vision_pick.sensor_interface import SensorFrame, filter_valid_depth  # noqa: E402
from src.part3_perception.vision_pick.tests.test_m1_sensor_isaac import sync_vision_pick_to_msi  # noqa: E402
from src.part3_perception.vision_pick.tests.test_m2_m3_multibag import save_4panel_report  # noqa: E402
from src.part3_perception.vision_pick.transforms import transform_points  # noqa: E402


def sync_jhk_demo_and_vision(host: str, port: int) -> None:
    """origin/jhk 통합 데모 파일 + 최신 USD 3종 + vision_pick 패키지를 MSI로 동기화."""
    sync_vision_pick_to_msi(host, port)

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

    demo_rel = "assets/robot/mobile_manipulator/demo_bag_pick"
    files = [
        (f"{demo_rel}/setup_scene.py", "/tmp/jhk_vision_demo/setup_scene.py"),
        (f"{demo_rel}/spawn_bags.py", "/tmp/jhk_vision_demo/spawn_bags.py"),
        (f"{demo_rel}/pick_place_bags.py", "/tmp/jhk_vision_demo/pick_place_bags.py"),
        (f"{demo_rel}/grasp_planner.py", "/tmp/jhk_vision_demo/grasp_planner.py"),
        (f"{demo_rel}/target_geometry.py", "/tmp/jhk_vision_demo/target_geometry.py"),
        ("assets/robot/mobile_manipulator/mm_config.py", "/home/rokey/echo_trash/assets/robot/mobile_manipulator/mm_config_jhk.py"),
        ("assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd", "/home/rokey/echo_trash/assets/robot/mobile_manipulator/mobile_manipulator_m0609c_jhk.usd"),
        ("assets/robot/tray_amr/tray_amr.usd", "/home/rokey/echo_trash/assets/robot/tray_amr/tray_amr_jhk.usd"),
        ("assets/scenes/corridor_env/corridor_env.usd", "/home/rokey/echo_trash/assets/scenes/corridor_env/corridor_env_jhk.usd"),
    ]
    code = f"""
import importlib, os, shutil, urllib.request
shutil.rmtree("/tmp/jhk_vision_demo/__pycache__", ignore_errors=True)
os.makedirs("/tmp/jhk_vision_demo", exist_ok=True)
for src, dst in {files!r}:
    urllib.request.urlretrieve(f"http://{my_ip}:{http_port}/" + src, dst)
importlib.invalidate_caches()
print("SYNC_JHK_OK")
"""
    res = exec_remote(code, host=host, port=port, timeout=35.0)
    srv.shutdown()
    if res.get("traceback"):
        raise RuntimeError("\n".join(res["traceback"]))


def build_vision_cloud_for_planner(
    pts_base_raw: np.ndarray,
    floor_z_m: float = 0.03,
    voxel_size_m: float = 0.025,
    max_pts: int = 400,
) -> np.ndarray:
    """D455 상면 가시점군에 바닥 접지 보강(수직 투영) + 균일 복셀 다운샘플링(400점)."""
    pts = pts_base_raw[pts_base_raw[:, 2] >= 0.025]
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    # 가시 상면 점군 외곽/하단부를 바닥(z=0.03~mid)까지 보강 + 단일 시점 앞면 편향(+X 4.5cm) 중심 보정
    pts_shifted = pts.copy()
    pts_shifted[:, 0] += 0.045
    step = max(1, len(pts_shifted) // 200)
    sub = pts_shifted[::step]
    z_mid = np.maximum(floor_z_m + 0.04, sub[:, 2] * 0.5)
    floor_ring = np.column_stack([sub[:, 0], sub[:, 1], np.full(len(sub), floor_z_m)])
    mid_ring = np.column_stack([sub[:, 0], sub[:, 1], z_mid])
    merged = np.vstack([pts_shifted, mid_ring, floor_ring])

    vox = np.floor(merged / voxel_size_m).astype(np.int64)
    _, uidx = np.unique(vox, axis=0, return_index=True)
    sampled = merged[np.sort(uidx)]
    if len(sampled) > max_pts:
        sel = np.linspace(0, len(sampled) - 1, max_pts, dtype=int)
        sampled = sampled[sel]
    return sampled.astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description="origin/jhk 통합 데모 + vision_pick(D455+YOLO) 비전 점군 연동 실행기")
    ap.add_argument("--host", default="10.10.0.2")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--model", default="v6", help="YOLO 모델 (v6, v2 또는 .pt 경로)")
    args = ap.parse_args()

    model_map = {
        "v6": str(REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v6.pt"),
        "v2": str(REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v2.pt"),
    }
    model_path = model_map.get(args.model, args.model)
    model_tag = args.model if args.model in model_map else Path(model_path).stem
    cfg = replace(VisionPickConfig(), perception=replace(VisionPickConfig().perception, yolo_model_path=model_path))
    logger = ExperimentLogger(tag=f"jhk_vision_{model_tag}")

    print(f"[1/4] Syncing origin/jhk demo + vision_pick to {args.host} ...")
    sync_jhk_demo_and_vision(args.host, args.port)

    # 1) origin/jhk 복도 + Tray AMR(일렬) + Arm AMR + 봉투 스폰
    setup_code = """
import builtins, os, sys, omni.usd, omni.timeline
from pxr import PhysxSchema

os.environ["ECHO_TRASH_ROOT"] = "/home/rokey/echo_trash"
DEMO = "/tmp/jhk_vision_demo"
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

builtins._with_tray = True
builtins._with_arm = True
builtins._arm_variant = "m0609c"
builtins._tray_layout = "inline"
builtins._scene_map = "corridor"

src_setup = open(DEMO + "/setup_scene.py", encoding="utf-8").read()
src_setup = src_setup.replace("corridor_env.usd", "corridor_env_jhk.usd")
src_setup = src_setup.replace("tray_amr.usd", "tray_amr_jhk.usd")
src_setup = src_setup.replace("mobile_manipulator_m0609c.usd", "mobile_manipulator_m0609c_jhk.usd")
src_setup = src_setup.replace("mm_config.py", "mm_config_jhk.py")
exec(compile(src_setup, DEMO + "/setup_scene.py", "exec"), {"__name__": "__main__", "__file__": DEMO + "/setup_scene.py"})

# 경량화 (run_all.py와 동일, 단 손목 D455는 Replicator로 직접 읽으므로 ROS_Sensors만 비활성화)
_st = omni.usd.get_context().get_stage()
_ps = _st.GetPrimAtPath("/physicsScene")
if _ps.IsValid():
    PhysxSchema.PhysxSceneAPI(_ps).CreateTimeStepsPerSecondAttr(60)
for _base in ("/World/arm_amr", "/World/tray_amr"):
    for _gn in ("ROS_Odometry", "steering_wheel_controller"):
        _gp = _st.GetPrimAtPath(f"{_base}/{_gn}")
        if _gp.IsValid():
            _gp.SetActive(False)
_arm_ros = _st.GetPrimAtPath("/World/arm_amr/ROS_Sensors")
if _arm_ros.IsValid():
    _arm_ros.SetActive(False)
for _hn in ("PublishJointState", "TF_Sensors", "TF_Tray", "FrontCamRenderProduct", "FrontCamRGB",
            "FrontCamDepth", "FrontCamPoints", "FrontCamInfo", "LidarRenderProduct", "LidarScan", "LidarScanAssembler"):
    _p = _st.GetPrimAtPath(f"/World/tray_amr/ROS_Sensors/{_hn}")
    if _p.IsValid():
        _p.SetActive(False)

src_spawn = open(DEMO + "/spawn_bags.py", encoding="utf-8").read()
exec(compile(src_spawn, DEMO + "/spawn_bags.py", "exec"), {"__name__": "__main__", "__file__": DEMO + "/spawn_bags.py"})
print("JHK_SCENE_READY")
"""
    print("[2/4] Setting up origin/jhk corridor scene (Arm AMR + inline Tray AMR + 20L bag)...")
    r1 = exec_remote(setup_code, host=args.host, port=args.port, timeout=50.0)
    print(" ", (r1.get("output") or "").strip())
    if r1.get("traceback"):
        raise RuntimeError("\n".join(r1["traceback"]))

    time.sleep(0.35)
    exec_remote("import omni.timeline; omni.timeline.get_timeline_interface().play()", host=args.host, port=args.port, timeout=10.0)
    for _ in range(20):
        time.sleep(0.35)
        chk = exec_remote(
            "from isaacsim.core.simulation_manager import SimulationManager; print('PV:', SimulationManager.get_physics_sim_view() is not None)",
            host=args.host, port=args.port, timeout=10.0,
        )
        if "PV: True" in (chk.get("output") or ""):
            break

    # 2) 팔을 OBSERVE_REFINE 자세로 이동 -> D455 Aligned RGB-D 취득 -> 로컬 YOLO + M3 Self-Body Filter
    print(f"[3/4] Moving arm to OBSERVE_REFINE & capturing real D455 + YOLO ({model_tag}) point cloud...")
    obs_code = """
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
builtins._vp_sensor = IsaacD455SensorInterface(cfg.camera, cfg.robot)
builtins._vp_sensor.initialize()
print("OBS_INIT_OK")
"""
    r2 = exec_remote(obs_code, host=args.host, port=args.port, timeout=20.0)
    if r2.get("traceback"):
        raise RuntimeError("\n".join(r2["traceback"]))
    time.sleep(2.4)

    cap_code = """
import builtins, sys, json, base64, zlib, numpy as np
from isaacsim.core.simulation_manager import SimulationManager
if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.config import VisionPickConfig
from vision_pick.transforms import physx_pose7_xyzw_to_mat
cfg = VisionPickConfig()
v = SimulationManager.get_physics_sim_view().create_articulation_view(cfg.robot.base_link_path)
lnks = list(v.shared_metatype.link_names)
Tl = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
T_wa = physx_pose7_xyzw_to_mat(Tl[lnks.index(cfg.robot.arm_base_link_name)])
frame = builtins._vp_sensor.capture(v)
builtins._vp_sensor.close()
builtins._vp_sensor = None
payload = {
    "rgb_shape": list(frame.rgb_u8.shape),
    "K": frame.K.tolist(),
    "T_world_cam_opt": frame.T_world_cam_opt.tolist(),
    "T_base_cam_opt": frame.T_base_cam_opt.tolist(),
    "T_world_base": frame.T_world_base.tolist(),
    "T_world_arm": T_wa.tolist(),
    "timestamp_s": frame.timestamp_s,
    "rgb_b64": base64.b64encode(zlib.compress(frame.rgb_u8.tobytes(), 6)).decode("ascii"),
    "depth_b64": base64.b64encode(zlib.compress(frame.depth_m.tobytes(), 6)).decode("ascii"),
}
print("JHK_CAP:" + json.dumps(payload))
"""
    rc = exec_remote(cap_code, host=args.host, port=args.port, timeout=20.0)
    if rc.get("traceback"):
        raise RuntimeError("\n".join(rc["traceback"]))
    line = [l for l in (rc.get("output") or "").splitlines() if l.startswith("JHK_CAP:")][-1]
    d = json.loads(line[8:])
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

    perceptor = YoloSegPerceptor(cfg.perception)
    perceptor.load()
    seg = perceptor.detect(frame)
    if seg is None:
        raise RuntimeError("jhk 복도 씬에서 YOLO 봉투 미검출!")
    est = estimate_grasp_single_frame(frame, seg, np.array(d["T_world_arm"]), cfg.estimator, robot_cfg=cfg.robot)
    if est is None:
        raise RuntimeError("jhk 복도 씬에서 M3 3D 추정 실패!")

    pts_base_raw = transform_points(frame.T_base_cam_opt, seg.pts_opt)
    pts_base_clean = pts_base_raw[filter_out_robot_self_points(pts_base_raw, cfg.robot)]
    pts_for_jhk = build_vision_cloud_for_planner(pts_base_clean)
    print(
        f"  -> 비전 점군 추출 완료: YOLO conf={seg.conf:.2f}, raw={len(pts_base_clean)}pts -> planner_cloud={len(pts_for_jhk)}pts, "
        f"center_base={np.round(pts_for_jhk.mean(0), 3).tolist()} m"
    )
    save_4panel_report("jhk_bag20L", cfg, frame, seg, est, np.zeros((0, 3)), logger.run_dir / "report_jhk_vision.png")

    # 3) jhk pick_place_bags.py에 비전 PointCloudGeometryProvider를 주입해 파지 -> Tray 바구니 적재 실행!
    print("[4/4] Injecting vision PointCloudGeometryProvider into jhk pick_place_bags.py (Pick -> Tray Load E2E)...")
    pts_b64 = base64.b64encode(zlib.compress(pts_for_jhk.astype(np.float32).tobytes(), 6)).decode("ascii")
    run_pick_code = f"""
import base64, builtins, importlib.util, sys, zlib, numpy as np

DEMO = "/tmp/jhk_vision_demo"
def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    md = importlib.util.module_from_spec(sp)
    sys.modules[name] = md
    sp.loader.exec_module(md)
    return md

_tg = _load("target_geometry", DEMO + "/target_geometry.py")
_load("mm_config", "/home/rokey/echo_trash/assets/robot/mobile_manipulator/mm_config_jhk.py")
_gp_src = open(DEMO + "/grasp_planner.py", encoding="utf-8").read().replace("mm_config.py", "mm_config_jhk.py")
open(DEMO + "/grasp_planner.py", "w", encoding="utf-8").write(_gp_src)
_gp = _load("grasp_planner", DEMO + "/grasp_planner.py")

pts_base = np.frombuffer(zlib.decompress(base64.b64decode("{pts_b64}")), dtype=np.float32).reshape(-1, 3).astype(float)
_vis_prov = _tg.PointCloudGeometryProvider()
_vis_prov.update_cloud_in_base_link("bag20L", pts_base)
builtins._vision_geom_provider = _vis_prov

src = open(DEMO + "/pick_place_bags.py", encoding="utf-8").read()
# 모듈 강제 리로드 대신 이미 올린 /tmp/jhk_vision_demo 모듈 사용
src = src.replace('_gp_mod = _load_fresh("grasp_planner")', "_gp_mod = sys.modules['grasp_planner']")
src = src.replace('_tg_mod = _load_fresh("target_geometry")', "_tg_mod = sys.modules['target_geometry']")
# UsdMeshGeometryProvider(GT) -> vision_pick 비전 PointCloudGeometryProvider 교체!
_old_prov = '''geom_provider = _tg_mod.UsdMeshGeometryProvider(
    stage=st,
    bag_prim_paths={{bg["name"]: bg["path"] for bg in builtins._bags}},
    bag_rigid_views=bag_views,
)'''
assert _old_prov in src, "geom_provider 교체 패턴 불일치"
src = src.replace(_old_prov, "geom_provider = builtins._vision_geom_provider")
exec(compile(src, DEMO + "/pick_place_bags.py", "exec"), {{"__name__": "__main__", "__file__": DEMO + "/pick_place_bags.py"}})
"""
    rp = exec_remote(run_pick_code, host=args.host, port=args.port, timeout=30.0)
    print((rp.get("output") or "").strip())
    if rp.get("traceback"):
        raise RuntimeError("\n".join(rp["traceback"]))

    print("\n=== jhk 통합 데모(비전 점군 입력) 실행 중 — 파지 -> Tray 바구니 적재 완료 대기 ===")
    last_phase = None
    for _ in range(120):
        time.sleep(0.5)
        st_r = exec_remote(
            "import builtins, json; s = getattr(builtins, '_m13_state', {}) or {}; print('JS:' + json.dumps({'phase': s.get('phase'), 'done': s.get('done'), 'aborted': s.get('aborted'), 'log': s.get('log', [])[-1:] if s.get('log') else []}))",
            host=args.host, port=args.port, timeout=10.0,
        )
        lines = [l for l in (st_r.get("output") or "").splitlines() if l.startswith("JS:")]
        if not lines:
            continue
        js = json.loads(lines[-1][3:])
        if js.get("phase") != last_phase:
            print(f"  [단계] {js.get('phase')}")
            last_phase = js.get("phase")
        if js.get("aborted"):
            print(f"\n[ABORTED] {js.get('aborted')}")
            break
        if js.get("done"):
            last_log = js["log"][-1] if js.get("log") else {}
            print(f"\n=== jhk 통합 데모 + 비전 점군 E2E 완료! tray_kg={last_log.get('tray_kg')} kg ===")
            logger.save_summary(
                [{"bag": "jhk_bag20L", "ok": True, "pick_ok": True, "conf": round(seg.conf, 3), "tray_kg": last_log.get("tray_kg")}],
                cfg=cfg, extra_meta={"model": model_tag, "demo": "origin/jhk_pick_place_tray"},
            )
            return


if __name__ == "__main__":
    main()
