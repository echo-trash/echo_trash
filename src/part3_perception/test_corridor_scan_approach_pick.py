"""10.10.0.2:8226 Isaac Sim 경량 복도 씬에서
[연속 접근 주행(1.50m -> 0.80m, 0.10m 스텝) + 탐색/주시 + Depth 점군 실시간 누적
 + 매 스텝 PC vs GT 비교 + 팔 도달 범위 / Pre-IK 필터 / 상태별 IK 목표 지점 계측]을 수행합니다.

결과 JSON은 로컬 captures/corridor_continuous_log.json으로 저장됩니다.

사용 예시:
  python3 src/part3_perception/test_corridor_scan_approach_pick.py --host 10.10.0.2 --port 8226
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from isaac_exec import exec_remote  # noqa: E402

REMOTE_STAGE_SCRIPT = r"""
import asyncio, json, os, sys, traceback
import numpy as np
import omni.kit.app
import omni.usd
import omni.replicator.core as rep
from pxr import Gf, Semantics, Usd, UsdGeom, UsdLux, UsdPhysics

sys.path.insert(0, "/tmp/part3_e2e")
from depth_to_pointcloud import FLOOR_MARGIN_M, CameraIntrinsics, voxel_downsample
from pointcloud_geometry_provider import PointCloudGeometryProvider
from grasp_planner import (
    CHASSIS_AABB_MAX,
    CHASSIS_AABB_MIN,
    LIFT_DELTA_Z_M,
    OPTIMAL_AMR_DIST_M,
    STAND_AABB_MAX,
    classify_and_extract_targets,
    generate_grasp_candidates,
    pre_ik_safety_filter,
)

STATUS_PATH = "/tmp/part3_e2e/e2e_scan_plan.status"
LOG_JSON_PATH = "/tmp/part3_e2e/corridor_continuous_log.json"
for p in (STATUS_PATH, LOG_JSON_PATH):
    if os.path.exists(p):
        os.remove(p)

# M0609 실측 도달 반경 (어깨/스탠드 상단 기준 근사, m)
ARM_SHOULDER_BASE = np.array([0.0, 0.0, float(STAND_AABB_MAX[2])], dtype=np.float64)
ARM_REACH_MIN_M = 0.25
ARM_REACH_MAX_M = 0.90


def _cand_ik_summary(cand):
    if cand is None:
        return None
    T_pre = cand["T_pre"]
    T_grasp = cand["T_grasp"]
    p_pre = T_pre[:3, 3]
    p_grasp = T_grasp[:3, 3]
    p_hover = p_pre.copy()
    p_hover[2] += 0.24
    p_lift = p_grasp.copy()
    p_lift[2] += float(LIFT_DELTA_Z_M)
    return {
        "tcp_grasp_xyz": [round(float(v), 4) for v in cand["tcp_grasp"]],
        "ik_hover_xyz": [round(float(v), 4) for v in p_hover],
        "ik_pre_grasp_xyz": [round(float(v), 4) for v in p_pre],
        "ik_grasp_xyz": [round(float(v), 4) for v in p_grasp],
        "ik_lift_xyz": [round(float(v), 4) for v in p_lift],
        "approach_axis": [round(float(v), 3) for v in cand["ax"]],
        "pre_ik_clearance_m": round(float(cand.get("pre_ik_clearance", 0.0)), 4),
        "pre_score": round(float(cand.get("pre_score", 0.0)), 4),
        "shoulder_dist_grasp_m": round(float(np.linalg.norm(p_grasp - ARM_SHOULDER_BASE)), 3),
        "shoulder_dist_pre_m": round(float(np.linalg.norm(p_pre - ARM_SHOULDER_BASE)), 3),
    }


async def _run_continuous_e2e():
    try:
        app = omni.kit.app.get_app()
        ctx = omni.usd.get_context()
        arm_usd = "/home/rokey/echo_trash/assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd"
        bag_usd = "/home/rokey/echo_trash/assets/props/full_trash_bag_tied/full-trash-bag-tied.usd"

        # 1) 깨끗한 새 스테이지에 경량 복도(바닥 + 폭 2.0m 양쪽 벽) + 조명 구성
        await ctx.new_stage_async()
        for _ in range(5):
            await app.next_update_async()
        stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        stage.DefinePrim("/World", "Xform")
        dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome.CreateIntensityAttr(1200.0)

        floor = UsdGeom.Cube.Define(stage, "/World/CorridorFloor")
        floor.CreateSizeAttr(1.0)
        f_xf = UsdGeom.XformCommonAPI(floor.GetPrim())
        f_xf.SetTranslate(Gf.Vec3d(2.0, 0.0, -0.05))
        f_xf.SetScale(Gf.Vec3f(10.0, 2.2, 0.1))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

        for name, y_pos in [("WallLeft", 1.05), ("WallRight", -1.05)]:
            w = UsdGeom.Cube.Define(stage, f"/World/{name}")
            w.CreateSizeAttr(1.0)
            w_xf = UsdGeom.XformCommonAPI(w.GetPrim())
            w_xf.SetTranslate(Gf.Vec3d(2.0, y_pos, 1.2))
            w_xf.SetScale(Gf.Vec3f(10.0, 0.1, 2.4))
            UsdPhysics.CollisionAPI.Apply(w.GetPrim())

        # 2) Arm AMR (x=0.0 -> +X 전진) & bag20L (x=1.50, y=0.0)
        arm_prim = stage.DefinePrim("/World/arm_amr", "Xform")
        arm_xf = UsdGeom.XformCommonAPI(arm_prim)
        arm_xf.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))
        arm_xf.SetRotate(Gf.Vec3f(0.0, 0.0, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)
        arm_ref = stage.DefinePrim("/World/arm_amr/robot", "Xform")
        arm_ref.GetReferences().AddReference(arm_usd)

        stage.DefinePrim("/World/test_bags", "Xform")
        bag_holder = stage.DefinePrim("/World/test_bags/bag20L", "Xform")
        bag_xf = UsdGeom.XformCommonAPI(bag_holder)
        bag_xf.SetTranslate(Gf.Vec3d(1.50, 0.0, 0.0))
        bag_xf.SetRotate(Gf.Vec3f(90.0, 0.0, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)
        bag_xf.SetScale(Gf.Vec3f(0.45, 0.45, 0.45))

        bag_ref = stage.DefinePrim("/World/test_bags/bag20L/mesh_ref", "Xform")
        bag_ref.GetReferences().AddReference(bag_usd)
        sem = Semantics.SemanticsAPI.Apply(bag_ref, "Semantics")
        sem.CreateSemanticTypeAttr("class")
        sem.CreateSemanticDataAttr("trash_bag")

        for _ in range(10):
            await app.next_update_async()

        W, H = 640, 480
        base_prim = stage.GetPrimAtPath("/World/arm_amr/robot/base_link")
        front_cam_path = "/World/arm_amr/robot/base_link/camera_link/front_camera"

        # 손목 주시(Look-At) 시점용 보조 카메라 (실제 팔이 50°로 내려다보는 자세를 시뮬레이션)
        look_cam_prim = UsdGeom.Camera.Define(stage, "/World/arm_amr/lookat_wrist_cam")
        look_cam_prim.CreateFocalLengthAttr(18.0)
        look_cam_prim.CreateHorizontalApertureAttr(20.955)
        look_cam_prim.CreateVerticalApertureAttr(15.716)
        look_cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
        look_cam_xf = UsdGeom.Xformable(look_cam_prim.GetPrim())
        look_cam_op = look_cam_xf.AddTransformOp()
        look_cam_path = "/World/arm_amr/lookat_wrist_cam"

        def aim_lookat_cam_in_base(cam_pos_b, target_b):
            # USD 카메라: -Z가 시선 방향, +Y가 위쪽
            fwd = target_b - cam_pos_b
            fwd = fwd / max(np.linalg.norm(fwd), 1e-6)
            up_ref = np.array([0.0, 0.0, 1.0])
            right = np.cross(fwd, up_ref)
            if np.linalg.norm(right) < 1e-4:
                right = np.array([0.0, -1.0, 0.0])
            right = right / np.linalg.norm(right)
            up = np.cross(right, fwd)
            M = np.eye(4, dtype=np.float64)
            M[:3, 0] = right
            M[:3, 1] = up
            M[:3, 2] = -fwd
            M[:3, 3] = cam_pos_b
            # Gf.Matrix4d는 row-vector 기준이므로 전치하여 설정
            look_cam_op.Set(Gf.Matrix4d(*M.T.flatten().tolist()))

        def get_cam_intrinsics_and_tf(cam_path):
            cam_prim = stage.GetPrimAtPath(cam_path)
            cam = UsdGeom.Camera(cam_prim)
            fl = float(cam.GetFocalLengthAttr().Get())
            hap = float(cam.GetHorizontalApertureAttr().Get())
            vap = float(cam.GetVerticalApertureAttr().Get())
            intr = CameraIntrinsics(fx=W * fl / hap, fy=H * fl / vap, cx=W / 2.0, cy=H / 2.0, width=W, height=H)
            T_w_base = np.array(UsdGeom.Xformable(base_prim).ComputeLocalToWorldTransform(0), dtype=np.float64).T
            T_w_cam_usd = np.array(UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(0), dtype=np.float64).T
            T_w_cam_opt = T_w_cam_usd @ np.diag([1.0, -1.0, -1.0, 1.0])
            T_base_cam = np.linalg.inv(T_w_base) @ T_w_cam_opt
            return intr, T_base_cam, T_w_base

        async def capture_frame(cam_path):
            rp = rep.create.render_product(cam_path, (W, H))
            depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            seg_ann = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
            depth_ann.attach([rp.path])
            seg_ann.attach([rp.path])
            await rep.orchestrator.step_async(rt_subframes=2, delta_time=0.0, pause_timeline=True)
            await rep.orchestrator.step_async(rt_subframes=4, delta_time=0.0, pause_timeline=True)
            depth = depth_ann.get_data()
            seg_out = seg_ann.get_data()
            seg_data = seg_out["data"] if isinstance(seg_out, dict) else seg_out
            id_to_labels = seg_out.get("info", {}).get("idToLabels", {}) if isinstance(seg_out, dict) else {}
            bag_ids = [int(k) for k, v in id_to_labels.items() if "trash_bag" in str(v)]
            mask = np.isin(seg_data, bag_ids) if bag_ids else np.zeros((H, W), dtype=bool)
            depth_ann.detach([rp.path])
            seg_ann.detach([rp.path])
            rp.destroy()
            return depth, mask

        def extract_gt_pts(T_wb):
            T_bw = np.linalg.inv(T_wb)
            gt_list = []
            for p in Usd.PrimRange(bag_holder):
                if p.IsA(UsdGeom.Mesh):
                    arr = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], dtype=np.float64)
                    if len(arr):
                        T_w_m = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), dtype=np.float64).T
                        T_b_m = T_bw @ T_w_m
                        gt_list.append(arr @ T_b_m[:3, :3].T + T_b_m[:3, 3])
            pts = np.vstack(gt_list)
            return voxel_downsample(pts[pts[:, 2] >= FLOOR_MARGIN_M])

        prov = PointCloudGeometryProvider()
        steps_log = []

        # 연속 전진 궤적: x_amr = 0.00m -> 0.70m (0.10m 간격, 봉투까지 거리 1.50m -> 0.80m)
        x_trajectory = [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
        detected = False

        for step_idx, x_amr in enumerate(x_trajectory):
            arm_xf.SetTranslate(Gf.Vec3d(float(x_amr), 0.0, 0.0))
            for _ in range(4):
                await app.next_update_async()

            # 1) 전면 카메라 스캔
            intr_f, T_bc_f, T_wb = get_cam_intrinsics_and_tf(front_cam_path)
            dep_f, mask_f = await capture_frame(front_cam_path)
            mask_px_f = int(mask_f.sum())
            if mask_px_f > 100:
                n_views = prov.update_from_rgbd("bag20L", dep_f, mask_f, intr_f, T_bc_f, T_wb, reset=(not detected))
                detected = True
            else:
                n_views = 0

            pts_now = prov.get_points_in_base_link("bag20L", T_wb) if detected else np.zeros((0, 3))
            est_dist = float(np.linalg.norm(np.mean(pts_now[:, :2], axis=0))) if len(pts_now) else -1.0

            # 2) 상태 결정 & 근접 주시(Look-At) 시점 추가 (est_dist <= 1.05m일 때 손목 카메라로 50° 하향 주시)
            used_lookat = False
            lookat_ik_target = None
            mask_px_w = 0
            if not detected:
                state = "SEARCH"
            elif est_dist > OPTIMAL_AMR_DIST_M + 0.05:
                state = "APPROACH_TRACK"
            else:
                state = "STOP_AND_PLAN"

            if detected and 0.55 <= est_dist <= 1.05:
                est_center = np.mean(pts_now, axis=0)
                cam_pos_b = np.array([max(0.25, est_center[0] - 0.38), 0.0, 0.78], dtype=np.float64)
                aim_lookat_cam_in_base(cam_pos_b, est_center)
                for _ in range(3):
                    await app.next_update_async()
                intr_w, T_bc_w, T_wb = get_cam_intrinsics_and_tf(look_cam_path)
                dep_w, mask_w = await capture_frame(look_cam_path)
                mask_px_w = int(mask_w.sum())
                if mask_px_w > 100:
                    n_views = prov.update_from_rgbd("bag20L", dep_w, mask_w, intr_w, T_bc_w, T_wb, reset=False)
                    pts_now = prov.get_points_in_base_link("bag20L", T_wb)
                    est_dist = float(np.linalg.norm(np.mean(pts_now[:, :2], axis=0)))
                    used_lookat = True
                    lookat_ik_target = {
                        "cam_pos_base": [round(float(v), 3) for v in cam_pos_b],
                        "look_target_base": [round(float(v), 3) for v in est_center],
                        "shoulder_dist_m": round(float(np.linalg.norm(cam_pos_b - ARM_SHOULDER_BASE)), 3),
                    }

            # 3) 매 스텝 PC vs GT 비교 + Pre-IK 필터 + 팔 도달성 계측
            gt_pts = extract_gt_pts(T_wb)
            gt_res = classify_and_extract_targets(gt_pts)
            gt_t = gt_res["targets"][0]
            gt_cands, _ = generate_grasp_candidates(gt_pts)
            gt_safe, gt_rej = pre_ik_safety_filter(gt_cands)

            pc_entry = None
            err_entry = None
            if len(pts_now) >= 20:
                pc_res = classify_and_extract_targets(pts_now)
                pc_t = pc_res["targets"][0]
                pc_cands, _ = generate_grasp_candidates(pts_now)
                pc_safe, pc_rej = pre_ik_safety_filter(pc_cands)
                dxyz_cm = (pc_t[0] - gt_t[0]) * 100.0
                dw_cm = (pc_t[3] - gt_t[3]) * 100.0
                sh_dist = float(np.linalg.norm(pc_t[0] - ARM_SHOULDER_BASE))
                pc_entry = {
                    "n_pts": int(len(pts_now)),
                    "views": int(n_views),
                    "est_dist_m": round(est_dist, 3),
                    "morphology": pc_res["morphology"],
                    "target_xyz": [round(float(v), 4) for v in pc_t[0]],
                    "width_cm": round(float(pc_t[3] * 100.0), 2),
                    "shoulder_dist_m": round(sh_dist, 3),
                    "in_arm_reach": bool(ARM_REACH_MIN_M <= sh_dist <= ARM_REACH_MAX_M),
                    "raw_cands": int(len(pc_cands)),
                    "safe_cands": int(len(pc_safe)),
                    "reject_counts": pc_rej,
                    "top_ik_targets": _cand_ik_summary(pc_safe[0] if pc_safe else None),
                }
                err_entry = {
                    "dXYZ_cm": [round(float(v), 2) for v in dxyz_cm],
                    "dw_cm": round(float(dw_cm), 2),
                }

            gt_sh_dist = float(np.linalg.norm(gt_t[0] - ARM_SHOULDER_BASE))
            step_rec = {
                "step": step_idx,
                "state": state,
                "amr_x_world_m": round(float(x_amr), 3),
                "true_dist_m": round(float(1.50 - x_amr), 3),
                "front_mask_px": mask_px_f,
                "lookat_used": used_lookat,
                "lookat_mask_px": mask_px_w,
                "lookat_ik_target": lookat_ik_target,
                "pc": pc_entry,
                "gt": {
                    "n_pts": int(len(gt_pts)),
                    "morphology": gt_res["morphology"],
                    "target_xyz": [round(float(v), 4) for v in gt_t[0]],
                    "width_cm": round(float(gt_t[3] * 100.0), 2),
                    "shoulder_dist_m": round(gt_sh_dist, 3),
                    "in_arm_reach": bool(ARM_REACH_MIN_M <= gt_sh_dist <= ARM_REACH_MAX_M),
                    "raw_cands": int(len(gt_cands)),
                    "safe_cands": int(len(gt_safe)),
                    "reject_counts": gt_rej,
                    "top_ik_targets": _cand_ik_summary(gt_safe[0] if gt_safe else None),
                },
                "error_pc_vs_gt": err_entry,
            }
            steps_log.append(step_rec)

        report = {
            "arm_workspace": {
                "shoulder_in_base_m": [round(float(v), 3) for v in ARM_SHOULDER_BASE],
                "reach_min_m": ARM_REACH_MIN_M,
                "reach_max_m": ARM_REACH_MAX_M,
                "optimal_amr_dist_m": float(OPTIMAL_AMR_DIST_M),
                "chassis_aabb_min": [float(v) for v in CHASSIS_AABB_MIN],
                "chassis_aabb_max": [float(v) for v in CHASSIS_AABB_MAX],
            },
            "steps": steps_log,
        }
        with open(LOG_JSON_PATH, "w") as f:
            json.dump(report, f, indent=2)
        with open(STATUS_PATH, "w") as f:
            f.write("OK")
    except Exception:
        with open(STATUS_PATH, "w") as f:
            f.write("ERR\n" + traceback.format_exc())


asyncio.ensure_future(_run_continuous_e2e())
print("CONTINUOUS_E2E_STARTED")
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="10.10.0.2")
    parser.add_argument("--port", type=int, default=8226)
    args = parser.parse_args()

    res = exec_remote(REMOTE_STAGE_SCRIPT, host=args.host, port=args.port, timeout=20.0)
    print(res.get("output", "").strip())

    for _ in range(30):
        time.sleep(2.0)
        try:
            st = exec_remote(
                'import os; p="/tmp/part3_e2e/e2e_scan_plan.status"; '
                'print(open(p).read() if os.path.exists(p) else "PENDING")',
                host=args.host,
                port=args.port,
                timeout=20.0,
            ).get("output", "").strip()
        except Exception:
            continue
        if st != "PENDING":
            if st != "OK":
                print(st)
                return
            break

    raw = exec_remote(
        'print(open("/tmp/part3_e2e/corridor_continuous_log.json").read())',
        host=args.host,
        port=args.port,
        timeout=20.0,
    ).get("output", "").strip()

    out_path = REPO_ROOT / "captures" / "corridor_continuous_log.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw, encoding="utf-8")
    data = json.loads(raw)

    print(f"\nSaved telemetry -> {out_path}")
    ws = data["arm_workspace"]
    print(f"Arm Workspace: shoulder={ws['shoulder_in_base_m']}, reach={ws['reach_min_m']}~{ws['reach_max_m']}m, optimal_dist={ws['optimal_amr_dist_m']}m")
    print("\nStep | State          | Dist | Views(L) | Pts | PC Target (m)          | GT Target (m)          | dXYZ (cm)        | W(PC/GT) | Reach | Safe(PC/GT)")
    print("-" * 145)
    for s in data["steps"]:
        pc = s["pc"]
        gt = s["gt"]
        err = s["error_pc_vs_gt"]
        lk = "Y" if s["lookat_used"] else "N"
        if pc:
            print(
                f"{s['step']:4d} | {s['state']:14s} | {s['true_dist_m']:4.2f} | "
                f"{pc['views']:2d} ({lk})   | {pc['n_pts']:3d} | "
                f"{str(pc['target_xyz']):22s} | {str(gt['target_xyz']):22s} | "
                f"{str(err['dXYZ_cm']):16s} | {pc['width_cm']:4.1f}/{gt['width_cm']:4.1f} | "
                f"{'OK' if pc['in_arm_reach'] else 'NO':5s} | {pc['safe_cands']:2d}/{gt['safe_cands']:2d}"
            )

    last = data["steps"][-1]
    print("\n=== Final Step (STOP_AND_PLAN) Top IK Targets ===")
    print("PC top IK:", json.dumps(last["pc"]["top_ik_targets"], indent=2))
    print("GT top IK:", json.dumps(last["gt"]["top_ik_targets"], indent=2))
    print("PC reject_counts:", last["pc"]["reject_counts"], "| GT reject_counts:", last["gt"]["reject_counts"])


if __name__ == "__main__":
    main()
