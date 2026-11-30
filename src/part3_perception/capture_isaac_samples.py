"""10.10.0.2:8226 Isaac Sim에서 다양한 자세/시점의 실제 봉투 RGB-D+Mask+GT 샘플을 수집합니다.

사용 예시:
  python3 src/part3_perception/capture_isaac_samples.py --host 10.10.0.2 --port 8226
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from isaac_exec import exec_remote, pull_remote_file  # noqa: E402

REMOTE_SCRIPT = r"""
import asyncio, math, os, traceback
import numpy as np
import omni.usd
import omni.replicator.core as rep
from pxr import Gf, Semantics, Usd, UsdGeom, UsdLux

async def _capture_suite():
    out_dir = "/home/rokey/echo_trash/captures/isaac_samples"
    os.makedirs(out_dir, exist_ok=True)
    status_path = os.path.join(out_dir, "suite.status")
    try:
        stage = omni.usd.get_context().get_stage()
        root_path = "/World/PerceptionSampleSuite"
        if stage.GetPrimAtPath(root_path).IsValid():
            stage.RemovePrim(root_path)
        stage.DefinePrim(root_path, "Xform")

        # 균일 조명 + 바닥
        dome = UsdLux.DomeLight.Define(stage, f"{root_path}/DomeLight")
        dome.CreateIntensityAttr(800.0)
        floor = UsdGeom.Mesh.Define(stage, f"{root_path}/Floor")
        floor.CreatePointsAttr([(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

        bag_usd = "/home/rokey/echo_trash/assets/props/full_trash_bag_tied/full-trash-bag-tied.usd"
        W, H = 640, 480

        # 카메라 정의: USD Camera는 -Z 전방, +Y 위. look-at 행렬로 정확히 배치
        def set_cam_lookat(cam_prim, eye, target, up=(0.0, 0.0, 1.0)):
            eye_v = Gf.Vec3d(*eye)
            tgt_v = Gf.Vec3d(*target)
            up_v = Gf.Vec3d(*up)
            if abs((tgt_v - eye_v).GetNormalized() * up_v.GetNormalized()) > 0.98:
                up_v = Gf.Vec3d(1.0, 0.0, 0.0)
            # Gf.Matrix4d.SetLookAt returns world->cam; inverse is cam->world (USD row-vector)
            gf_cam_to_world = Gf.Matrix4d().SetLookAt(eye_v, tgt_v, up_v).GetInverse()
            xf = UsdGeom.Xformable(cam_prim)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(gf_cam_to_world)
            T_w_cam_usd = np.array(gf_cam_to_world, dtype=np.float64).T
            T_base_cam = T_w_cam_usd @ np.diag([1.0, -1.0, -1.0, 1.0])
            return T_base_cam

        cam_path = f"{root_path}/SampleCam"
        cam_geom = UsdGeom.Camera.Define(stage, cam_path)
        cam_geom.CreateFocalLengthAttr(18.0)
        cam_geom.CreateHorizontalApertureAttr(20.955)
        cam_geom.CreateVerticalApertureAttr(15.716)
        cam_geom.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
        cam_prim = cam_geom.GetPrim()
        fx = W * 18.0 / 20.955
        fy = H * 18.0 / 15.716
        cx, cy = W / 2.0, H / 2.0

        rp = rep.create.render_product(cam_path, (W, H))
        rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        seg_ann = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
        for ann in (rgb_ann, depth_ann, seg_ann):
            ann.attach([rp.path])

        scenarios = [
            # full-trash-bag-tied.usd 는 Y-up (높이 0.79m) 이므로 X=+90° 회전해 Z-up 으로 세우고 0.45 스케일(~0.36m)
            # 1) 접근 거리·각도별 다중 시점 시퀀스 (Pre-Stop 1.4m 수평 -> 접근 45° -> 근접 60° -> 수직 85°)
            ("approach_far_140cm_15deg",  (0.75, 0.0, 0.0), (90.0, 0.0, 0.0),  (0.45, 0.45, 0.45), (-0.65, 0.0, 0.52), (0.75, 0.0, 0.16)),
            ("approach_mid_85cm_45deg",   (0.75, 0.0, 0.0), (90.0, 0.0, 0.0),  (0.45, 0.45, 0.45), (0.15,  0.0, 0.76), (0.75, 0.0, 0.16)),
            ("approach_close_60cm_60deg", (0.75, 0.0, 0.0), (90.0, 0.0, 0.0),  (0.45, 0.45, 0.45), (0.45,  0.0, 0.68), (0.75, 0.0, 0.16)),
            ("approach_close_75cm_85deg", (0.75, 0.0, 0.0), (90.0, 0.0, 0.0),  (0.45, 0.45, 0.45), (0.68,  0.0, 0.90), (0.75, 0.0, 0.16)),
            # 2) 누운 자세 비교 샘플
            ("sample_lying_oblique",      (0.82, 0.0, 0.12), (10.0, 0.0, 20.0), (0.45, 0.45, 0.45), (0.15, 0.0, 0.52), (0.82, 0.0, 0.12)),
        ]

        summary = []
        holder_path = f"{root_path}/BagHolder"
        for name, pos, rot_deg, scale, eye, target in scenarios:
            if stage.GetPrimAtPath(holder_path).IsValid():
                stage.RemovePrim(holder_path)
            holder = stage.DefinePrim(holder_path, "Xform")
            xf_api = UsdGeom.XformCommonAPI(holder)
            xf_api.SetTranslate(Gf.Vec3d(*pos))
            xf_api.SetRotate(Gf.Vec3f(*rot_deg), UsdGeom.XformCommonAPI.RotationOrderXYZ)
            xf_api.SetScale(Gf.Vec3f(*scale))

            bag_prim = stage.DefinePrim(f"{holder_path}/Bag", "Xform")
            bag_prim.GetReferences().AddReference(bag_usd)

            sem = Semantics.SemanticsAPI.Apply(bag_prim, "Semantics")
            sem.CreateSemanticTypeAttr("class")
            sem.CreateSemanticDataAttr("trash_bag")

            T_base_cam = set_cam_lookat(cam_prim, eye, target)
            await rep.orchestrator.step_async(rt_subframes=2)
            await rep.orchestrator.step_async(rt_subframes=4)

            rgb = rgb_ann.get_data()
            depth = depth_ann.get_data()
            seg_out = seg_ann.get_data()
            seg_data = seg_out["data"] if isinstance(seg_out, dict) else seg_out
            id_to_labels = seg_out.get("info", {}).get("idToLabels", {}) if isinstance(seg_out, dict) else {}
            bag_ids = [int(k) for k, v in id_to_labels.items() if "trash_bag" in str(v)]
            mask = np.isin(seg_data, bag_ids) if bag_ids else np.zeros((H, W), dtype=bool)

            gt_list = []
            for p in Usd.PrimRange(bag_prim):
                if p.IsA(UsdGeom.Mesh):
                    pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
                    if pts:
                        arr = np.array(pts, dtype=np.float64)
                        T_w_m = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), dtype=np.float64).T
                        gt_list.append(arr @ T_w_m[:3, :3].T + T_w_m[:3, 3])
            gt_pts = np.vstack(gt_list) if gt_list else np.zeros((0, 3))

            out_npz = os.path.join(out_dir, f"{name}.npz")
            np.savez_compressed(
                out_npz,
                rgb=rgb[..., :3].astype(np.uint8),
                depth_m=depth.astype(np.float32),
                mask=mask.astype(np.bool_),
                K=np.array([fx, 0, cx, 0, fy, cy, 0, 0, 1], dtype=np.float64),
                width=np.int32(W),
                height=np.int32(H),
                T_base_cam=T_base_cam,
                gt_pts_base=gt_pts.astype(np.float32),
            )
            summary.append(f"{name}: mask_px={int(mask.sum())} gt_pts={len(gt_pts)}")

        for ann in (rgb_ann, depth_ann, seg_ann):
            ann.detach([rp.path])
        rp.destroy()
        stage.RemovePrim(root_path)

        with open(status_path, "w") as f:
            f.write("OK\n" + "\n".join(summary))
    except Exception:
        with open(status_path, "w") as f:
            f.write("ERR\n" + traceback.format_exc())

asyncio.ensure_future(_capture_suite())
print("SUITE_STARTED")
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="10.10.0.2")
    parser.add_argument("--port", type=int, default=8226)
    args = parser.parse_args()

    res = exec_remote(REMOTE_SCRIPT, host=args.host, port=args.port)
    print(res.get("output", "").strip())

    for _ in range(15):
        time.sleep(1.5)
        st = exec_remote(
            'import os; p="/home/rokey/echo_trash/captures/isaac_samples/suite.status"; '
            'print(open(p).read() if os.path.exists(p) else "PENDING")',
            host=args.host,
            port=args.port,
        ).get("output", "").strip()
        if st != "PENDING":
            print(st)
            break

    if st.startswith("OK"):
        for name in (
            "approach_far_140cm_15deg",
            "approach_mid_85cm_45deg",
            "approach_close_60cm_60deg",
            "approach_close_75cm_85deg",
            "sample_lying_oblique",
        ):
            sz = pull_remote_file(
                f"/home/rokey/echo_trash/captures/isaac_samples/{name}.npz",
                str(REPO_ROOT / "captures" / "isaac_samples" / f"{name}.npz"),
                host=args.host,
                port=args.port,
            )
            print(f"PULLED {name}.npz ({sz} bytes)")


if __name__ == "__main__":
    main()
