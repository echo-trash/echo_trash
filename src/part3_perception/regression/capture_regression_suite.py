#!/usr/bin/env python3
"""Isaac Sim 원격 PC에서 부분 점군 회귀 테스트 샘플(에셋 × 자세 × 시점)을 캡처해 로컬로 가져옵니다.

각 샘플(.npz)에는 RGB / Depth / 마스크 / CameraInfo K / T_base_cam(광학 프레임) / GT 360° 메쉬 정점이 들어 있고,
`eval_partial_regression.py`가 같은 형식을 읽어 GT 상한선 대비 부분 점군 파지 결과를 평가합니다.

사용 예시:
  # 연결 확인용 소형 스위트 (4장)
  python3 src/part3_perception/regression/capture_regression_suite.py --host 10.10.0.2 --port 8226 --suite quick
  # 기본 스위트 (에셋 2 × 자세 5 × 시점 4 = 40장), 빈 스테이지에서 캡처
  python3 src/part3_perception/regression/capture_regression_suite.py --suite default --new-stage

주의:
  - 타임라인이 재생 중이면 강체 봉투가 움직이므로 중단(Stop) 상태에서만 캡처합니다.
  - `--new-stage` 없이 실행하면 현재 열린 스테이지에 /World/RegressionSuite 를 임시로 만들었다가 지웁니다.
    현재 씬의 다른 물체가 봉투를 가릴 수 있으므로 빈 스테이지(`--new-stage`)를 권장합니다
    (열린 씬의 저장 안 된 변경은 사라지니 주의).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from isaac_exec import DEFAULT_HOST, DEFAULT_PORT, exec_remote, pull_remote_file  # noqa: E402
from scenarios import SUITES  # noqa: E402

DEFAULT_REMOTE_REPO = "/home/rokey/echo_trash"

REMOTE_SCRIPT = r"""
import asyncio, json, math, os, traceback
import numpy as np
import omni.usd, omni.timeline
import omni.replicator.core as rep
from pxr import Gf, Semantics, Usd, UsdGeom, UsdLux

_CFG = json.loads(__CONFIG_JSON__)

async def _run_regression_capture():
    cfg = _CFG
    out_dir = cfg["remote_out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    status_path = os.path.join(out_dir, "suite.status")

    def _status(txt):
        with open(status_path, "w") as f:
            f.write(txt)

    rp = None
    anns = []
    root_path = "/World/RegressionSuite"
    stage = None
    try:
        if omni.timeline.get_timeline_interface().is_playing():
            raise RuntimeError("Timeline is playing. Stop the simulation before capturing.")
        if cfg["new_stage"]:
            await omni.usd.get_context().new_stage_async()
        stage = omni.usd.get_context().get_stage()
        if not stage.GetPrimAtPath("/World").IsValid():
            stage.DefinePrim("/World", "Xform")
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z) if cfg["new_stage"] else None
        stage_mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
        if stage.GetPrimAtPath(root_path).IsValid():
            stage.RemovePrim(root_path)
        stage.DefinePrim(root_path, "Xform")

        dome = UsdLux.DomeLight.Define(stage, f"{root_path}/DomeLight")
        dome.CreateIntensityAttr(800.0)
        floor = UsdGeom.Mesh.Define(stage, f"{root_path}/Floor")
        floor.CreatePointsAttr([(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

        W, H = cfg["image_wh"]
        cam_path = f"{root_path}/RegressionCam"
        cam_geom = UsdGeom.Camera.Define(stage, cam_path)
        cam_geom.CreateFocalLengthAttr(18.0)
        cam_geom.CreateHorizontalApertureAttr(20.955)
        cam_geom.CreateVerticalApertureAttr(20.955 * H / W)
        cam_geom.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
        cam_prim = cam_geom.GetPrim()
        fx = W * 18.0 / 20.955
        fy = H * 18.0 / (20.955 * H / W)
        cx, cy = W / 2.0, H / 2.0

        def set_cam_lookat(eye, target):
            eye_v, tgt_v, up_v = Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0)
            if abs((tgt_v - eye_v).GetNormalized() * up_v) > 0.98:
                up_v = Gf.Vec3d(1.0, 0.0, 0.0)
            gf_cam_to_world = Gf.Matrix4d().SetLookAt(eye_v, tgt_v, up_v).GetInverse()
            xf = UsdGeom.Xformable(cam_prim)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(gf_cam_to_world)
            T_w_cam_usd = np.array(gf_cam_to_world, dtype=np.float64).T
            return T_w_cam_usd @ np.diag([1.0, -1.0, -1.0, 1.0])   # USD 카메라 → 광학 프레임

        rp = rep.create.render_product(cam_path, (W, H))
        rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        seg_ann = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
        anns = [rgb_ann, depth_ann, seg_ann]
        for ann in anns:
            ann.attach([rp.path])

        purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]

        def world_range(prim):
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=False)
            return cache.ComputeWorldBound(prim).ComputeAlignedRange()

        def gt_points(prim):
            out = []
            for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                if not p.IsA(UsdGeom.Mesh):
                    continue
                if UsdGeom.Imageable(p).ComputePurpose() not in purposes:
                    continue
                pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
                if not pts:
                    continue
                arr = np.array(pts, dtype=np.float64)
                T = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64).T
                out.append(arr @ T[:3, :3].T + T[:3, 3])
            return (np.vstack(out) if out else np.zeros((0, 3))) * stage_mpu

        total = len(cfg["assets"]) * len(cfg["poses"]) * len(cfg["views"])
        done, summary = 0, []
        holder_path = f"{root_path}/BagHolder"
        bx, by = cfg["bag_xy"]

        for asset in cfg["assets"]:
            usd_abs = os.path.join(cfg["remote_repo"], asset["usd_rel_path"])
            if not os.path.isfile(usd_abs):
                raise FileNotFoundError(usd_abs)
            src_stage = Usd.Stage.Open(usd_abs)
            up_axis = str(UsdGeom.GetStageUpAxis(src_stage))
            asset_mpu = UsdGeom.GetStageMetersPerUnit(src_stage) or 1.0
            del src_stage
            upright = asset["upright_rot_deg"]
            if upright is None:
                upright = (90.0, 0.0, 0.0) if up_axis == "Y" else (0.0, 0.0, 0.0)
            scale = float(asset["scale"]) * asset_mpu / stage_mpu

            for pose in cfg["poses"]:
                if stage.GetPrimAtPath(holder_path).IsValid():
                    stage.RemovePrim(holder_path)
                holder = stage.DefinePrim(holder_path, "Xform")
                h_api = UsdGeom.XformCommonAPI(holder)
                h_api.SetRotate(Gf.Vec3f(*pose["rot_deg"]), UsdGeom.XformCommonAPI.RotationOrderXYZ)
                norm = stage.DefinePrim(f"{holder_path}/Upright", "Xform")
                n_api = UsdGeom.XformCommonAPI(norm)
                n_api.SetRotate(Gf.Vec3f(*upright), UsdGeom.XformCommonAPI.RotationOrderXYZ)
                n_api.SetScale(Gf.Vec3f(scale, scale, scale))
                bag = stage.DefinePrim(f"{holder_path}/Upright/Bag", "Xform")
                bag.GetReferences().AddReference(usd_abs)
                sem = Semantics.SemanticsAPI.Apply(bag, "Semantics")
                sem.CreateSemanticTypeAttr("class")
                sem.CreateSemanticDataAttr("trash_bag")

                # bbox 기준으로 바닥 접지(z_min=0) + XY 중심을 bag_xy 로 이동 (에셋 pivot 무관)
                r0 = world_range(bag)
                c0 = (r0.GetMin() + r0.GetMax()) * 0.5
                h_api.SetTranslate(Gf.Vec3d(bx - c0[0], by - c0[1], -r0.GetMin()[2]))
                r1 = world_range(bag)
                bmin = np.array(r1.GetMin(), dtype=np.float64) * stage_mpu
                bmax = np.array(r1.GetMax(), dtype=np.float64) * stage_mpu
                center = (bmin + bmax) * 0.5
                gt = gt_points(bag)

                for view in cfg["views"]:
                    el, az = math.radians(view["elev_deg"]), math.radians(view["azim_deg"])
                    horiz = view["range_m"] * math.cos(el)
                    eye = (center[0] - horiz * math.cos(az), center[1] - horiz * math.sin(az),
                           center[2] + view["range_m"] * math.sin(el))
                    T_base_cam = set_cam_lookat([v / stage_mpu for v in eye], [v / stage_mpu for v in center])
                    T_base_cam[:3, 3] *= stage_mpu
                    await rep.orchestrator.step_async(rt_subframes=2)
                    await rep.orchestrator.step_async(rt_subframes=4)

                    rgb = rgb_ann.get_data()
                    depth = depth_ann.get_data() * stage_mpu
                    seg_out = seg_ann.get_data()
                    seg_data = seg_out["data"] if isinstance(seg_out, dict) else seg_out
                    id_to_labels = seg_out.get("info", {}).get("idToLabels", {}) if isinstance(seg_out, dict) else {}
                    bag_ids = [int(k) for k, v in id_to_labels.items() if "trash_bag" in str(v)]
                    mask = np.isin(seg_data, bag_ids) if bag_ids else np.zeros((H, W), dtype=bool)

                    name = f"{asset['name']}__{pose['name']}__{view['name']}"
                    meta = {"asset": asset["name"], "pose": pose["name"], "view": view["name"],
                            "up_axis": up_axis, "upright_rot_deg": list(upright), "scale": scale,
                            "eye": list(map(float, eye)), "center": center.tolist(),
                            "bbox_min": bmin.tolist(), "bbox_max": bmax.tolist()}
                    np.savez_compressed(
                        os.path.join(out_dir, f"{name}.npz"),
                        rgb=rgb[..., :3].astype(np.uint8),
                        depth_m=depth.astype(np.float32),
                        mask=mask.astype(np.bool_),
                        K=np.array([fx, 0, cx, 0, fy, cy, 0, 0, 1], dtype=np.float64),
                        width=np.int32(W), height=np.int32(H),
                        T_base_cam=T_base_cam,
                        gt_pts_base=gt.astype(np.float32),
                        meta_json=np.array(json.dumps(meta)),
                    )
                    done += 1
                    ext = (bmax - bmin) * 100.0
                    summary.append(f"{name}: mask_px={int(mask.sum())} gt_pts={len(gt)} "
                                   f"bbox_cm={ext[0]:.1f}x{ext[1]:.1f}x{ext[2]:.1f} up={up_axis}")
                    _status(f"RUNNING {done}/{total}\n" + "\n".join(summary))

        _status(f"OK {done}/{total}\n" + "\n".join(summary))
    except Exception:
        _status("ERR\n" + traceback.format_exc())
    finally:
        for ann in anns:
            try:
                ann.detach([rp.path])
            except Exception:
                pass
        if rp is not None:
            try:
                rp.destroy()
            except Exception:
                pass
        if stage is not None and not cfg["keep_scene"] and stage.GetPrimAtPath(root_path).IsValid():
            stage.RemovePrim(root_path)

asyncio.ensure_future(_run_regression_capture())
print("REGRESSION_CAPTURE_STARTED")
"""


def _remote_status(path: str, host: str, port: int) -> str:
    res = exec_remote(
        f"import os; p={path!r}; print(open(p).read() if os.path.exists(p) else 'PENDING')",
        host=host,
        port=port,
    )
    return (res.get("output") or "").strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=DEFAULT_HOST, help="Isaac Sim host (env: ISAAC_HOST)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="Isaac Sim VS Code port (env: ISAAC_PORT)")
    ap.add_argument("--suite", default="default", choices=sorted(SUITES))
    ap.add_argument("--remote-repo", default=DEFAULT_REMOTE_REPO, help="원격 PC의 echo_trash 저장소 경로")
    ap.add_argument("--out", default=None, help="로컬 저장 폴더 (기본: captures/regression/<suite>)")
    ap.add_argument("--new-stage", action="store_true", help="빈 스테이지를 새로 열고 캡처 (권장)")
    ap.add_argument("--keep-scene", action="store_true", help="캡처 후 /World/RegressionSuite 를 남김 (디버그)")
    ap.add_argument("--timeout", type=float, default=600.0, help="전체 캡처 대기 시간 (s)")
    ap.add_argument("--pull-only", action="store_true", help="캡처 없이 원격 결과만 다시 가져옴")
    args = ap.parse_args()

    suite = SUITES[args.suite]()
    remote_out = f"{args.remote_repo.rstrip('/')}/captures/regression/{suite.name}"
    local_out = Path(args.out) if args.out else REPO_ROOT / "captures" / "regression" / suite.name
    status_path = f"{remote_out}/suite.status"

    if not args.pull_only:
        cfg = suite.to_dict()
        cfg.update(
            remote_repo=args.remote_repo,
            remote_out_dir=remote_out,
            new_stage=bool(args.new_stage),
            keep_scene=bool(args.keep_scene),
        )
        # 이전 status 제거 후 시작
        exec_remote(f"import os; p={status_path!r}; os.path.exists(p) and os.remove(p)", host=args.host, port=args.port)
        code = REMOTE_SCRIPT.replace("__CONFIG_JSON__", repr(json.dumps(cfg)))
        res = exec_remote(code, host=args.host, port=args.port)
        if res.get("status") != "ok":
            print(f"[ERROR] {res.get('ename')}: {res.get('evalue')}", file=sys.stderr)
            return 1
        print((res.get("output") or "").strip(), f"({len(suite.sample_names())} samples)")

        t0, last = time.time(), ""
        while True:
            time.sleep(2.0)
            st = _remote_status(status_path, args.host, args.port)
            head = st.splitlines()[0] if st else ""
            if head != last:
                print(f"[{time.time() - t0:5.0f}s] {head}")
                last = head
            if head.startswith("OK") or head.startswith("ERR"):
                break
            if time.time() - t0 > args.timeout:
                print("[ERROR] timeout waiting for capture", file=sys.stderr)
                return 1
        print(st)
        if head.startswith("ERR"):
            return 1

    local_out.mkdir(parents=True, exist_ok=True)
    pulled = []
    for name in suite.sample_names():
        size = pull_remote_file(f"{remote_out}/{name}.npz", str(local_out / f"{name}.npz"), host=args.host, port=args.port)
        pulled.append(name)
        print(f"PULLED {name}.npz ({size / 1024:.0f} KB)")

    manifest = {
        "suite": suite.to_dict(),
        "samples": pulled,
        "source": {"host": args.host, "port": args.port, "remote_dir": remote_out},
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (local_out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"MANIFEST: {local_out / 'manifest.json'}")
    print(f"NEXT: python3 src/part3_perception/regression/eval_partial_regression.py {local_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
