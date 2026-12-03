#!/usr/bin/env python3
"""Render 6 extreme-case boundary preview samples for v2 Spatial Prior review.

Leaves v1 `replicator_collector.py` untouched. Uses measured USD BBoxCache widths
to visualize exact 5% surface overlap, min/max scales (bag 20~40cm, box 20~50cm,
bike ±10%), wall-parallel alignment, and zone-edge fallen poses.

Run with Isaac Sim Python (headless):
  /home/rokey/isaacsim/python.sh \
    src/echo_trash_perception/echo_trash_perception/dataset/preview_extremes.py \
    --out datasets/v2_extreme_preview --max-overlap-ratio 0.05
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from echo_trash_perception.dataset.replicator_collector import (
    DOOR_ZONES,
    PROP_ASSETS,
    SCENE_USD_REL,
    _euler_xyz_to_quat_wxyz,
    _look_at_quat_wxyz,
)
from echo_trash_perception.dataset.spatial_prior import (
    BIKE_COLOR_VARIANTS,
    EXTREME_PREVIEW_SPECS,
    SpatialPriorConfig,
    place_adjacent_at_overlap,
    scale_for_target_width,
)


def run_extreme_preview(
    out_dir: Path,
    cfg: SpatialPriorConfig,
    width: int = 640,
    height: int = 480,
    rt_subframes: int = 4,
) -> Path:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": width, "height": height})
    try:
        import cv2
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, Semantics, Usd, UsdGeom, UsdLux

        out_dir.mkdir(parents=True, exist_ok=True)
        scene_path = _REPO_ROOT / SCENE_USD_REL
        ctx = omni.usd.get_context()
        ctx.open_stage(str(scene_path))
        app.update()
        stage = ctx.get_stage()

        def _set_semantics(prim, label: str) -> None:
            sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
            sem.CreateSemanticTypeAttr().Set("class")
            sem.CreateSemanticDataAttr().Set(label)

        def _set_xform(prim, pos_xyz, quat_wxyz=(1.0, 0.0, 0.0, 0.0), scale_xyz=(1.0, 1.0, 1.0)) -> None:
            xf = UsdGeom.Xformable(prim)
            ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
            t_op = ops.get("xformOp:translate") or xf.AddTranslateOp()
            o_op = ops.get("xformOp:orient") or xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            s_op = ops.get("xformOp:scale") or xf.AddScaleOp()
            t_op.Set(Gf.Vec3d(*[float(v) for v in pos_xyz]))
            o_op.Set(Gf.Quatd(float(quat_wxyz[0]), Gf.Vec3d(*[float(v) for v in quat_wxyz[1:]])))
            s_op.Set(Gf.Vec3d(*[float(v) for v in scale_xyz]))

        def _hide(prim) -> None:
            _set_xform(prim, (0.0, 0.0, -10.0), (1.0, 0.0, 0.0, 0.0), (0.001, 0.001, 0.001))

        def _disable_rigid_bodies(root_prim) -> None:
            from pxr import UsdPhysics
            for p in Usd.PrimRange(root_prim):
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr().Set(False)
                attr = p.GetAttribute("physics:rigidBodyEnabled")
                if attr.IsValid():
                    attr.Set(False)

        def _spawn_ref(prim_path: str, rel_asset: str, class_name: str):
            wrapper = stage.DefinePrim(prim_path, "Xform")
            child = stage.DefinePrim(f"{prim_path}/Asset", "Xform")
            child.GetReferences().AddReference(str(_REPO_ROOT / rel_asset))
            _set_semantics(wrapper, class_name)
            _set_semantics(child, class_name)
            _disable_rigid_bodies(wrapper)
            return wrapper

        def _measure_unit_xy_width(prim) -> float:
            _set_xform(prim, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
            app.update()
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            bb = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if bb.IsEmpty():
                return 0.30
            sz = bb.GetMax() - bb.GetMin()
            return float(max(sz[0], sz[1]))

        # Hide pre-existing static fire extinguishers in corridor_env.usd so each door has exactly 1
        n_hidden_ext = 0
        for p in stage.Traverse():
            ps = str(p.GetPath())
            if "/SDG_Preview" in ps:
                continue
            if "extinguisher" in ps.lower() and p.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(p).MakeInvisible()
                n_hidden_ext += 1
        print(f"[PREVIEW] Hidden {n_hidden_ext} static extinguisher prim(s) in corridor_env.usd", flush=True)

        # Spawn pool: 1 bag, 3 single parcel boxes (cube + flat SimReady USDs), 1 extinguisher, 1 bicycle
        single_box_rels = [
            "assets/props/parcel_box_cube/box_cube_a09/simready_usd/sm_box_cube_a09_01.usd",
            "assets/props/parcel_box_flat/box_flat_a06/simready_usd/sm_box_flat_a06_01.usd",
        ]
        bag_p = _spawn_ref("/World/SDG_Preview/Bag_0", PROP_ASSETS["trash_bag"][0], "trash_bag")
        box_ps = [
            _spawn_ref(f"/World/SDG_Preview/Box_{i}", single_box_rels[i % len(single_box_rels)], "parcel_box")
            for i in range(3)
        ]
        ext_p = _spawn_ref("/World/SDG_Preview/Ext_0", PROP_ASSETS["fire_extinguisher"][0], "fire_extinguisher")
        bike_p = _spawn_ref("/World/SDG_Preview/Bike_0", PROP_ASSETS["bicycle"][0], "bicycle")

        # Measure true unit XY widths from USD BBoxCache
        w_bag_unit = _measure_unit_xy_width(bag_p)
        w_box_units = [_measure_unit_xy_width(bp) for bp in box_ps]
        w_ext_unit = _measure_unit_xy_width(ext_p)
        w_bike_unit = _measure_unit_xy_width(bike_p)
        print(
            f"[PREVIEW] Unit XY widths (m): bag={w_bag_unit:.3f}, box_cube={w_box_units[0]:.3f}, "
            f"box_flat={w_box_units[1]:.3f}, ext={w_ext_unit:.3f}, bike={w_bike_unit:.3f}",
            flush=True,
        )

        # Camera + exact Arm AMR C-shaped gripper rig + light
        cam = UsdGeom.Camera.Define(stage, "/World/SDG_PreviewCam")
        cam.CreateFocalLengthAttr(1.93)
        cam.CreateHorizontalApertureAttr(3.896)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))

        gripper_prim = UsdGeom.Xform.Define(stage, "/World/SDG_PreviewCam/GripperRig").GetPrim()
        grip_dir = _REPO_ROOT / "assets/robots/grippers/2fgp20_custom"
        R_cam_grip = [
            (0.0, 0.1736, -0.9848, 0.0),
            (-1.0, 0.0, 0.0, 0.0),
            (0.0, 0.9848, 0.1736, 0.0),
        ]
        for pname, ppath, t_row in (
            ("HousingCAD", grip_dir / "2FGP20_original_cad.usd", (-0.0115, -0.1306, 0.0785, 1.0)),
            ("FingerLeft", grip_dir / "2fgp20_curved_finger_left.usd", (-0.0715, -0.1306, 0.0785, 1.0)),
            ("FingerRight", grip_dir / "2fgp20_curved_finger.usd", (0.0485, -0.1306, 0.0785, 1.0)),
        ):
            if ppath.is_file():
                cp = stage.DefinePrim(f"/World/SDG_PreviewCam/GripperRig/{pname}", "Xform")
                cp.GetReferences().AddReference(str(ppath))
                UsdGeom.Xformable(cp).AddTransformOp().Set(Gf.Matrix4d(*R_cam_grip[0], *R_cam_grip[1], *R_cam_grip[2], *t_row))
        _disable_rigid_bodies(gripper_prim)

        dr_light = UsdLux.SphereLight.Define(stage, "/World/SDG_PreviewLight")
        dr_light.CreateRadiusAttr(0.25)
        dr_light.CreateIntensityAttr(15000.0)
        app.update()

        rp = rep.create.render_product("/World/SDG_PreviewCam", (width, height))
        rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_ann.attach([rp])
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=2)

        FLOOR_Z = 0.010
        # full-trash-bag-tied.usd is Y-up: X width = 0.550m, Y height = 0.791m
        w_bag_diam = 0.550

        def _ground_to_floor(prim, pos_xy, quat_wxyz, scale_xyz) -> None:
            _set_xform(prim, (pos_xy[0], pos_xy[1], 0.20), quat_wxyz, scale_xyz)
            app.update()
            gc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            bb = gc.ComputeWorldBound(prim).ComputeAlignedRange()
            if not bb.IsEmpty():
                min_z = float(bb.GetMin()[2])
                _set_xform(prim, (pos_xy[0], pos_xy[1], 0.20 + (FLOOR_Z - min_z)), quat_wxyz, scale_xyz)

        def _tint_prim(prim, rgb_01: Tuple[float, float, float]) -> None:
            for p in Usd.PrimRange(prim):
                if p.IsA(UsdGeom.Gprim):
                    UsdGeom.Gprim(p).CreateDisplayColorAttr([Gf.Vec3f(*rgb_01)])

        def _place_cam(view: str, focus_xy: np.ndarray, inward: np.ndarray, side: np.ndarray, lat_off: float = 0.0, roll_deg: float = 0.0) -> None:
            if view == "topdown":
                cpos = np.array([focus_xy[0] + inward[0] * 0.14 + side[0] * lat_off, focus_xy[1] + inward[1] * 0.14 + side[1] * lat_off, 0.90])
                tpos = np.array([focus_xy[0], focus_xy[1], 0.14])
            elif view == "tilted":
                cpos = np.array([focus_xy[0] + inward[0] * 0.55 + side[0] * lat_off, focus_xy[1] + inward[1] * 0.55 + side[1] * lat_off, 0.68])
                tpos = np.array([focus_xy[0], focus_xy[1], 0.16])
            else:  # scan
                cpos = np.array([focus_xy[0] + inward[0] * 1.15 + side[0] * lat_off, focus_xy[1] + inward[1] * 1.15 + side[1] * lat_off, 0.88])
                tpos = np.array([focus_xy[0], focus_xy[1], 0.20])
            q = _look_at_quat_wxyz(cpos, tpos, roll_deg=roll_deg)
            _set_xform(cam.GetPrim(), cpos, q, (1.0, 1.0, 1.0))
            _set_xform(dr_light.GetPrim(), (focus_xy[0] + inward[0] * 0.4, focus_xy[1] + inward[1] * 0.4, 2.3))

        tiles: List[np.ndarray] = []
        ov = cfg.max_overlap_ratio

        for spec in EXTREME_PREVIEW_SPECS:
            sid = str(spec["id"])
            title = str(spec["title"])
            door = str(spec["door"])
            view = str(spec["view"])
            zone_xy = np.array(DOOR_ZONES[door][0], dtype=float)
            inward = np.array(DOOR_ZONES[door][1], dtype=float)
            side = np.array([-inward[1], inward[0]], dtype=float)

            _hide(bag_p)
            for bp in box_ps:
                _hide(bp)
            _hide(ext_p)
            _hide(bike_p)

            focus_xy = zone_xy.copy()
            r_ext = 0.5 * w_ext_unit * 1.35
            lat_off, roll_deg = 0.0, 0.0

            if sid == "01_overlap_5pct_bag_ext":
                # Bag(40cm, Y-up standing rx=90 tilted 20deg toward Ext) at 5% overlap, oblique side-left view
                ext_xy = zone_xy + side * 0.34 + inward * 0.08
                _ground_to_floor(ext_p, ext_xy, _euler_xyz_to_quat_wxyz(0, 0, 20), (1, 1, 1))
                s_bag = scale_for_target_width(w_bag_diam, 0.40)
                r_bag = 0.20
                bag_xy = place_adjacent_at_overlap(ext_xy, r_ext, r_bag, -side, overlap_ratio=ov)
                lean_yaw = math.degrees(math.atan2(side[1], side[0]))
                _ground_to_floor(bag_p, bag_xy, _euler_xyz_to_quat_wxyz(70, 0, lean_yaw), (s_bag, s_bag, s_bag))
                focus_xy = 0.5 * (ext_xy + bag_xy)
                view, lat_off, roll_deg = "tilted", -0.35, -12.0

            elif sid == "02_overlap_5pct_bag_box":
                # Bag(35cm, STANDING rx=90) leaning on single Box(50cm) at 5% overlap, rolled topdown (+45 deg)
                s_box = scale_for_target_width(w_box_units[0], 0.50)
                r_box = 0.25 * 1.35
                box_xy = zone_xy + side * 0.34 + inward * 0.16
                _ground_to_floor(box_ps[0], box_xy, _euler_xyz_to_quat_wxyz(0, 0, 12), (s_box, s_box, s_box))
                s_bag = scale_for_target_width(w_bag_diam, 0.35)
                r_bag = 0.175
                bag_xy = place_adjacent_at_overlap(box_xy, r_box, r_bag, -side, overlap_ratio=ov)
                _ground_to_floor(bag_p, bag_xy, _euler_xyz_to_quat_wxyz(90, 0, 25), (s_bag, s_bag, s_bag))
                focus_xy = 0.5 * (box_xy + bag_xy)
                view, lat_off, roll_deg = "topdown", 0.10, 45.0

            elif sid == "03_scale_min_bag_3box_spread":
                # Min scale: Bag(30cm, STANDING rx=90) + 2x Box(20cm) spread, side-right tilted view
                s_bag = scale_for_target_width(w_bag_diam, 0.30)
                _ground_to_floor(bag_p, zone_xy + inward * 0.08, _euler_xyz_to_quat_wxyz(90, 0, 30), (s_bag, s_bag, s_bag))
                offsets = [(-0.42, 0.12), (0.40, 0.16)]
                for i, (ds, di) in enumerate(offsets):
                    s_box = scale_for_target_width(w_box_units[i], 0.20)
                    bxy = zone_xy + side * ds + inward * di
                    _ground_to_floor(box_ps[i], bxy, _euler_xyz_to_quat_wxyz(0, 0, i * 15), (s_box, s_box, s_box))
                view, lat_off, roll_deg = "tilted", 0.35, 10.0

            elif sid == "04_scale_max_bag_3box_cluster":
                # Max scale: Bag(40cm, FALLEN rx=0 properly grounded to z=0.01!) + 2x Box(50cm), rolled topdown (-60 deg)
                s_bag = scale_for_target_width(w_bag_diam, 0.40)
                bag_xy = zone_xy - side * 0.22 + inward * 0.12
                _ground_to_floor(bag_p, bag_xy, _euler_xyz_to_quat_wxyz(0, 0, 35), (s_bag, s_bag, s_bag))
                r_box = 0.25 * 1.35
                b0 = zone_xy + side * 0.38 + inward * 0.18
                b1 = place_adjacent_at_overlap(b0, r_box, r_box, inward, overlap_ratio=ov)
                for i, bxy in enumerate((b0, b1)):
                    s_box = scale_for_target_width(w_box_units[i], 0.50)
                    _ground_to_floor(box_ps[i], bxy, _euler_xyz_to_quat_wxyz(0, 0, 5 * i), (s_box, s_box, s_box))
                focus_xy = zone_xy + side * 0.08 + inward * 0.18
                view, lat_off, roll_deg = "topdown", -0.10, -60.0

            elif sid == "05_bike_max_scale_color":
                # Bike(1.65m * 1.10, closer side=0.55m so full frame+wheels clearly in scan view, zero wall clip) + Ext + Bag(35cm)
                s_bag = scale_for_target_width(w_bag_diam, 0.35)
                _ground_to_floor(bag_p, zone_xy - side * 0.10 + inward * 0.06, _euler_xyz_to_quat_wxyz(90, 0, 0), (s_bag, s_bag, s_bag))
                ext_xy = zone_xy - side * 0.48 + inward * 0.06
                _ground_to_floor(ext_p, ext_xy, _euler_xyz_to_quat_wxyz(0, 0, 0), (1, 1, 1))
                s_bike = scale_for_target_width(w_bike_unit, 1.65) * 1.10
                bike_xy = zone_xy + side * 0.55 + inward * 0.36
                corridor_yaw = math.degrees(math.atan2(side[1], side[0])) + 5.0
                _tint_prim(bike_p, BIKE_COLOR_VARIANTS[0])
                _ground_to_floor(bike_p, bike_xy, _euler_xyz_to_quat_wxyz(90, 0, corridor_yaw), (s_bike, s_bike, s_bike))
                focus_xy = zone_xy + side * 0.25 + inward * 0.18
                view, lat_off, roll_deg = "scan", 0.20, 0.0

            elif sid == "06_bag_fallen_zone_overflow":
                # Bag(35cm, FALLEN rx=0, properly grounded at z=0.01 — ZERO floor cut!) + Ext, low oblique view
                s_bag = scale_for_target_width(w_bag_diam, 0.35)
                bag_xy = zone_xy + side * 0.18 + inward * 0.24
                _ground_to_floor(bag_p, bag_xy, _euler_xyz_to_quat_wxyz(0, 0, 55), (s_bag, s_bag, s_bag))
                ext_xy = zone_xy - side * 0.42 + inward * 0.10
                _ground_to_floor(ext_p, ext_xy, _euler_xyz_to_quat_wxyz(0, 0, 0), (1, 1, 1))
                focus_xy = bag_xy
                view, lat_off, roll_deg = "tilted", -0.25, 8.0

            _place_cam(view, focus_xy, inward, side, lat_off=lat_off, roll_deg=roll_deg)
            rep.orchestrator.step(rt_subframes=rt_subframes)
            rgba = rgb_ann.get_data()
            rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.rectangle(bgr, (0, 0), (width, 32), (20, 20, 20), -1)
            cv2.putText(bgr, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(out_dir / f"{sid}.png"), bgr)
            tiles.append(cv2.resize(bgr, (480, 360)))
            print(f"[PREVIEW] Saved {sid}.png", flush=True)

        # Assemble 2x3 contact sheet
        row0 = np.hstack(tiles[:3])
        row1 = np.hstack(tiles[3:6])
        grid = np.vstack([row0, row1])
        grid_path = out_dir / "extreme_preview_grid.png"
        cv2.imwrite(str(grid_path), grid)
        print(f"[PREVIEW] DONE -> {grid_path}", flush=True)
        return grid_path
    finally:
        app.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render v2 extreme-case boundary preview samples")
    parser.add_argument("--out", type=Path, default=Path("datasets/v2_extreme_preview"))
    parser.add_argument("--max-overlap-ratio", type=float, default=0.05)
    parser.add_argument("--rt-subframes", type=int, default=4)
    args = parser.parse_args()
    cfg = SpatialPriorConfig(max_overlap_ratio=args.max_overlap_ratio)
    run_extreme_preview(args.out.resolve(), cfg=cfg, rt_subframes=args.rt_subframes)


if __name__ == "__main__":
    main()
