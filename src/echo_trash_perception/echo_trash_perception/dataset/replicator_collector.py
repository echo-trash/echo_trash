#!/usr/bin/env python3
"""Isaac Sim Headless Replicator Synthetic Dataset Collector for Echo Trash.

Generates a multi-viewpoint, clutter-tiered wrist-camera dataset with pixel-accurate
instance segmentation masks exported simultaneously to:
  - COCO Instance Segmentation (for RF-DETR-Seg)
  - Ultralytics YOLO-Seg polygons + data.yaml (for YOLOv8n / YOLO11n / YOLO26n)
  - Bit-packed Truth NPZ + manifest JSON (for unified sliced benchmark evaluation)

Run with Isaac Sim Python (headless):
  /home/jsb/isaacsim/python.sh \
    src/echo_trash_perception/echo_trash_perception/dataset/replicator_collector.py \
    --out datasets/wrist_v1 --num-frames 150 --seed 42
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Ensure echo_trash_perception is importable under Isaac Sim Python 3.11
_PKG_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from echo_trash_perception.dataset.format_converter import export_dual_dataset
from echo_trash_perception.dataset.schema import (
    CLASS_NAMES,
    BagPose,
    ClutterTier,
    SampleMeta,
    ViewType,
)
from echo_trash_perception.dataset.spatial_prior import (
    BIKE_COLOR_VARIANTS,
    SpatialPriorConfig,
    place_adjacent_at_overlap,
    sample_xy_with_overlap,
    scale_for_target_width,
)
from echo_trash_perception.dataset.split_manager import stratified_group_split

# ---------------------------------------------------------------------------
# Corridor anchor zones (identical to mission_runner / corridor_env.usd)
# Each entry: (zone_center_xy, corridor_inward_unit_xy)
# ---------------------------------------------------------------------------
DOOR_ZONES: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {
    "Door_1_North": ((-2.874, -0.497), (0.0, -1.0)),
    "Door_2_South": ((-3.057, -2.870), (0.0, 1.0)),
    "Door_3_West": ((-8.181, -2.353), (1.0, 0.0)),
}

# Relative asset paths (resolved from REPO_ROOT — no hardcoded user paths)
SCENE_USD_REL = "assets/scenes/corridor_env/corridor_env.usd"
SCENE_USD_V3_REL = "assets/scenes/changro_map/changro_map.usd"

# v3 Medium-Strong Domain Randomization palettes (keeps ~35% changro_map white + 65% distinct realistic tones
# to break wall/floor/door/extinguisher color shortcuts without looking cartoon-like)
V3_WALL_PALETTE = [
    (0.84, 0.84, 0.82),  # warm white (default changro_map)
    (0.88, 0.85, 0.78),  # ivory cream
    (0.76, 0.64, 0.48),  # warm sand / beige-brown (hard negative vs parcel_box / brown door)
    (0.58, 0.68, 0.62),  # muted sage green (hard negative vs Tray green)
    (0.56, 0.63, 0.75),  # cool slate blue-gray
    (0.42, 0.43, 0.46),  # medium charcoal gray (shadow / dark corridor)
    (0.74, 0.56, 0.54),  # dusty terracotta / muted rose (hard negative vs fire_extinguisher red)
]
V3_FLOOR_PALETTE = [
    (0.92, 0.92, 0.91),  # bright corridor tile (default)
    (0.72, 0.63, 0.50),  # warm wood / sand tile
    (0.55, 0.56, 0.58),  # concrete gray
    (0.60, 0.65, 0.70),  # cool slate tile
    (0.38, 0.40, 0.43),  # dark tile
]
V3_LIGHT_TINTS = [
    (1.00, 0.84, 0.68),  # 2700K warm amber
    (1.00, 0.93, 0.84),  # 3500K soft warm
    (1.00, 1.00, 1.00),  # 4500K neutral
    (0.84, 0.92, 1.00),  # 6500K cool daylight
]
PROP_ASSETS = {
    "trash_bag": [
        "assets/props/full_trash_bag_tied/full-trash-bag-tied.usd",
    ],
    "parcel_box": [
        "assets/props/cardboard_boxes/cardboard_boxes.glb",
    ],
    "parcel_box_single": [
        "assets/props/parcel_box_cube/box_cube_a09/simready_usd/sm_box_cube_a09_01.usd",
        "assets/props/parcel_box_flat/box_flat_a06/simready_usd/sm_box_flat_a06_01.usd",
    ],
    "fire_extinguisher": [
        "assets/props/korean_fire_extinguisher_01/korean_fire_extinguisher_01_1k.usdc",
    ],
    "bicycle": [
        "assets/props/bicycle/bicycle.glb",
    ],
}
GRIPPER_USD_REL = "assets/robots/grippers/2fgp20_custom/2fgp20_curved_gripper.usd"

# Target distributions (ADR-1 / Tiered Clutter & Operational Envelope)
VIEW_WEIGHTS = [
    (ViewType.SCAN.value, 0.30),
    (ViewType.TOPDOWN.value, 0.40),
    (ViewType.TILTED.value, 0.30),
]
TIER_WEIGHTS = [
    (ClutterTier.TIER0_ISOLATED.value, 0.25),
    (ClutterTier.TIER1_DISTRACTOR.value, 0.30),
    (ClutterTier.TIER2_OCCLUSION.value, 0.30),
    (ClutterTier.TIER3_EMPTY.value, 0.15),
]
TIER_WEIGHTS_V2 = [
    (ClutterTier.TIER0_ISOLATED.value, 0.40),
    (ClutterTier.TIER1_DISTRACTOR.value, 0.30),
    (ClutterTier.TIER2_OCCLUSION.value, 0.15),
    (ClutterTier.TIER3_EMPTY.value, 0.15),
]


def _weighted_choice(rng: random.Random, items: List[Tuple[str, float]]) -> str:
    r = rng.random()
    acc = 0.0
    for val, w in items:
        acc += w
        if r <= acc:
            return val
    return items[-1][0]


def _euler_xyz_to_quat_wxyz(rx_deg: float, ry_deg: float, rz_deg: float) -> Tuple[float, float, float, float]:
    """Convert extrinsic XYZ Euler angles (deg) to (w, x, y, z) quaternion."""
    cx, sx = math.cos(math.radians(rx_deg) * 0.5), math.sin(math.radians(rx_deg) * 0.5)
    cy, sy = math.cos(math.radians(ry_deg) * 0.5), math.sin(math.radians(ry_deg) * 0.5)
    cz, sz = math.cos(math.radians(rz_deg) * 0.5), math.sin(math.radians(rz_deg) * 0.5)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return (w, x, y, z)


def _look_at_quat_wxyz(
    cam_pos: np.ndarray,
    target_pos: np.ndarray,
    roll_deg: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Build USD camera orientation (camera looks along -Z, +Y up) pointing at target."""
    forward = target_pos - cam_pos
    dist = float(np.linalg.norm(forward))
    if dist < 1e-6:
        forward = np.array([0.0, 0.0, -1.0])
    else:
        forward = forward / dist
    z_axis = -forward

    # Choose stable world-up reference (handles pure top-down where forward || -Z)
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(z_axis, world_up))) > 0.95:
        world_up = np.array([1.0, 0.0, 0.0])

    x_axis = np.cross(world_up, z_axis)
    x_axis /= max(1e-6, float(np.linalg.norm(x_axis)))
    y_axis = np.cross(z_axis, x_axis)

    # Apply in-plane camera roll (simulates 0-360 deg wrist / top-down yaw rotation)
    rad = math.radians(roll_deg)
    cr, sr = math.cos(rad), math.sin(rad)
    x_rot = cr * x_axis + sr * y_axis
    y_rot = -sr * x_axis + cr * y_axis

    R = np.column_stack([x_rot, y_rot, z_axis])  # 3x3 rotation matrix
    # Convert 3x3 rotation matrix to (w, x, y, z) quaternion
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return (float(w), float(x), float(y), float(z))


def _save_gt_sanity_grid(
    out_path: Path,
    raw_images: Dict[str, np.ndarray],
    raw_instances: Dict[str, List[Tuple[str, np.ndarray]]],
    metas: List[SampleMeta],
    max_tiles: int = 12,
) -> None:
    """Save a visual sanity-check grid of collected RGB + GT instance masks."""
    import cv2

    palette = {
        "trash_bag": (80, 230, 80),
        "parcel_box": (60, 180, 255),
        "fire_extinguisher": (60, 60, 255),
        "bicycle": (255, 180, 60),
    }
    step = max(1, len(metas) // max_tiles)
    chosen = metas[::step][:max_tiles]
    tiles = []
    tw, th = 320, 240
    for m in chosen:
        bgr = cv2.cvtColor(raw_images[m.sample_id], cv2.COLOR_RGB2BGR)
        vis = bgr.copy()
        for cname, mask in raw_instances.get(m.sample_id, []):
            col = palette.get(cname, (200, 200, 80))
            vis[mask] = (vis[mask] * 0.50 + np.array(col, dtype=np.float32) * 0.50).astype(np.uint8)
            ys, xs = np.where(mask)
            if len(xs) > 0:
                cv2.rectangle(vis, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), col, 2)
        vis = cv2.resize(vis, (tw, th))
        cv2.rectangle(vis, (0, 0), (tw, 22), (0, 0, 0), -1)
        label = f"{m.view_type} | {m.clutter_tier.split('_')[0]} | {m.bag_pose} ({m.n_bags})"
        cv2.putText(vis, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        tiles.append(vis)

    cols = 4
    rows = math.ceil(len(tiles) / cols)
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def collect_dataset(
    out_dir: Path,
    num_frames: int = 150,
    width: int = 640,
    height: int = 480,
    seed: int = 42,
    rt_subframes: int = 4,
    profile: str = "v1",
    max_overlap_ratio: float = 0.05,
    bike_prob: float = 0.15,
    frames_per_group: int = 0,
    max_view_dot: float = 0.92,
) -> None:
    """Launch Headless Isaac Sim + Replicator and collect dual-format wrist dataset."""
    from isaacsim import SimulationApp

    prior_cfg = SpatialPriorConfig(max_overlap_ratio=max_overlap_ratio, bike_prob=bike_prob)
    app = SimulationApp({"headless": True, "width": width, "height": height})
    try:
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, Sdf, Semantics, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)

        is_v2_plus = profile in ("v2", "v3")
        scene_usd = _REPO_ROOT / (SCENE_USD_V3_REL if profile == "v3" else SCENE_USD_REL)
        if not scene_usd.is_file():
            raise FileNotFoundError(f"Scene USD not found: {scene_usd}")
        print(f"[SDG] Opening scene ({profile}): {scene_usd}", flush=True)
        omni.usd.get_context().open_stage(str(scene_usd))
        app.update()
        stage = omni.usd.get_context().get_stage()

        # v3: spawn safety-yellow dashed zone markers (matching nav_spawn_bag.py) as background negatives
        v3_wall_shaders = []
        v3_floor_shaders = []
        v3_scene_lights = []
        if profile == "v3":
            zone_mat = UsdShade.Material.Define(stage, "/World/SDG_Zones/ZoneMat")
            zone_sh = UsdShade.Shader.Define(stage, "/World/SDG_Zones/ZoneMat/S")
            zone_sh.CreateIdAttr("UsdPreviewSurface")
            zone_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.95, 0.76, 0.08))
            zone_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
            zone_mat.CreateSurfaceOutput().ConnectToSource(zone_sh.ConnectableAPI(), "surface")
            half_z = 0.25
            dash_len, dash_w, dash_h = 0.065, 0.024, 0.004
            for dname, (zxy, _) in DOOR_ZONES.items():
                UsdGeom.Xform.Define(stage, f"/World/SDG_Zones/{dname}")
                idx_d = 0
                for side_i in range(4):
                    for k in range(5):
                        t = -half_z + (k + 0.5) * (2 * half_z / 5.0)
                        if side_i == 0:
                            px, py, sx, sy = zxy[0] + t, zxy[1] - half_z, dash_len, dash_w
                        elif side_i == 1:
                            px, py, sx, sy = zxy[0] + t, zxy[1] + half_z, dash_len, dash_w
                        elif side_i == 2:
                            px, py, sx, sy = zxy[0] - half_z, zxy[1] + t, dash_w, dash_len
                        else:
                            px, py, sx, sy = zxy[0] + half_z, zxy[1] + t, dash_w, dash_len
                        cb = UsdGeom.Cube.Define(stage, f"/World/SDG_Zones/{dname}/d_{idx_d:02d}")
                        cb.CreateSizeAttr(1.0)
                        xf = UsdGeom.Xformable(cb.GetPrim())
                        xf.AddTranslateOp().Set(Gf.Vec3d(px, py, 0.013))
                        xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, dash_h))
                        UsdShade.MaterialBindingAPI.Apply(cb.GetPrim()).Bind(zone_mat)
                        idx_d += 1
            for spath, attr_n in (
                ("/World/Corridor_All/Corridor/Looks/Formica_Laminate_Light_6/Formica_Laminate_Light_6", "diffuse_color_constant"),
                ("/World/Corridor_All/Corridor/Looks/material/material", "diffuse_color_constant"),
                ("/World/Corridor_All/Looks/WallMat/S", "diffuseColor"),
            ):
                p_sh = stage.GetPrimAtPath(spath)
                if p_sh.IsValid():
                    v3_wall_shaders.append((UsdShade.Shader(p_sh), attr_n))
            for p in stage.Traverse():
                ps = str(p.GetPath())
                if "WhiteCorridorFloor" in ps and p.IsA(UsdShade.Shader):
                    for cand_attr in ("diffuse_color_constant", "diffuseColor"):
                        if p.HasAttribute(f"inputs:{cand_attr}"):
                            v3_floor_shaders.append((UsdShade.Shader(p), cand_attr))
                            break
                if ps.startswith("/World/Corridor_All") and p.HasAttribute("inputs:intensity"):
                    base_i = p.GetAttribute("inputs:intensity").Get()
                    if base_i is not None and float(base_i) > 0:
                        v3_scene_lights.append((p, float(base_i)))
            print(f"[SDG v3] Yellow zones spawned; DR hooks: walls={len(v3_wall_shaders)}, floor={len(v3_floor_shaders)}, lights={len(v3_scene_lights)}", flush=True)

        def _set_semantics(prim, class_name: str) -> None:
            sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
            sem.CreateSemanticTypeAttr("class")
            sem.CreateSemanticDataAttr(class_name)

        # Tag existing scene props & pre-register static obstacles so spawned items never overlap them
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        static_occupied: List[Tuple[np.ndarray, float]] = []
        for prim in stage.Traverse():
            p_str = str(prim.GetPath())
            p_low = p_str.lower()
            if not prim.IsA(UsdGeom.Xformable):
                continue
            matched_cls = None
            if "extinguisher" in p_low:
                matched_cls = "fire_extinguisher"
            elif "bicycle" in p_low:
                matched_cls = "bicycle"
            elif profile == "v3" and "cardboard" in p_low:
                matched_cls = "parcel_box"
            if matched_cls is not None:
                if (profile == "v2" and matched_cls == "fire_extinguisher") or (profile == "v3"):
                    if prim.IsA(UsdGeom.Imageable):
                        UsdGeom.Imageable(prim).MakeInvisible()
                    continue
                _set_semantics(prim, matched_cls)
                # Register top-level obstacle bounding radius in XY plane
                if "/obstacles/" in p_low and prim.GetParent().GetName().lower() == "obstacles":
                    wb = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    if not wb.IsEmpty():
                        mn, mx = wb.GetMin(), wb.GetMax()
                        c_xy = np.array([0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1])], dtype=float)
                        rad = 0.5 * math.hypot(mx[0] - mn[0], mx[1] - mn[1]) + 0.12
                        if 0.05 < rad < 1.5:
                            static_occupied.append((c_xy, float(rad)))
        print(f"[SDG] Pre-registered {len(static_occupied)} static scene obstacles", flush=True)

        # Create reusable pool root
        sdg_root = UsdGeom.Xform.Define(stage, "/World/SDG_Pool")

        def _spawn_ref(prim_path: str, rel_asset: str, class_name: Optional[str]) -> Usd.Prim:
            # Outer wrapper Xform owns transform ops cleanly (no conflict with asset's quatf ops)
            wrapper = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
            child_path = f"{prim_path}/Asset"
            child = stage.DefinePrim(child_path, "Xform")
            asset_abs = _REPO_ROOT / rel_asset
            if asset_abs.is_file():
                child.GetReferences().AddReference(str(asset_abs))
            else:
                cube = UsdGeom.Cube.Define(stage, f"{child_path}/FallbackBox")
                cube.CreateSizeAttr(0.30)
            if class_name:
                _set_semantics(wrapper, class_name)
                _set_semantics(child, class_name)
            for p in Usd.PrimRange(wrapper):
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr().Set(False)
                attr = p.GetAttribute("physics:rigidBodyEnabled")
                if attr.IsValid():
                    attr.Set(False)
            return wrapper

        def _set_xform(prim, pos_xyz, quat_wxyz=(1.0, 0.0, 0.0, 0.0), scale_xyz=(1.0, 1.0, 1.0)) -> None:
            xf = UsdGeom.Xformable(prim)
            ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
            t_op = ops.get("xformOp:translate") or xf.AddTranslateOp()
            o_op = ops.get("xformOp:orient") or xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            s_op = ops.get("xformOp:scale") or xf.AddScaleOp()
            t_op.Set(Gf.Vec3d(*[float(v) for v in pos_xyz]))
            o_op.Set(Gf.Quatd(float(quat_wxyz[0]), Gf.Vec3d(*[float(v) for v in quat_wxyz[1:]])))
            s_op.Set(Gf.Vec3d(*[float(v) for v in scale_xyz]))

        # Pool: up to 3 trash bags, 2~3 parcel boxes, 1 fire extinguisher, 1 bicycle
        bag_prims = []
        for i in range(3):
            rel = PROP_ASSETS["trash_bag"][i % len(PROP_ASSETS["trash_bag"])]
            bag_prims.append((_spawn_ref(f"/World/SDG_Pool/Bag_{i}", rel, "trash_bag"), rel))
        if is_v2_plus:
            box_rels = PROP_ASSETS["parcel_box_single"]
            box_prims = [
                _spawn_ref(f"/World/SDG_Pool/Box_{i}", box_rels[i % len(box_rels)], "parcel_box")
                for i in range(3)
            ]
        else:
            box_prims = [
                _spawn_ref(f"/World/SDG_Pool/Box_{i}", PROP_ASSETS["parcel_box"][0], "parcel_box")
                for i in range(2)
            ]
        ext_prim = _spawn_ref(
            "/World/SDG_Pool/Extinguisher_0",
            PROP_ASSETS["fire_extinguisher"][0],
            "fire_extinguisher",
        )
        bike_prim = _spawn_ref(
            "/World/SDG_Pool/Bicycle_0",
            PROP_ASSETS["bicycle"][0],
            "bicycle",
        )

        def _measure_unit_xy_width(prim) -> float:
            _set_xform(prim, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
            app.update()
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            bb = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if bb.IsEmpty():
                return 0.30
            sz = bb.GetMax() - bb.GetMin()
            return float(max(sz[0], sz[1]))

        w_bag_unit = _measure_unit_xy_width(bag_prims[0][0]) if is_v2_plus else 0.79
        w_box_units = [_measure_unit_xy_width(bp) for bp in box_prims] if is_v2_plus else [1.75] * len(box_prims)
        w_ext_unit = _measure_unit_xy_width(ext_prim) if is_v2_plus else 0.37
        w_bike_unit = _measure_unit_xy_width(bike_prim) if is_v2_plus else 3.61
        if is_v2_plus:
            print(
                f"[SDG-v2] Unit XY widths (m): bag={w_bag_unit:.3f}, boxes={[round(x, 3) for x in w_box_units]}, "
                f"ext={w_ext_unit:.3f}, bike={w_bike_unit:.3f}",
                flush=True,
            )

        # Wrist camera (RealSense D455 approximate optics) + optional attached gripper
        cam_prim = UsdGeom.Camera.Define(stage, "/World/SDG_WristCam")
        cam_prim.CreateFocalLengthAttr(1.93)
        cam_prim.CreateHorizontalApertureAttr(3.896)
        cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))

        # Wrist-mounted gripper rig matching real D455 lower-frame occlusion
        gripper_prim = UsdGeom.Xform.Define(stage, "/World/SDG_WristCam/GripperRig").GetPrim()
        if is_v2_plus:
            # Exact T_cam_to_part row-major 4x4 transforms measured directly from live Arm AMR (mobile_manipulator.usd)
            grip_dir = _REPO_ROOT / "assets/robots/grippers/2fgp20_custom"
            R_cam_grip = [
                (0.0, 0.1736, -0.9848, 0.0),
                (-1.0, 0.0, 0.0, 0.0),
                (0.0, 0.9848, 0.1736, 0.0),
            ]
            parts = [
                ("HousingCAD", grip_dir / "2FGP20_original_cad.usd", (-0.0115, -0.1306, 0.0785, 1.0)),
                ("FingerLeft", grip_dir / "2fgp20_curved_finger_left.usd", (-0.0715, -0.1306, 0.0785, 1.0)),
                ("FingerRight", grip_dir / "2fgp20_curved_finger.usd", (0.0485, -0.1306, 0.0785, 1.0)),
            ]
            for pname, ppath, t_row in parts:
                if ppath.is_file():
                    cp = stage.DefinePrim(f"/World/SDG_WristCam/GripperRig/{pname}", "Xform")
                    cp.GetReferences().AddReference(str(ppath))
                    m4 = Gf.Matrix4d(
                        *R_cam_grip[0],
                        *R_cam_grip[1],
                        *R_cam_grip[2],
                        *t_row,
                    )
                    UsdGeom.Xformable(cp).AddTransformOp().Set(m4)
            for p in Usd.PrimRange(gripper_prim):
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr().Set(False)
                attr = p.GetAttribute("physics:rigidBodyEnabled")
                if attr.IsValid():
                    attr.Set(False)
            _set_xform(gripper_prim, pos_xyz=(0.0, 0.0, 0.0), scale_xyz=(1.0, 1.0, 1.0))
        else:
            for fname, sx_pos in (("FingerLeft", -0.095), ("FingerRight", 0.095)):
                fc = UsdGeom.Cube.Define(stage, f"/World/SDG_WristCam/GripperRig/{fname}")
                fc.CreateSizeAttr(1.0)
                fc.CreateDisplayColorAttr([Gf.Vec3f(0.08, 0.09, 0.11)])
                _set_xform(fc.GetPrim(), pos_xyz=(sx_pos, -0.095, -0.17), scale_xyz=(0.032, 0.09, 0.12))
            housing = UsdGeom.Cube.Define(stage, "/World/SDG_WristCam/GripperRig/Housing")
            housing.CreateSizeAttr(1.0)
            housing.CreateDisplayColorAttr([Gf.Vec3f(0.65, 0.67, 0.70)])
            _set_xform(housing.GetPrim(), pos_xyz=(0.0, -0.115, -0.13), scale_xyz=(0.14, 0.05, 0.06))
            _set_xform(gripper_prim, pos_xyz=(0.0, 0.0, 0.0), scale_xyz=(1.0, 1.0, 1.0))

        # Corridor randomization light
        dr_light = UsdLux.SphereLight.Define(stage, "/World/SDG_DR_Light")
        dr_light.CreateRadiusAttr(0.25)
        dr_light.CreateIntensityAttr(15000.0)

        app.update()

        # Setup Replicator render product + annotators
        rp = rep.create.render_product("/World/SDG_WristCam", (width, height))
        rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        inst_ann = rep.AnnotatorRegistry.get_annotator(
            "instance_segmentation", init_params={"colorize": False}
        )
        rgb_ann.attach([rp])
        inst_ann.attach([rp])

        # Warmup renderer
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=2)

        def _hide(prim) -> None:
            _set_xform(prim, pos_xyz=(0.0, 0.0, -10.0), scale_xyz=(0.001, 0.001, 0.001))

        def _bag_scale(rel_path: str, jitter: float) -> Tuple[float, float, float]:
            # Match 10L-20L physical size (~22-27cm dia x 32-42cm tall)
            base = 0.42 if "trashbag_2k" in rel_path else 0.46
            s = base * jitter
            return (s, s, s)

        def _sample_non_overlapping(
            center_xy: np.ndarray,
            inward_vec: np.ndarray,
            side_vec: np.ndarray,
            occupied: List[Tuple[np.ndarray, float]],
            radius: float,
            inward_range: Tuple[float, float] = (0.0, 0.45),
            side_range: Tuple[float, float] = (-0.42, 0.42),
            min_wall_clearance: float = 0.08,
        ) -> Optional[np.ndarray]:
            """Sample XY strictly inside corridor half-space (zero wall clipping) & collision-free."""
            # Wall plane is approximately at inward = -0.22 m behind zone_xy
            min_in = max(inward_range[0], -0.22 + radius + min_wall_clearance)
            max_in = max(min_in + 0.05, inward_range[1])
            for _ in range(60):
                d_in = rng.uniform(min_in, max_in)
                d_side = rng.uniform(side_range[0], side_range[1])
                cand = center_xy + inward_vec * d_in + side_vec * d_side
                ok = True
                for pos, r_other in occupied:
                    if float(np.linalg.norm(cand - pos)) < (radius + r_other + 0.03):
                        ok = False
                        break
                if ok:
                    return cand
            return None

        raw_images: Dict[str, np.ndarray] = {}
        raw_instances: Dict[str, List[Tuple[str, np.ndarray]]] = {}
        metas: List[SampleMeta] = []

        door_names = list(DOOR_ZONES.keys())
        # Group frames into scene_groups for leak-free splitting (v1 default 3, v2 default 2)
        if frames_per_group <= 0:
            frames_per_group = 2 if is_v2_plus else 3
        n_groups = math.ceil(num_frames / frames_per_group)
        viewpoint_records: List[Dict[str, object]] = []
        within_group_dots: List[float] = []
        rejected_view_count = 0
        frame_idx = 0

        print(f"[SDG] Collecting {num_frames} frames ({n_groups} scene groups)...", flush=True)

        for g_idx in range(n_groups):
            if frame_idx >= num_frames:
                break
            door = door_names[g_idx % len(door_names)]
            zone_xy_t, inward_xy_t = DOOR_ZONES[door]
            zone_xy = np.array(zone_xy_t, dtype=float)
            inward = np.array(inward_xy_t, dtype=float)
            side = np.array([-inward[1], inward[0]], dtype=float)

            tier = _weighted_choice(rng, TIER_WEIGHTS_V2 if is_v2_plus else TIER_WEIGHTS)
            primary_view = _weighted_choice(rng, VIEW_WEIGHTS)
            scene_group = f"g{g_idx:04d}_{door}_{primary_view}_{tier}"

            # v3 mild wall/floor color + ceiling downlight Domain Randomization per layout group
            v3_dr_meta = None
            if profile == "v3":
                w_base = rng.choice(V3_WALL_PALETTE)
                w_rgb = tuple(round(max(0.30, min(0.95, c + rng.uniform(-0.04, 0.04))), 3) for c in w_base)
                for sh, attr_n in v3_wall_shaders:
                    sh.CreateInput(attr_n, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*w_rgb))
                f_base = rng.choice(V3_FLOOR_PALETTE)
                f_rgb = tuple(round(max(0.30, min(0.97, c + rng.uniform(-0.04, 0.04))), 3) for c in f_base)
                for sh, attr_n in v3_floor_shaders:
                    sh.CreateInput(attr_n, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*f_rgb))
                l_scale = round(rng.uniform(0.45, 1.60), 2)
                l_tint = rng.choice(V3_LIGHT_TINTS)
                for lp, base_i in v3_scene_lights:
                    lp.GetAttribute("inputs:intensity").Set(float(base_i * l_scale))
                    if lp.HasAttribute("inputs:color"):
                        lp.GetAttribute("inputs:color").Set(Gf.Vec3f(*l_tint))
                v3_dr_meta = {"wall_rgb": list(w_rgb), "floor_rgb": list(f_rgb), "light_scale": l_scale, "light_tint": list(l_tint)}

            # Hide all pool objects first
            for bp, _ in bag_prims:
                _hide(bp)
            for bx in box_prims:
                _hide(bx)
            _hide(ext_prim)
            _hide(bike_prim)

            occupied: List[Tuple[np.ndarray, float]] = list(static_occupied)
            bag_positions: List[np.ndarray] = []

            if is_v2_plus:
                ov = prior_cfg.max_overlap_ratio
                FLOOR_Z = 0.010
                w_bag_diam = 0.550  # full-trash-bag-tied.usd is Y-up (X diam = 0.550m, Y height = 0.791m)

                def _ground_v2(prim, pos_xy, quat_wxyz, scale_xyz) -> None:
                    _set_xform(prim, (pos_xy[0], pos_xy[1], 0.20), quat_wxyz, scale_xyz)
                    app.update()
                    gc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
                    g_bb = gc.ComputeWorldBound(prim).ComputeAlignedRange()
                    if not g_bb.IsEmpty():
                        min_z = float(g_bb.GetMin()[2])
                        _set_xform(prim, (pos_xy[0], pos_xy[1], 0.20 + (FLOOR_Z - min_z)), quat_wxyz, scale_xyz)

                # 1. Extinguisher: 1 per door near left or right side anchor with small jitter
                # Use square-base diagonal radius (~1.35x half-width) so corners never clip neighbors
                ext_sign = rng.choice([-1.0, 1.0])
                ext_xy = (
                    zone_xy
                    + side * (ext_sign * prior_cfg.ext_side_offset_m + rng.uniform(-prior_cfg.ext_jitter_m, prior_cfg.ext_jitter_m))
                    + inward * (prior_cfg.ext_inward_offset_m + rng.uniform(-0.04, 0.06))
                )
                r_ext = 0.5 * w_ext_unit * 1.35
                occupied.append((ext_xy, r_ext))
                _ground_v2(ext_prim, ext_xy, _euler_xyz_to_quat_wxyz(0.0, 0.0, rng.uniform(0.0, 360.0)), (1.0, 1.0, 1.0))

                # 2. Trash bag(s): width 30~40 cm, Y-up asset (STANDING=rx90, FALLEN=rx0, LEANING=rx68)
                if tier == ClutterTier.TIER3_EMPTY.value:
                    n_bags = 0
                    bag_pose = BagPose.NONE.value
                elif tier == ClutterTier.TIER2_OCCLUSION.value:
                    n_bags = rng.choice([1, 2, 3])
                    bag_pose = BagPose.FALLEN.value if rng.random() < 0.35 else BagPose.STANDING.value
                else:
                    n_bags = 1
                    bag_pose = BagPose.FALLEN.value if rng.random() < 0.30 else BagPose.STANDING.value

                for bi in range(n_bags):
                    bp, _ = bag_prims[bi]
                    w_bag = rng.uniform(prior_cfg.bag_width_min_m, prior_cfg.bag_width_max_m)
                    r_bag = 0.5 * w_bag
                    # Fallen bags occupy ~1.35x larger footprint along their length
                    r_bag_eff = r_bag * 1.35 if bag_pose == BagPose.FALLEN.value else r_bag
                    s_bag = scale_for_target_width(w_bag_diam, w_bag)
                    # Occasional leaning on extinguisher (15% on first bag, standing only)
                    leaning = (bi == 0 and bag_pose == BagPose.STANDING.value and tier != ClutterTier.TIER0_ISOLATED.value and rng.random() < 0.15)
                    if leaning:
                        xy = place_adjacent_at_overlap(ext_xy, r_ext, r_bag, -ext_sign * side, overlap_ratio=ov)
                    else:
                        xy = sample_xy_with_overlap(
                            rng, zone_xy, inward, side, occupied, radius=r_bag_eff,
                            inward_range=(-0.02, prior_cfg.bag_zone_inward_max_m if bi == 0 else 0.42),
                            side_range=(-prior_cfg.bag_zone_side_max_m, prior_cfg.bag_zone_side_max_m) if bi == 0 else (-0.36, 0.36),
                            max_overlap_ratio=ov,
                        )
                    if xy is None:
                        continue
                    occupied.append((xy, r_bag_eff))
                    bag_positions.append(xy)
                    yaw = rng.uniform(0.0, 360.0)
                    if leaning:
                        lean_yaw = math.degrees(math.atan2(ext_sign * side[1], ext_sign * side[0]))
                        q = _euler_xyz_to_quat_wxyz(rng.uniform(65.0, 75.0), 0.0, lean_yaw)
                    elif bag_pose == BagPose.FALLEN.value:
                        q = _euler_xyz_to_quat_wxyz(rng.uniform(-12.0, 12.0), 0.0, yaw)
                    else:
                        q = _euler_xyz_to_quat_wxyz(90.0 + rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0), yaw)
                    _ground_v2(bp, xy, q, (s_bag, s_bag, s_bag))

                # 3. Parcel boxes (mostly 0~1, rarely 2; clustered or spread, 20~50 cm width)
                if tier in (ClutterTier.TIER1_DISTRACTOR.value, ClutterTier.TIER2_OCCLUSION.value, ClutterTier.TIER3_EMPTY.value):
                    r_bc = rng.random()
                    acc_bc = 0.0
                    n_boxes = 0
                    for cnt, wt in prior_cfg.box_count_weights:
                        acc_bc += wt
                        if r_bc <= acc_bc:
                            n_boxes = cnt
                            break
                    clustered = (n_boxes > 1 and rng.random() < 0.50)
                    corridor_yaw = math.degrees(math.atan2(side[1], side[0]))
                    anchor_box: Optional[Tuple[np.ndarray, float]] = None
                    for bxi in range(n_boxes):
                        w_box = rng.uniform(prior_cfg.box_width_min_m, prior_cfg.box_width_max_m)
                        # Use square diagonal radius (~1.35x half-width) so box corners never clip bags/extinguisher
                        r_box = 0.5 * w_box * 1.35
                        s_box = scale_for_target_width(w_box_units[bxi], w_box)
                        xy = None
                        if clustered and anchor_box is not None:
                            for d_vec in (side, -side, inward):
                                cand = place_adjacent_at_overlap(anchor_box[0], anchor_box[1], r_box, d_vec, overlap_ratio=ov)
                                if float(np.dot(cand - zone_xy, inward)) >= -0.18 + r_box:
                                    xy = cand
                                    break
                        if xy is None:
                            xy = sample_xy_with_overlap(
                                rng, zone_xy, inward, side, occupied, radius=r_box,
                                inward_range=(0.04, 0.52),
                                side_range=(-0.62, 0.62),
                                max_overlap_ratio=ov,
                            )
                        if xy is not None:
                            occupied.append((xy, r_box))
                            if anchor_box is None:
                                anchor_box = (xy, r_box)
                            yaw = corridor_yaw + rng.uniform(-15.0, 15.0)
                            _ground_v2(box_prims[bxi], xy, _euler_xyz_to_quat_wxyz(0.0, 0.0, yaw), (s_box, s_box, s_box))

                # 4. Bicycle (1 per door, ~15% prob, 1.65m ±10%, wall-parallel, tint, STRICT AABB overlap & wall check)
                if rng.random() < prior_cfg.bike_prob:
                    s_bike = scale_for_target_width(w_bike_unit, 1.65) * rng.uniform(prior_cfg.bike_scale_min, prior_cfg.bike_scale_max)
                    bike_sign = -ext_sign
                    tint = rng.choice(BIKE_COLOR_VARIANTS)
                    for p in Usd.PrimRange(bike_prim):
                        if p.IsA(UsdGeom.Gprim):
                            UsdGeom.Gprim(p).CreateDisplayColorAttr([Gf.Vec3f(*tint)])
                    placed_bike = False
                    # Compute AABBs of all currently placed props for strict <=5% overlap verification
                    app.update()
                    ab_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
                    placed_bbs = []
                    for pp in [ext_prim] + [bp for bp, _ in bag_prims] + box_prims:
                        bb = ab_cache.ComputeWorldBound(pp).ComputeAlignedRange()
                        if not bb.IsEmpty() and float(bb.GetMin()[2]) > -2.0:
                            placed_bbs.append((np.array(bb.GetMin()[:2], dtype=float), np.array(bb.GetMax()[:2], dtype=float)))
                    for _ in range(18):
                        # Keep bike further inward (0.42~0.65m) and away from side corner walls (0.45~0.62m)
                        bike_xy = zone_xy + side * (bike_sign * rng.uniform(0.45, 0.62)) + inward * rng.uniform(0.42, 0.65)
                        corridor_yaw = math.degrees(math.atan2(side[1], side[0])) + rng.uniform(-6.0, 6.0)
                        _set_xform(bike_prim, (bike_xy[0], bike_xy[1], FLOOR_Z), _euler_xyz_to_quat_wxyz(90.0, 0.0, corridor_yaw), (s_bike, s_bike, s_bike))
                        app.update()
                        ab_cache.Clear()
                        bbb = ab_cache.ComputeWorldBound(bike_prim).ComputeAlignedRange()
                        if bbb.IsEmpty():
                            continue
                        bmn, bmx = np.array(bbb.GetMin()[:2], dtype=float), np.array(bbb.GetMax()[:2], dtype=float)
                        # Check wall plane: all 4 AABB corners must stay >= 0.04m inside corridor (wall at inward = -0.22)
                        corners = [np.array([bmn[0], bmn[1]]), np.array([bmn[0], bmx[1]]), np.array([bmx[0], bmn[1]]), np.array([bmx[0], bmx[1]])]
                        if min(float(np.dot(c - zone_xy, inward)) for c in corners) < -0.18:
                            continue
                        # Check strict <=5% 2D AABB overlap against every placed object
                        overlap_bad = False
                        b_area = max(1e-6, float((bmx[0] - bmn[0]) * (bmx[1] - bmn[1])))
                        for pmn, pmx in placed_bbs:
                            ox = max(0.0, min(bmx[0], pmx[0]) - max(bmn[0], pmn[0]))
                            oy = max(0.0, min(bmx[1], pmx[1]) - max(bmn[1], pmn[1]))
                            if ox * oy > 0.0:
                                p_area = max(1e-6, float((pmx[0] - pmn[0]) * (pmx[1] - pmn[1])))
                                if (ox * oy) / min(b_area, p_area) > prior_cfg.max_overlap_ratio:
                                    overlap_bad = True
                                    break
                        if not overlap_bad:
                            placed_bike = True
                            break
                    if not placed_bike:
                        _hide(bike_prim)
            else:
                # --- v1 legacy placement (100% preserved) ---
                # 1. Place trash bag(s) according to ClutterTier
                if tier == ClutterTier.TIER3_EMPTY.value:
                    n_bags = 0
                    bag_pose = BagPose.NONE.value
                elif tier == ClutterTier.TIER2_OCCLUSION.value:
                    n_bags = rng.choice([1, 2, 3])
                    bag_pose = BagPose.FALLEN.value if rng.random() < 0.35 else BagPose.STANDING.value
                else:
                    n_bags = 1
                    bag_pose = BagPose.FALLEN.value if rng.random() < 0.30 else BagPose.STANDING.value

                for bi in range(n_bags):
                    bp, rel = bag_prims[bi]
                    xy = _sample_non_overlapping(
                        zone_xy, inward, side, occupied, radius=0.13,
                        inward_range=(-0.02, 0.30 if bi == 0 else 0.42),
                        side_range=(-0.22, 0.22) if bi == 0 else (-0.34, 0.34),
                    )
                    if xy is None:
                        continue
                    occupied.append((xy, 0.13))
                    bag_positions.append(xy)

                    yaw = rng.uniform(0.0, 360.0)
                    if bag_pose == BagPose.FALLEN.value:
                        tilt = rng.uniform(65.0, 90.0)
                        q = _euler_xyz_to_quat_wxyz(tilt, 0.0, yaw)
                        z_h = 0.11
                    else:
                        q = _euler_xyz_to_quat_wxyz(rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0), yaw)
                        z_h = 0.0
                    jitter = rng.uniform(0.85, 1.15)
                    _set_xform(bp, (xy[0], xy[1], z_h), q, _bag_scale(rel, jitter))

                # 2. Place distractors according to ClutterTier (strictly inside corridor half-space)
                if tier in (ClutterTier.TIER1_DISTRACTOR.value, ClutterTier.TIER2_OCCLUSION.value, ClutterTier.TIER3_EMPTY.value):
                    # Parcel boxes (1~2)
                    n_boxes = rng.choice([1, 2]) if tier != ClutterTier.TIER1_DISTRACTOR.value else 1
                    for bxi in range(n_boxes):
                        xy = _sample_non_overlapping(
                            zone_xy, inward, side, occupied, radius=0.22,
                            inward_range=(0.08, 0.58),
                            side_range=(-0.55, 0.55),
                        )
                        if xy is not None:
                            occupied.append((xy, 0.22))
                            sc = rng.uniform(0.24, 0.36)
                            _set_xform(
                                box_prims[bxi],
                                (xy[0], xy[1], 0.0),
                                _euler_xyz_to_quat_wxyz(0.0, 0.0, rng.uniform(0.0, 360.0)),
                                (sc, sc, sc),
                            )
                    # Fire extinguisher (50% chance, non-overlapping with existing fixed ones)
                    if rng.random() < 0.50:
                        xy = _sample_non_overlapping(
                            zone_xy, inward, side, occupied, radius=0.16,
                            inward_range=(0.06, 0.55),
                            side_range=(-0.55, 0.55),
                        )
                        if xy is not None:
                            occupied.append((xy, 0.16))
                            _set_xform(
                                ext_prim,
                                (xy[0], xy[1], 0.0),
                                _euler_xyz_to_quat_wxyz(0.0, 0.0, rng.uniform(0.0, 360.0)),
                                (1.0, 1.0, 1.0),
                            )
                    # Bicycle (55% chance, kept well inside corridor & parallel-ish to wall so wheels never clip wall)
                    if rng.random() < 0.55:
                        xy = _sample_non_overlapping(
                            zone_xy, inward, side, occupied, radius=0.38,
                            inward_range=(0.28, 0.72),
                            side_range=(-0.65, 0.65),
                        )
                        if xy is not None:
                            occupied.append((xy, 0.38))
                            # Align roughly along corridor direction (±35 deg) & stand upright (Y-up GLB -> rx=90 deg)
                            corridor_yaw = math.degrees(math.atan2(side[1], side[0])) + rng.uniform(-35.0, 35.0)
                            _set_xform(
                                bike_prim,
                                (xy[0], xy[1], 0.0),
                                _euler_xyz_to_quat_wxyz(90.0, 0.0, corridor_yaw),
                                (1.0, 1.0, 1.0),
                            )

            # 3. Capture frames_per_group camera variations within this scene_group
            focus_xy = bag_positions[0] if bag_positions else zone_xy
            group_rays: List[np.ndarray] = []
            group_views: List[str] = []
            for sub_i in range(frames_per_group):
                if frame_idx >= num_frames:
                    break

                # Randomize corridor lighting intensity & position
                light_xy = zone_xy + inward * rng.uniform(-0.4, 0.8) + side * rng.uniform(-0.8, 0.8)
                _set_xform(dr_light.GetPrim(), (light_xy[0], light_xy[1], rng.uniform(1.8, 2.5)))
                dr_light.GetIntensityAttr().Set(float(rng.uniform(8000.0, 26000.0)))
                temp_rgb = rng.choice([(1.0, 0.96, 0.90), (0.94, 0.97, 1.0), (1.0, 1.0, 1.0)])
                dr_light.GetColorAttr().Set(Gf.Vec3f(*temp_rgb))

                # Sample camera pose; in v2/v3 enforce view-ray dot-product deduplication (dot <= max_view_dot)
                max_tries = 25 if is_v2_plus else 1
                chosen_ray = np.array([0.0, 0.0, 1.0])
                for attempt in range(max_tries):
                    if sub_i == 0:
                        view = primary_view
                    elif is_v2_plus and frames_per_group <= 3:
                        remaining = [v for v, _ in VIEW_WEIGHTS if v not in group_views]
                        view = rng.choice(remaining) if remaining else _weighted_choice(rng, VIEW_WEIGHTS)
                    else:
                        view = _weighted_choice(rng, VIEW_WEIGHTS)

                    if view == ViewType.TOPDOWN.value:
                        cam_h = rng.uniform(0.74, 1.08)
                        xy_span = 0.24 if is_v2_plus else 0.16
                        cam_xy = focus_xy + np.array([rng.uniform(-xy_span, xy_span), rng.uniform(-xy_span, xy_span)])
                        if is_v2_plus:
                            # Keep camera + attached gripper >= 30 cm clear of wall plane (wall at inward = -0.22)
                            d_in_cam = float(np.dot(cam_xy - zone_xy, inward))
                            if d_in_cam < 0.08:
                                cam_xy = cam_xy + inward * (0.08 - d_in_cam)
                        cam_pos = np.array([cam_xy[0], cam_xy[1], cam_h])
                        target_pos = np.array([focus_xy[0] + rng.uniform(-0.08, 0.08), focus_xy[1] + rng.uniform(-0.08, 0.08), 0.10])
                        roll_deg = rng.uniform(0.0, 360.0)
                        show_gripper = True
                    elif view == ViewType.TILTED.value:
                        dist_h = rng.uniform(0.35, 0.95) if is_v2_plus else rng.uniform(0.42, 0.78)
                        cam_h = rng.uniform(0.52, 0.88)
                        lat = rng.uniform(-0.35, 0.35) if is_v2_plus else rng.uniform(-0.25, 0.25)
                        cam_xy = focus_xy + inward * dist_h + side * lat
                        if is_v2_plus:
                            d_in_cam = float(np.dot(cam_xy - zone_xy, inward))
                            if d_in_cam < 0.12:
                                cam_xy = cam_xy + inward * (0.12 - d_in_cam)
                        cam_pos = np.array([cam_xy[0], cam_xy[1], cam_h])
                        target_pos = np.array([focus_xy[0], focus_xy[1], rng.uniform(0.08, 0.18)])
                        roll_deg = rng.uniform(-20.0, 20.0)
                        show_gripper = True
                    else:  # ViewType.SCAN
                        dist_h = rng.uniform(0.55, 1.65) if is_v2_plus else rng.uniform(0.70, 1.40)
                        cam_h = rng.uniform(0.75, 1.12)
                        lat = rng.uniform(-0.45, 0.45) if is_v2_plus else rng.uniform(-0.35, 0.35)
                        cam_xy = focus_xy + inward * dist_h + side * lat
                        cam_pos = np.array([cam_xy[0], cam_xy[1], cam_h])
                        target_pos = np.array([focus_xy[0], focus_xy[1], rng.uniform(0.10, 0.20)])
                        roll_deg = rng.uniform(-8.0, 8.0)
                        show_gripper = rng.random() < 0.7

                    ray = cam_pos - target_pos
                    ray = ray / max(1e-6, float(np.linalg.norm(ray)))
                    chosen_ray = ray
                    if not is_v2_plus or not group_rays:
                        break
                    max_d = max(float(np.dot(ray, prev)) for prev in group_rays)
                    if max_d <= max_view_dot:
                        break
                    rejected_view_count += 1

                for prev in group_rays:
                    within_group_dots.append(float(np.dot(chosen_ray, prev)))
                group_rays.append(chosen_ray)
                group_views.append(view)
                # Express ray in door-local (inward, side, up) coordinates for presentation visualization
                ray_local = [
                    float(np.dot(chosen_ray[:2], inward)),
                    float(np.dot(chosen_ray[:2], side)),
                    float(chosen_ray[2]),
                ]
                viewpoint_records.append(
                    {
                        "frame_idx": frame_idx,
                        "scene_group": scene_group,
                        "view_type": view,
                        "ray_local": [round(v, 4) for v in ray_local],
                        "roll_deg": round(float(roll_deg), 1),
                    }
                )

                if show_gripper:
                    _set_xform(gripper_prim, pos_xyz=(0.0, 0.0, 0.0), scale_xyz=(1.0, 1.0, 1.0))
                else:
                    _hide(gripper_prim)

                cam_q = _look_at_quat_wxyz(cam_pos, target_pos, roll_deg=roll_deg)
                _set_xform(cam_prim.GetPrim(), cam_pos, cam_q, (1.0, 1.0, 1.0))

                rep.orchestrator.step(rt_subframes=rt_subframes)

                rgb_rgba = rgb_ann.get_data()
                inst_out = inst_ann.get_data()
                if rgb_rgba is None or inst_out is None:
                    continue

                rgb_u8 = np.ascontiguousarray(rgb_rgba[:, :, :3], dtype=np.uint8)
                seg_map = inst_out["data"]
                id_to_sem = inst_out.get("info", {}).get("idToSemantics", {})

                instances: List[Tuple[str, np.ndarray]] = []
                for inst_id_str, sem_info in id_to_sem.items():
                    if not isinstance(sem_info, dict):
                        continue
                    cname = str(sem_info.get("class", "")).strip()
                    if cname not in CLASS_NAMES:
                        continue
                    try:
                        inst_id = int(inst_id_str)
                    except ValueError:
                        continue
                    mask = seg_map == inst_id
                    if int(mask.sum()) >= 30:
                        instances.append((cname, mask))

                sid = f"frame_{frame_idx:05d}"
                raw_images[sid] = rgb_u8
                raw_instances[sid] = instances
                n_visible_bags = sum(1 for c, _ in instances if c == "trash_bag")
                metas.append(
                    SampleMeta(
                        sample_id=sid,
                        image_file=f"{sid}.png",
                        width=width,
                        height=height,
                        scene_group=scene_group,
                        door=door,
                        view_type=view,
                        clutter_tier=tier,
                        bag_pose=bag_pose if n_visible_bags > 0 else BagPose.NONE.value,
                        n_bags=n_visible_bags,
                        has_bag=n_visible_bags > 0,
                        has_gripper_in_view=show_gripper,
                    )
                )
                frame_idx += 1
                if frame_idx % 25 == 0 or frame_idx == num_frames:
                    print(f"[SDG] Progress: {frame_idx}/{num_frames} frames", flush=True)

        # Leak-free stratified split + dual-format export
        splits = stratified_group_split(metas, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed)
        counts = export_dual_dataset(out_dir, splits, raw_images, raw_instances)
        _save_gt_sanity_grid(out_dir / "gt_sanity_grid.png", raw_images, raw_instances, metas)
        import json as _json
        (out_dir / "viewpoint_stats.json").write_text(
            _json.dumps(
                {
                    "profile": profile,
                    "v3_dr": v3_dr_meta,
                    "frames_per_group": frames_per_group,
                    "n_groups": n_groups,
                    "max_view_dot": max_view_dot,
                    "rejected_duplicate_views": rejected_view_count,
                    "within_group_dots": [round(d, 4) for d in within_group_dots],
                    "records": viewpoint_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[SDG] Viewpoint stats saved: {len(within_group_dots)} pairs, "
            f"max_dot={max(within_group_dots) if within_group_dots else 0.0:.3f}, "
            f"rejected={rejected_view_count}",
            flush=True,
        )

        print(
            f"[SDG] DONE -> {out_dir} | total={counts['images']} imgs, {counts['annotations']} anns | "
            f"train={len(splits['train'])}, valid={len(splits['valid'])}, test={len(splits['test'])}",
            flush=True,
        )
        print(f"[SDG] GT sanity grid: {out_dir / 'gt_sanity_grid.png'}", flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        app.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless Isaac Sim Replicator SDG collector")
    parser.add_argument("--out", type=Path, required=True, help="Output dataset directory (e.g., datasets/wrist_v1)")
    parser.add_argument("--num-frames", type=int, default=150, help="Total frames to collect")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rt-subframes", type=int, default=4)
    parser.add_argument("--profile", choices=("v1", "v2", "v3"), default="v1", help="Placement grammar profile (v1=legacy, v2=spatial prior, v3=changro_map+yellow_zone+mild_DR)")
    parser.add_argument("--max-overlap-ratio", type=float, default=0.05, help="v2 surface overlap ratio (default 0.05)")
    parser.add_argument("--bike-prob", type=float, default=0.15, help="v2 bicycle spawn probability per door")
    parser.add_argument("--frames-per-group", type=int, default=0, help="Frames per scene_group (0=auto: 3 for v1, 2 for v2)")
    parser.add_argument("--max-view-dot", type=float, default=0.92, help="v2 max allowed view-ray dot product within a group")
    args = parser.parse_args()
    collect_dataset(
        out_dir=args.out.resolve(),
        num_frames=args.num_frames,
        width=args.width,
        height=args.height,
        seed=args.seed,
        rt_subframes=args.rt_subframes,
        profile=args.profile,
        max_overlap_ratio=args.max_overlap_ratio,
        bike_prob=args.bike_prob,
        frames_per_group=args.frames_per_group,
        max_view_dot=args.max_view_dot,
    )


if __name__ == "__main__":
    main()
