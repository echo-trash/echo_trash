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
PROP_ASSETS = {
    "trash_bag": [
        "assets/props/full_trash_bag_tied/full-trash-bag-tied.usd",
    ],
    "parcel_box": [
        "assets/props/cardboard_boxes/cardboard_boxes.glb",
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
) -> None:
    """Launch Headless Isaac Sim + Replicator and collect dual-format wrist dataset."""
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": width, "height": height})
    try:
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, Sdf, Semantics, Usd, UsdGeom, UsdLux

        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)

        scene_usd = _REPO_ROOT / SCENE_USD_REL
        if not scene_usd.is_file():
            raise FileNotFoundError(f"Scene USD not found: {scene_usd}")
        print(f"[SDG] Opening scene: {scene_usd}", flush=True)
        omni.usd.get_context().open_stage(str(scene_usd))
        app.update()
        stage = omni.usd.get_context().get_stage()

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
            if matched_cls is not None:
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

        # Pool: up to 3 trash bags, 2 parcel boxes, 1 fire extinguisher, 1 bicycle
        bag_prims = []
        for i in range(3):
            rel = PROP_ASSETS["trash_bag"][i % len(PROP_ASSETS["trash_bag"])]
            bag_prims.append((_spawn_ref(f"/World/SDG_Pool/Bag_{i}", rel, "trash_bag"), rel))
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

        # Wrist camera (RealSense D455 approximate optics) + optional attached gripper
        cam_prim = UsdGeom.Camera.Define(stage, "/World/SDG_WristCam")
        cam_prim.CreateFocalLengthAttr(1.93)
        cam_prim.CreateHorizontalApertureAttr(3.896)
        cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))

        # Procedural wrist-mounted gripper fingers matching real D455 lower-frame occlusion
        gripper_prim = UsdGeom.Xform.Define(stage, "/World/SDG_WristCam/GripperRig").GetPrim()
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
        # Group every 3 frames into one scene_group for leak-free splitting
        frames_per_group = 3
        n_groups = math.ceil(num_frames / frames_per_group)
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

            tier = _weighted_choice(rng, TIER_WEIGHTS)
            primary_view = _weighted_choice(rng, VIEW_WEIGHTS)
            scene_group = f"g{g_idx:04d}_{door}_{primary_view}_{tier}"

            # Hide all pool objects first
            for bp, _ in bag_prims:
                _hide(bp)
            for bx in box_prims:
                _hide(bx)
            _hide(ext_prim)
            _hide(bike_prim)

            occupied: List[Tuple[np.ndarray, float]] = list(static_occupied)
            bag_positions: List[np.ndarray] = []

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
            for sub_i in range(frames_per_group):
                if frame_idx >= num_frames:
                    break
                view = primary_view if sub_i == 0 else _weighted_choice(rng, VIEW_WEIGHTS)

                # Randomize corridor lighting intensity & position
                light_xy = zone_xy + inward * rng.uniform(-0.4, 0.8) + side * rng.uniform(-0.8, 0.8)
                _set_xform(dr_light.GetPrim(), (light_xy[0], light_xy[1], rng.uniform(1.8, 2.5)))
                dr_light.GetIntensityAttr().Set(float(rng.uniform(8000.0, 26000.0)))
                temp_rgb = rng.choice([(1.0, 0.96, 0.90), (0.94, 0.97, 1.0), (1.0, 1.0, 1.0)])
                dr_light.GetColorAttr().Set(Gf.Vec3f(*temp_rgb))

                # Place wrist camera inside operational envelope (matching real M0609 wrist height)
                if view == ViewType.TOPDOWN.value:
                    cam_h = rng.uniform(0.74, 1.05)
                    cam_xy = focus_xy + np.array([rng.uniform(-0.16, 0.16), rng.uniform(-0.16, 0.16)])
                    cam_pos = np.array([cam_xy[0], cam_xy[1], cam_h])
                    target_pos = np.array([focus_xy[0] + rng.uniform(-0.08, 0.08), focus_xy[1] + rng.uniform(-0.08, 0.08), 0.10])
                    roll_deg = rng.uniform(0.0, 360.0)
                    show_gripper = True
                elif view == ViewType.TILTED.value:
                    dist_h = rng.uniform(0.42, 0.78)
                    cam_h = rng.uniform(0.55, 0.85)
                    lat = rng.uniform(-0.25, 0.25)
                    cam_xy = focus_xy + inward * dist_h + side * lat
                    cam_pos = np.array([cam_xy[0], cam_xy[1], cam_h])
                    target_pos = np.array([focus_xy[0], focus_xy[1], rng.uniform(0.08, 0.18)])
                    roll_deg = rng.uniform(-20.0, 20.0)
                    show_gripper = True
                else:  # ViewType.SCAN
                    dist_h = rng.uniform(0.70, 1.40)
                    cam_h = rng.uniform(0.78, 1.10)
                    lat = rng.uniform(-0.35, 0.35)
                    cam_xy = focus_xy + inward * dist_h + side * lat
                    cam_pos = np.array([cam_xy[0], cam_xy[1], cam_h])
                    target_pos = np.array([focus_xy[0], focus_xy[1], rng.uniform(0.10, 0.20)])
                    roll_deg = rng.uniform(-8.0, 8.0)
                    show_gripper = rng.random() < 0.7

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
    args = parser.parse_args()
    collect_dataset(
        out_dir=args.out.resolve(),
        num_frames=args.num_frames,
        width=args.width,
        height=args.height,
        seed=args.seed,
        rt_subframes=args.rt_subframes,
    )


if __name__ == "__main__":
    main()
