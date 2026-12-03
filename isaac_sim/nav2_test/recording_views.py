"""Isaac GUI에서 천장 뷰와 AMR 추적 뷰를 한 창에 표시한다."""
import asyncio
import builtins
import math
import time

import omni.kit.app
import omni.physx
import omni.timeline
import omni.ui as ui
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from omni.kit.viewport.utility import create_viewport_window, get_active_viewport_window
from pxr import Gf, Sdf, Usd, UsdGeom

TOP_PATH = Sdf.Path("/OmniverseKit_Top")
FOLLOW_PATH = Sdf.Path("/World/EchoRecordingFollow")
ROBOT_PATHS = ("/World/arm_amr/base_link", "/World/tray_amr/base_link")
CEILING_PATHS = (
    "/World/Corridor_All/ApartmentCeiling/Slab_V",
    "/World/Corridor_All/ApartmentCeiling/Slab_H",
    "/World/Corridor_All/TrashCollectionFloor/CeilingEast",
)

stage = omni.usd.get_context().get_stage()
old = getattr(builtins, "_echo_recording_views", None)
top = old["top"] if old else get_active_viewport_window()
if top is None:
    raise RuntimeError("Isaac GUI 뷰포트를 찾을 수 없습니다.")
if not stage or not all(stage.GetPrimAtPath(path) for path in ROBOT_PATHS):
    raise RuntimeError("Arm AMR과 Tray AMR이 있는 장면이 필요합니다.")
if not UsdGeom.Camera.Get(stage, TOP_PATH):
    raise RuntimeError("기본 Top 카메라를 찾을 수 없습니다.")
if old:
    stop_old = old.get("stop")
    if stop_old:
        stop_old()
    else:
        old["subscription"].unsubscribe()
        old["follow_window"].destroy()
        del builtins._echo_recording_views
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            stage.RemovePrim(FOLLOW_PATH)

original_camera = top.viewport_api.camera_path
session = stage.GetSessionLayer()
recording_layer = Sdf.Layer.CreateAnonymous("echo_recording_views.usda")
session.subLayerPaths.insert(0, recording_layer.identifier)


def camera_pose(eye, target, up=Gf.Vec3d(0, 0, 1)):
    return Gf.Matrix4d(1).SetLookAt(eye, target, up).GetInverse()

# Kit 기본 Top 카메라의 기존 변환은 세션의 최상위 레이어에서 갱신한다.
with Usd.EditContext(stage, session):
    overview = UsdGeom.Camera.Get(stage, TOP_PATH)
    overview.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    overview.CreateHorizontalApertureAttr(144.0).Set(144.0)
    overview.CreateVerticalApertureAttr(115.0).Set(115.0)
    overview.CreateClippingRangeAttr(Gf.Vec2f(0.05, 150.0)).Set(Gf.Vec2f(0.05, 150.0))
    transform_attr = overview.GetPrim().GetAttribute("xformOp:transform")
    transform = UsdGeom.XformOp(transform_attr) if transform_attr else overview.MakeMatrixXform()
    overview.SetXformOpOrder([transform])
    transform.Set(camera_pose(
        Gf.Vec3d(-4.5, 0.42, 16.0), Gf.Vec3d(-4.5, 0.42, 0.0), Gf.Vec3d(0, 1, 0)))

# 촬영 전용 오버레이는 끌 때 한 번에 제거할 수 있도록 별도 레이어에 둔다.
with Usd.EditContext(stage, recording_layer):
    follow = UsdGeom.Camera.Define(stage, FOLLOW_PATH)
    follow.CreateHorizontalApertureAttr(33.0).Set(33.0)
    follow.CreateVerticalApertureAttr(25.0).Set(25.0)
    follow.CreateFocalLengthAttr(16.0).Set(16.0)
    follow.CreateProjectionAttr(UsdGeom.Tokens.perspective)
    follow.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0)).Set(Gf.Vec2f(0.05, 100.0))
    follow_op = follow.MakeMatrixXform()
    # 천장 판만 숨겨 위에서 로봇을 볼 수 있게 한다.
    for path in CEILING_PATHS:
        ceiling = UsdGeom.Imageable(stage.GetPrimAtPath(path))
        if ceiling:
            ceiling.MakeInvisible()

top.viewport_api.camera_path = TOP_PATH
right = create_viewport_window(name="AMR Follow", width=720, height=570, camera_path=FOLLOW_PATH)
if not right:
    session.subLayerPaths.remove(recording_layer.identifier)
    top.viewport_api.camera_path = original_camera
    raise RuntimeError("추가 뷰포트를 만들지 못했습니다.")

app = omni.kit.app.get_app()
timeline = omni.timeline.get_timeline_interface()
ARM_AXES = tuple(f"joint_{index}" for index in range(1, 7))
ARM_MODEL = "/World/arm_amr/m0609_2fgp20"
TOOL_PATH = f"{ARM_MODEL}/Tool_2FGP20/Housing"
arm_model = stage.GetPrimAtPath(ARM_MODEL)
arm_targets = [
    prim.GetAttribute("drive:angular:physics:targetPosition")
    for prim in Usd.PrimRange(arm_model)
    if prim.GetName() in ARM_AXES
] if arm_model else []
tracking = {
    "views": None, "arm_view": None, "arm_indices": None, "tool_view": None, "center": None,
    "eye": None, "span": None, "last": 0.0, "arm_until": 0.0, "blend": 0.0,
    "angle": None, "angle_at": 0.0, "mode": "both", "error": None,
    "targets": None, "retry_at": 0.0,
}
query = omni.physx.get_physx_scene_query_interface()

def reset_views():
    for key in ("views", "arm_view", "arm_indices", "tool_view"):
        tracking[key] = None

def robot_state():
    playing = timeline.is_playing()
    targets = tuple(attribute.Get() for attribute in arm_targets if attribute)
    previous_targets = tracking["targets"]
    tracking["targets"] = targets
    # PhysX 뷰를 다시 잡는 동안에는 팔 드라이브 목표각이 바뀌었는지 확인한다.
    commanded = playing and previous_targets is not None and targets != previous_targets
    if playing and time.monotonic() >= tracking["retry_at"]:
        try:
            if tracking["views"] is None:
                sim = SimulationManager.get_physics_sim_view()
                tracking["views"] = [sim.create_rigid_body_view(path) for path in ROBOT_PATHS]
                if stage.GetPrimAtPath(TOOL_PATH):
                    tracking["tool_view"] = sim.create_rigid_body_view(TOOL_PATH)
                arm_view = sim.create_articulation_view(ROBOT_PATHS[0])
                names = list(arm_view.shared_metatype.dof_names)
                tracking["arm_indices"] = [names.index(name) for name in ARM_AXES]
                tracking["arm_view"] = arm_view
            bases = [Gf.Vec3d(*map(float, view.get_transforms().reshape(-1)[:3])) for view in tracking["views"]]
            speeds = tracking["arm_view"].get_dof_velocities().reshape(-1)
            moving = any(abs(float(speeds[i])) > 0.075 for i in tracking["arm_indices"])
            tool_view = tracking["tool_view"]
            tool = Gf.Vec3d(*map(float, tool_view.get_transforms().reshape(-1)[:3])) if tool_view else None
            return bases[0], bases[1], tool, moving
        except Exception:
            # PhysX가 장면 전환 직후 무효화되면 USD 위치로 추적을 이어간다.
            reset_views()
            tracking["retry_at"] = time.monotonic() + 1.0
    elif not playing:
        reset_views()
    cache = UsdGeom.XformCache()
    bases = [cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation() for path in ROBOT_PATHS]
    tool_prim = stage.GetPrimAtPath(TOOL_PATH)
    tool = cache.GetLocalToWorldTransform(tool_prim).ExtractTranslation() if tool_prim else None
    return bases[0], bases[1], tool, commanded

def arm_shot(arm, tray, tool, span, now):
    # 벽을 가로지르는 시점을 피하고, 팔과 트레이가 같이 보이는 방향을 유지한다.
    look_at = (arm * 0.65 + tray * 0.35) + Gf.Vec3d(0, 0, 0.72)
    if tool is not None:
        look_at = look_at * 0.72 + tool * 0.28
    radius = max(1.66, 1.40 + span * 0.55)
    elevation = max(1.55, 1.33 + span * 0.30)
    if min(arm[2], tray[2]) < -2.0:
        elevation = min(elevation, 2.05)
    if tracking["angle"] is None or now - tracking["angle_at"] > 0.65:
        axis = arm - tray
        facing = math.atan2(axis[1], axis[0]) if span > 0.15 else -math.pi / 2.0
        candidates = [facing + delta for delta in (math.pi / 2, -math.pi / 2, math.pi / 4, -math.pi / 4)]
        previous = tracking["angle"]
        if previous is not None:
            candidates.insert(0, previous)
        targets = (arm + Gf.Vec3d(0, 0, 0.85), tray + Gf.Vec3d(0, 0, 0.73))
        if tool is not None:
            targets += (tool,)

        def clearance_score(angle):
            pos = look_at + Gf.Vec3d(math.cos(angle) * radius, math.sin(angle) * radius, elevation)
            score = 0.2 if angle == previous else 0.0
            for target in targets:
                delta = target - pos
                dist = delta.GetLength()
                direction = delta / max(dist, 0.001)
                # 목표 부품 자체와 마지막 접촉은 가림으로 세지 않는다.
                hit = query.raycast_closest(tuple(pos), tuple(direction), max(dist - 0.22, 0.01))
                if not hit.get("hit") or str(hit.get("rigidBody", "")).startswith(("/World/arm_amr", "/World/tray_amr")):
                    score += 1.0
            return score

        tracking["angle"] = max(candidates, key=clearance_score)
        tracking["angle_at"] = now
    angle = tracking["angle"]
    eye = look_at + Gf.Vec3d(math.cos(angle) * radius, math.sin(angle) * radius, elevation)
    return eye, look_at

def update_follow(_event):
    if omni.usd.get_context().get_stage() != stage:
        return
    now = time.monotonic()
    elapsed = now - tracking["last"]
    if elapsed < 0.045:
        return
    tracking["last"] = now
    try:
        arm, tray, tool, moving = robot_state()
        span = (arm - tray).GetLength()
        if moving:
            tracking["arm_until"] = now + 1.35
        active = now < tracking["arm_until"]
        alpha = 1.0 - math.exp(-elapsed / 0.36)
        blend = (1.0 - alpha) * tracking["blend"] + alpha * float(active)
        tracking["blend"] = blend
        center = (arm + tray) * 0.5 + Gf.Vec3d(0, 0, 0.52)
        height = max(2.6, 2.25 + span * 0.75)
        if min(arm[2], tray[2]) < -2.0:
            height = min(height, 2.85)
        eye = center + Gf.Vec3d(0.55, -0.74, height)
        if blend > 0.01:
            close_eye, close_center = arm_shot(arm, tray, tool, span, now)
            eye = eye * (1.0 - blend) + close_eye * blend
            center = center * (1.0 - blend) + close_center * blend
        if tracking["eye"] is not None:
            eye = tracking["eye"] * (1.0 - alpha) + eye * alpha
            center = tracking["center"] * (1.0 - alpha) + center * alpha
        tracking.update(eye=eye, center=center, span=span, mode="arm" if active else "both", error=None)
        with Usd.EditContext(stage, recording_layer):
            follow_op.Set(camera_pose(eye, center))
    except Exception as exc:
        tracking["error"] = repr(exc)

update_follow(None)
subscription = app.get_update_event_stream().create_subscription_to_pop(update_follow, name="echo_amr_follow")

async def dock_recording_views():
    # Kit 기본 분할 뷰포트와 같은 방식으로 기존 Viewport의 오른쪽에 도킹한다.
    right.deferred_dock_in(top.title)
    for _ in range(3):
        await app.next_update_async()
    ui.Workspace.get_window(right.title).dock_in(
        ui.Workspace.get_window(top.title), ui.DockPosition.RIGHT, 0.5)
    await app.next_update_async()
    right.dock_tab_bar_visible = True
    top.dock_tab_bar_visible = True
    right.viewport_api.updates_enabled = True
    top.viewport_api.updates_enabled = True

dock_task = asyncio.ensure_future(dock_recording_views())


def stop_recording_views():
    # 다시 실행하거나 옵션을 끌 때 이전 창, 카메라와 프레임 콜백을 정리한다.
    dock_task.cancel()
    subscription.unsubscribe()
    right.destroy()
    if recording_layer.identifier in session.subLayerPaths:
        session.subLayerPaths.remove(recording_layer.identifier)
    top.viewport_api.camera_path = original_camera
    del builtins._echo_recording_views


builtins._echo_recording_views = {
    "top": top, "follow_window": right, "tracking": tracking,
    "dock_task": dock_task, "stop": stop_recording_views,
}
print("@@recording_views_ready")
