"""Isaac Sim Script Editor에서 실행해 복도 IK 시험을 준비합니다."""
import asyncio
import builtins
import os
import runpy
from pathlib import Path

import carb
import omni.kit.app
import omni.physics.tensors
import omni.timeline
import omni.usd
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, Usd, UsdGeom, UsdPhysics


def prepare_body_only_bag(stage, bag):
    """보이는 몸통과 충돌체를 한 강체에 두고 매듭을 시험 장면에서 제외합니다."""
    mesh = bag.GetChild("Bag_body").GetChild("Bag_body")
    if not mesh or not mesh.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("20 L 봉투의 몸통 충돌체를 찾을 수 없습니다.")
    time = Usd.TimeCode.Default()
    bounds = UsdGeom.BBoxCache(time, ["default", "render"])
    body_range = bounds.ComputeWorldBound(mesh).ComputeAlignedRange()
    if body_range.IsEmpty():
        raise RuntimeError("20 L 봉투의 몸통 경계가 비어 있습니다.")

    transforms = UsdGeom.XformCache(time)
    mesh_world = transforms.GetLocalToWorldTransform(mesh)
    bag_world = Gf.Matrix4d(transforms.GetLocalToWorldTransform(bag))
    bag_world.SetTranslateOnly(body_range.GetMidpoint())

    def set_local_matrix(prim, world_matrix, cache):
        xform = UsdGeom.Xformable(prim)
        reset = xform.GetResetXformStack()
        parent_world = Gf.Matrix4d(1) if reset else cache.GetParentToWorldTransform(prim)
        attr = prim.GetAttribute("xformOp:transform:bodyOnlyTrial")
        op = UsdGeom.XformOp(attr) if attr else xform.AddTransformOp(opSuffix="bodyOnlyTrial")
        op.Set(world_matrix * parent_world.GetInverse())
        xform.SetXformOpOrder([op], reset)

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        tie = bag.GetChild("Tie_flaps")
        if tie:
            tie.SetActive(False)
        # 강체 원점을 몸통 가운데로 옮기면서 몸통의 월드 위치와 방향을 보존합니다.
        set_local_matrix(bag, bag_world, transforms)
        transforms.Clear()
        set_local_matrix(mesh, mesh_world, transforms)

    return body_range.GetMidpoint()


def setup():
    repo = os.environ.get("ECHO_TRASH_ROOT")
    demo = (
        Path(repo) / "assets/robot/mobile_manipulator/demo_bag_pick"
        if repo else Path(__file__).resolve().parent
    )
    timeline = omni.timeline.get_timeline_interface()
    if timeline.is_playing():
        raise RuntimeError("Stop 상태에서 복도 시험을 준비하세요.")

    for name in ("_ap_tl_sub", "_ap_upd_sub", "_fixed_grasp_update", "_m0609_trial_sub"):
        subscription = getattr(builtins, name, None)
        if subscription is not None:
            subscription.unsubscribe()
            setattr(builtins, name, None)
    for name in ("_fixed_grasp_task", "_m0609_trial_task"):
        task = getattr(builtins, name, None)
        if task is not None and not task.done():
            task.cancel()

    reuse_stage = globals().get("REUSE_CURRENT_STAGE", False)
    if not reuse_stage:
        builtins._with_tray = True
        runpy.run_path(str(demo / "setup_scene.py"), init_globals={
            "ARM_ASSET": "mobile_manipulator/mobile_manipulator_m0609c.usd",
        })
        runpy.run_path(str(demo / "spawn_bags.py"), init_globals={
            "ARM_POSE": (-2.2456, -2.45, 180.0),
            "DEMO_BAGS": [("bag20L", (0.27, 0.27, 0.45), 5.0, (0.0, 0.0), 0.0)],
            "BAG_WORLD_CENTER_XY": {"bag20L": (-3.35, -2.72)},
        })
    stage = omni.usd.get_context().get_stage()
    # Play 직후 이전 수동 목표로 팔이 움직이지 않도록 시작 상태에 드라이브를 맞춥니다.
    arm_model = stage.GetPrimAtPath("/World/arm_amr/m0609_2fgp20/Model")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in Usd.PrimRange(arm_model):
            if prim.IsA(UsdPhysics.RevoluteJoint):
                position_deg = prim.GetAttribute("state:angular:physics:position").Get()
                if position_deg is not None:
                    UsdPhysics.DriveAPI.Get(prim, "angular").GetTargetPositionAttr().Set(position_deg)
    # 시험에는 ROS 센서 출력이 필요 없으므로 렌더 센서 그래프를 끕니다.
    for robot in ("arm_amr", "tray_amr"):
        prim = stage.GetPrimAtPath(f"/World/{robot}/ROS_Sensors")
        if prim:
            prim.SetActive(False)
    solver = runpy.run_path(str(demo / "random_grasp_m0609.py"))
    solver["prepare_contact_reports"](stage)
    bag = stage.GetPrimAtPath(builtins._bags[0]["path"])
    if not bag.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError("20 L 봉투 강체가 로드되지 않았습니다.")
    center = prepare_body_only_bag(stage, bag)
    print(f"20 L body-only trial center: {center}")
    if not reuse_stage:
        set_camera_view(eye=[-4.7, -0.8, 2.0], target=[-2.95, -2.7, 0.45])
    app = omni.kit.app.get_app()
    armed = True

    async def run_trial():
        try:
            for _ in range(120):
                await app.next_update_async()
                if not timeline.is_playing():
                    return
            sim = omni.physics.tensors.create_simulation_view("numpy")
            await runpy.run_path(str(demo / "random_grasp_m0609.py"))["run"]("M0609", sim, direct_grasp=True, place_on_tray=True)
        except Exception as exc:
            carb.log_error(f"[M0609 corridor trial] {exc}")

    def on_timeline(event):
        nonlocal armed
        if event.type == int(omni.timeline.TimelineEventType.STOP):
            armed = True
            task = getattr(builtins, "_m0609_trial_task", None)
            if task is not None and not task.done():
                task.cancel()
        elif event.type == int(omni.timeline.TimelineEventType.PLAY) and armed:
            armed = False
            builtins._m0609_trial_task = asyncio.ensure_future(run_trial())

    builtins._m0609_trial_sub = timeline.get_timeline_event_stream().create_subscription_to_pop(on_timeline)
    print("M0609 ready pose, grasp and tray placement trial. Press Play.")


setup()
