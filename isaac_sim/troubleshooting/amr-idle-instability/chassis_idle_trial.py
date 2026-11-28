"""Isaac Sim에서 현재 비교 월드를 복제해 차체 단독 정지 시험을 준비합니다."""
import asyncio
import builtins
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import omni.kit.app
import omni.physics.tensors
import omni.timeline
import omni.usd
from omni.kit.viewport.utility import get_active_viewport
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils
from scipy.spatial.transform import Rotation

TRIAL_SECONDS = 20.0
WHEEL_RADIUS_M = 0.09
ROBOT_GROUP = "/World/ArmComparison"
WHEEL_NAMES = ("fl", "fr", "rl", "rr")
CAMERA = "/World/RobotTestCamera"


async def measure(stage, output):
    timeline = omni.timeline.get_timeline_interface()
    app = omni.kit.app.get_app()
    histories = {}
    start = timeline.get_current_time()
    elapsed = 0.
    try:
        await app.next_update_async()
        sim = omni.physics.tensors.create_simulation_view("numpy")
        views = {}
        for cell in stage.GetPrimAtPath(ROBOT_GROUP).GetChildren():
            amr = str(cell.GetPath()) + "/ArmAMR"
            links = ["base_link", *(name + "_wheel_link" for name in WHEEL_NAMES)]
            views[cell.GetName()] = [sim.create_rigid_body_view(f"{amr}/{link}") for link in links]
            histories[cell.GetName()] = []
        while timeline.is_playing() and omni.usd.get_context().get_stage() == stage:
            elapsed = timeline.get_current_time() - start
            for name, parts in views.items():
                row = [p.get_transforms()[0].copy() for p in parts]
                histories[name].append((elapsed, row))
            if elapsed >= TRIAL_SECONDS:
                break
            await app.next_update_async()
    finally:
        result = {"duration_s": elapsed, "completed": elapsed >= TRIAL_SECONDS, "robots": {}}
        for name, history in histories.items():
            if not history:
                continue
            poses = np.asarray([row for _, row in history])
            base = poses[:, 0]
            tilt = np.rad2deg(np.arccos(np.clip(
                Rotation.from_quat(base[:, 3:]).apply([0, 0, 1])[:, 2], -1, 1
            )))
            result["robots"][name] = {
                "base_z_min_m": float(base[:, 2].min()),
                "base_z_max_m": float(base[:, 2].max()),
                "max_tilt_deg": float(tilt.max()),
                "max_planar_drift_m": float(np.max(np.linalg.norm(base[:, :2]-base[0, :2], axis=1))),
                "wheel_clearance_estimate_peak_m": (poses[:, 1:, 2].max(axis=0)-WHEEL_RADIUS_M).tolist(),
                "samples": [
                    {"time_s": t, "base_xyz_m": b[:3].tolist(), "tilt_deg": float(a),
                     "wheel_center_z_m": row[1:, 2].tolist()}
                    for (t, _), b, a, row in zip(history, base, tilt, poses)
                ],
            }
        output.write_text(json.dumps(result, indent=2))


def reset_chassis(amr):
    # 이전 실행에서 저장된 위치와 속도 대신 원본 USD의 바퀴 자세로 시작합니다.
    spec = next(spec for spec in amr.GetPrimStack()
                if any(ref.assetPath for ref in spec.referenceList.GetAppliedItems()))
    ref = next(ref for ref in spec.referenceList.GetAppliedItems() if ref.assetPath)
    source_stage = Usd.Stage.Open(Sdf.ComputeAssetPathRelativeToLayer(spec.layer, ref.assetPath))
    source = source_stage.GetPrimAtPath(ref.primPath) if ref.primPath else source_stage.GetDefaultPrim()
    for body in amr.GetChildren():
        if not body.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        original = source.GetChild(body.GetName())
        if not original:
            raise RuntimeError(f"원본 차체 링크가 없습니다: {body.GetPath()}")
        xf = UsdGeom.Xformable(body)
        original_xf = UsdGeom.Xformable(original)
        matrix = original_xf.GetLocalTransformation()
        xf.MakeMatrixXform().Set(matrix)
        api = UsdPhysics.RigidBodyAPI(body)
        api.CreateVelocityAttr().Set(Gf.Vec3f(0))
        api.CreateAngularVelocityAttr().Set(Gf.Vec3f(0))
    for wheel in WHEEL_NAMES:
        for joint_name in (wheel + "_wheel", wheel + "_steering_joint"):
            joint = amr.GetChild("joints").GetChild(joint_name)
            drive = UsdPhysics.DriveAPI.Get(joint, "angular")
            drive.GetTargetPositionAttr().Set(0.)
            drive.GetTargetVelocityAttr().Set(0.)
            for attr in ("state:angular:physics:position", "state:angular:physics:velocity"):
                value = joint.GetAttribute(attr)
                if value:
                    value.Set(0.)
    # 바퀴 외형의 최저점을 평평한 시험 바닥 z=0에 맞춥니다.
    xf = UsdGeom.Xformable(amr)
    matrix = xf.GetLocalTransformation()
    matrix.SetTranslateOnly(Gf.Vec3d(0))
    op = xf.MakeMatrixXform()
    op.Set(matrix)
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    bottom = min(bbox.ComputeWorldBound(amr.GetChild(wheel + "_wheel_link"))
                 .ComputeAlignedRange().GetMin()[2] for wheel in WHEEL_NAMES)
    matrix.SetTranslateOnly(Gf.Vec3d(0, 0, -bottom))
    op.Set(matrix)


async def prepare():
    ctx = omni.usd.get_context()
    timeline = omni.timeline.get_timeline_interface()
    app = omni.kit.app.get_app()
    stage = ctx.get_stage()
    group = stage.GetPrimAtPath(ROBOT_GROUP)
    if not group or len(group.GetChildren()) != 6:
        raise RuntimeError("먼저 여섯 대가 있는 비교 월드를 여세요.")
    timeline.stop()
    for _ in range(12):
        await app.next_update_async()

    folder = Path(mkdtemp(prefix="echo-amr-idle-"))
    baseline = folder / "input_snapshot.usda"
    trial = folder / "chassis_only.usda"
    # 세션에만 있는 비교 배치도 보존하고 외부 USD 참조는 유지합니다.
    merged = UsdUtils.FlattenLayerStack(stage)
    if not merged.Export(str(baseline)) or not merged.Export(str(trial)):
        raise RuntimeError("시험 월드 백업에 실패했습니다.")
    ok, error = await ctx.open_stage_async(str(trial))
    if not ok:
        raise RuntimeError(error)
    stage = ctx.get_stage()
    for cell in stage.GetPrimAtPath(ROBOT_GROUP).GetChildren():
        for name in ("WristMount", "Tool_2FGP20", "Model"):
            prim = cell.GetChild(name)
            if prim:
                prim.SetActive(False)
        amr = cell.GetChild("ArmAMR")
        joints = amr.GetChild("joints")
        for name in ("arm_base_joint", "arm_mount_joint"):
            joints.GetChild(name).SetActive(False)
        amr.GetChild("arm_mount_link").SetActive(False)
        reset_chassis(amr)
    stage.GetRootLayer().Save()
    v = get_active_viewport()
    if v and stage.GetPrimAtPath(CAMERA):
        v.camera_path = CAMERA

    previous = getattr(builtins, "_echo_chassis_idle", None)
    if previous:
        previous["subscription"].unsubscribe()
    state = {"task": None}

    def play(event):
        if event.type != int(omni.timeline.TimelineEventType.PLAY) or ctx.get_stage() != stage:
            return
        if state["task"] is None or state["task"].done():
            state["task"] = asyncio.ensure_future(measure(stage, folder / "measurements.json"))

    state["subscription"] = timeline.get_timeline_event_stream().create_subscription_to_pop(
        play, name="Echo Trash chassis idle trial"
    )
    state["folder"] = str(folder)
    builtins._echo_chassis_idle = state
    print(f"READY: {folder}")


asyncio.ensure_future(prepare())
