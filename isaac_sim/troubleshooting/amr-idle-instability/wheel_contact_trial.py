"""차체 단독 시험에서 Play 전 바퀴 간격과 첫 1초의 PhysX 접촉을 기록합니다."""
import asyncio
import builtins
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import omni.kit.app
import omni.physx
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics

CAPTURE_SECONDS = 1.0
WHEEL_NAMES = ("fl", "fr", "rl", "rr")
FLOOR_PATH = "/World/BlueGridGround/Floor"


def cylinder_bottom(collider, cache):
    # 회전한 원통의 실제 최저점을 구합니다. 외형 메시나 AABB는 사용하지 않습니다.
    cylinder = UsdGeom.Cylinder(collider)
    if not cylinder:
        raise RuntimeError(f"바퀴 충돌체가 원통이 아닙니다: {collider.GetPath()}")
    matrix = cache.GetLocalToWorldTransform(collider)
    axis = "XYZ".index(str(cylinder.GetAxisAttr().Get()))
    basis_z = [matrix.TransformDir(Gf.Vec3d(*[float(i == j) for j in range(3)]))[2]
               for i in range(3)]
    half_height = float(cylinder.GetHeightAttr().Get()) / 2
    radius = float(cylinder.GetRadiusAttr().Get())
    radial = math.sqrt(sum(z*z for i, z in enumerate(basis_z) if i != axis))
    return float(matrix.ExtractTranslation()[2] - abs(basis_z[axis])*half_height - radius*radial)


def install_wheel_contact_trial():
    stage = omni.usd.get_context().get_stage()
    timeline = omni.timeline.get_timeline_interface()
    assert not timeline.is_playing()
    floor = stage.GetPrimAtPath(FLOOR_PATH)
    assert floor.HasAPI(UsdPhysics.CollisionAPI)
    floor_z = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]) \
        .ComputeWorldBound(floor).ComputeAlignedRange().GetMax()[2]
    previous = getattr(builtins, "_echo_wheel_contact_trial", None)
    if previous:
        previous["subscriptions"].clear()
    folder = Path(mkdtemp(prefix="echo-wheel-contact-"))
    wheels = {}
    preplay = {}
    cache = UsdGeom.XformCache()
    for cell in stage.GetPrimAtPath("/World/ArmComparison").GetChildren():
        amr = cell.GetChild("ArmAMR")
        for name in WHEEL_NAMES:
            wheel = amr.GetChild(name + "_wheel_link")
            PhysxSchema.PhysxContactReportAPI.Apply(wheel).CreateThresholdAttr(0.).Set(0.)
            colliders = [p for p in Usd.PrimRange(wheel, Usd.TraverseInstanceProxies())
                         if p.HasAPI(UsdPhysics.CollisionAPI)]
            assert len(colliders) == 1, wheel.GetPath()
            collider = colliders[0]
            path = str(wheel.GetPath())
            wheels[path] = f"{cell.GetName()}/{name}"
            pose = cache.GetLocalToWorldTransform(wheel)
            preplay[wheels[path]] = {
                "collider": str(collider.GetPath()),
                "gap_m": cylinder_bottom(collider, cache) - floor_z,
                "wheel_center_m": list(pose.ExtractTranslation()),
                "wheel_quat_wxyz": [pose.ExtractRotationQuat().GetReal(),
                                    *pose.ExtractRotationQuat().GetImaginary()],
                "velocity_m_s": list(wheel.GetAttribute("physics:velocity").Get() or Gf.Vec3f(0)),
                "angular_velocity_deg_s": list(wheel.GetAttribute("physics:angularVelocity").Get() or Gf.Vec3f(0)),
            }
    assert len(wheels) == 24
    (folder / "preplay.json").write_text(json.dumps({"floor_z_m": floor_z, "wheels": preplay}, indent=2))
    state = {"subscriptions": [], "folder": str(folder), "elapsed_s": 0.,
             "step": 0, "events": [], "done": False}

    def contacts(headers, _):
        if state["done"] or omni.usd.get_context().get_stage() != stage:
            return
        for h in headers:
            actors = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0, h.actor1)]
            if FLOOR_PATH not in actors:
                continue
            wheel = next((wheels[p] for p in actors if p in wheels), None)
            if wheel is not None:
                state["events"].append({"wheel": wheel, "event": int(h.type),
                                        "physics_step_at_callback": state["step"],
                                        "time_s_at_callback": state["elapsed_s"]})

    def physics_step(dt):
        if state["done"] or omni.usd.get_context().get_stage() != stage:
            return
        state["step"] += 1
        state["elapsed_s"] += float(dt)
        if state["elapsed_s"] >= CAPTURE_SECONDS - 1e-7:
            state["done"] = True
            result = {k: state[k] for k in ("step", "elapsed_s", "events")}
            result["wheels_with_floor_events"] = sorted({e["wheel"] for e in state["events"]})
            (folder / "floor_contacts.json").write_text(json.dumps(result, indent=2))

    state["subscriptions"] = [
        omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contacts),
        omni.physx.get_physx_interface().subscribe_physics_step_events(physics_step),
    ]
    builtins._echo_wheel_contact_trial = state
    print(f"READY: {folder}")
