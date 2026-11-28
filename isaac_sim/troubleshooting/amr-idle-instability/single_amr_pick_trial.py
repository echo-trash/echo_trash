"""현재 비교 월드에서 Play로 첫 번째 M0609 파지 시험을 시작합니다."""
import asyncio
import builtins
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from pxr import UsdPhysics

ROBOT = "M0609"
ROOT = f"/World/ArmComparison/{ROBOT}/ArmAMR"
DRIVE_DISTANCE_M = 0.80
WHEEL_RADIUS_M = 0.09
WHEELS = ("fl", "fr", "rl", "rr")


def install_pick_trial(namespace, context, timeline, app, physics, prepare, grasp):
    stage = context.get_stage()
    if timeline.is_playing():
        raise RuntimeError("시험을 등록하기 전에 Stop을 누르세요.")
    prepare(stage)
    output = Path(mkdtemp(prefix="echo-amr-pick-"))
    namespace["gettempdir"] = lambda: str(output)
    wheels = [
        UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"{ROOT}/joints/{name}_wheel"), "angular")
        for name in WHEELS
    ]
    steering = [
        UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"{ROOT}/joints/{name}_steering_joint"), "angular")
        for name in WHEELS
    ]

    def set_speed(speed):
        for drive in wheels:
            drive.GetTargetVelocityAttr().Set(math.degrees(speed / WHEEL_RADIUS_M))

    async def trial():
        task = None
        result = {"robot": ROBOT, "phase": "drive", "max_tilt_deg": 0., "max_base_z_change_m": 0.}
        try:
            for drive in steering:
                drive.GetTargetPositionAttr().Set(90.)
            for _ in range(90):
                await app.next_update_async()
                if not timeline.is_playing():
                    raise RuntimeError("시험이 중단되었습니다.")
            sim = physics.create_simulation_view("numpy")
            base = sim.create_rigid_body_view(f"{ROOT}/base_link")
            origin = base.get_transforms()[0].copy()

            async def sample():
                await app.next_update_async()
                if not timeline.is_playing() or context.get_stage() != stage:
                    raise RuntimeError("시험이 중단되었습니다.")
                pose = base.get_transforms()[0]
                dx, dy, dz = pose[:3] - origin[:3]
                tilt = math.degrees(math.acos(np.clip(1. - 2.*(pose[3]**2 + pose[4]**2), -1., 1.)))
                result["max_tilt_deg"] = max(result["max_tilt_deg"], tilt)
                result["max_base_z_change_m"] = max(result["max_base_z_change_m"], abs(float(dz)))
                if tilt > 3. or abs(dz) > .035 or abs(dx) > .12 or not -.08 < dy < .95:
                    raise RuntimeError("차체 자세 또는 이동 범위가 시험 한계를 벗어났습니다.")
                return float(dy)

            # 목표까지 0.10 m/s 이하로 이동하고 남은 거리에 맞춰 감속합니다.
            for _ in range(1200):
                distance = await sample()
                result["approach_m"] = distance
                remaining = DRIVE_DISTANCE_M - distance
                if remaining <= .015:
                    break
                set_speed(min(.10, max(.025, remaining * .7)))
            else:
                raise RuntimeError("차체가 제한 시간 내에 접근하지 못했습니다.")
            set_speed(0.)
            for _ in range(60):
                await sample()
            result["phase"] = "grasp"
            hold_position = float(base.get_transforms()[0, 1] - origin[1])
            task = asyncio.create_task(grasp(ROBOT, sim))
            while not task.done():
                if abs(await sample() - hold_position) > .05:
                    raise RuntimeError("파지 중 차체가 정차 위치에서 5 cm 넘게 밀렸습니다.")
            await task
            grasp_result = json.loads((output / f"echo_north_follow_{ROBOT}.json").read_text())
            result["phase"] = "complete"
            result["success"] = bool(grasp_result.get(ROBOT, {}).get("success", False))
        except Exception as exc:
            result["error"] = str(exc)
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if timeline.is_playing() and context.get_stage() == stage:
                timeline.pause()
        finally:
            if context.get_stage() == stage:
                set_speed(0.)
                if not timeline.is_playing() and timeline.get_current_time() == 0.:
                    for drive in steering:
                        drive.GetTargetPositionAttr().Set(0.)
            (output / "base_motion.json").write_text(json.dumps(result, indent=2))

    old = getattr(builtins, "_echo_single_amr_pick", None)
    if old:
        old["subscription"].unsubscribe()
    state = {"task": None, "output": str(output)}

    def on_event(event):
        import omni.timeline
        if (event.type == int(omni.timeline.TimelineEventType.PLAY)
                and context.get_stage() == stage
                and timeline.get_current_time() < .05
                and (state["task"] is None or state["task"].done())):
            state["task"] = asyncio.ensure_future(trial())

    state["subscription"] = timeline.get_timeline_event_stream().create_subscription_to_pop(
        on_event, name="Echo Trash single AMR pick trial"
    )
    builtins._echo_single_amr_pick = state
    return output
