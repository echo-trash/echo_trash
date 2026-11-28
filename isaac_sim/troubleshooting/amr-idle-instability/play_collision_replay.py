"""Stop 상태의 충돌 시험 복사본에서 Play에 빈 그리퍼 재현을 연결합니다."""
import asyncio
import builtins
import json
from pathlib import Path

import carb.settings
import numpy as np
import omni.kit.app
import omni.physics.tensors
import omni.timeline
import omni.usd
from omni.physx.bindings import _physx
from pxr import UsdPhysics

CELL = "/World/ArmComparison/M0609"
ARM_BASE = CELL + "/ArmAMR/base_link"


def install(report_path, output_path):
    ctx = omni.usd.get_context()
    stage = ctx.get_stage()
    timeline = omni.timeline.get_timeline_interface()
    app = omni.kit.app.get_app()
    if Path(stage.GetRootLayer().identifier).name != "collision_trial.usda":
        raise RuntimeError("충돌 시험 복사본에서 실행하세요.")
    if timeline.is_playing() or timeline.get_current_time() != 0.:
        raise RuntimeError("Stop으로 초기 자세를 복원하세요.")
    report = json.loads(Path(report_path).read_text())
    start = np.array(report["start_q_rad"])
    cases = []
    for link in ("link_4", "link_5"):
        hits = [entry["first_overlap"] for entry in report["trials"] if "first_overlap" in entry]
        hits = [hit for hit in hits if f"/Model/{link}/" in hit["colliders"][1]]
        nearby = [hit for hit in hits if np.max(np.abs(hit["q_rad"] - start)) < .6]
        cases.append((link, max(nearby, key=lambda hit: hit["overlap_radius_m"])))
    # 명령은 팔 관절에만 보냅니다. 바퀴와 그리퍼는 시작 상태를 유지합니다.
    async def replay():
        result = {"cases": []}
        path = Path(output_path)
        try:
            for _ in range(12):
                await app.next_update_async()
            sim = omni.physics.tensors.create_simulation_view("numpy")
            arm = sim.create_articulation_view(ARM_BASE)
            assert arm.count == 1
            names = list(arm.shared_metatype.dof_names)
            indexes = [names.index(f"joint_{i}") for i in range(1, 7)]
            row = np.array([0], dtype=np.int32)
            drives = arm.get_dof_position_targets().copy()

            async def move(goal, seconds):
                origin = arm.get_dof_positions()[0, indexes].copy()
                begin = timeline.get_current_time()
                while True:
                    if not timeline.is_playing() or ctx.get_stage() != stage:
                        raise RuntimeError("재현이 중단됐습니다.")
                    blend = min(1., (timeline.get_current_time() - begin) / seconds)
                    drives[0, indexes] = origin + (goal - origin) * blend**2 * (3 - 2 * blend)
                    arm.set_dof_position_targets(drives, row)
                    if blend == 1.:
                        return
                    await app.next_update_async()

            for link, hit in cases:
                goal = np.asarray(hit["q_rad"])
                ctx.get_selection().set_selected_prim_paths(
                    [CELL + f"/Model/{link}", CELL + "/Tool_2FGP20/Housing"], False)
                await move(goal, 4.)
                await move(goal, 5.)
                actual = arm.get_dof_positions()[0, indexes]
                result["cases"].append({
                    "link": link, "target_q_rad": goal.tolist(), "actual_q_rad": actual.tolist(),
                    "max_error_rad": float(np.max(np.abs(actual - goal))),
                    "predicted_overlap_radius_m": hit["overlap_radius_m"],
                })
                path.write_text(json.dumps(result, indent=2) + "\n")
                if link != cases[-1][0]:
                    await move(start, 4.)
            result["completed"] = True
        except Exception as exc:
            result["error"] = str(exc)
        finally:
            path.write_text(json.dumps(result, indent=2) + "\n")
            if timeline.is_playing() and ctx.get_stage() == stage:
                timeline.pause()

    old = getattr(builtins, "_echo_collision_replay", None)
    if old:
        old["subscription"].unsubscribe()
    old_pick = getattr(builtins, "_echo_single_amr_pick", None)
    if old_pick:
        old_pick["subscription"].unsubscribe()
        del builtins._echo_single_amr_pick
    settings = carb.settings.get_settings()
    settings.set(_physx.SETTING_DISPLAY_COLLIDERS, 1)
    ctx.get_selection().set_selected_prim_paths(
        [CELL + "/Model/link_4", CELL + "/Tool_2FGP20/Housing"], False)
    state = {"task": None, "output": str(output_path)}

    def event_received(event):
        if (event.type == int(omni.timeline.TimelineEventType.PLAY)
                and ctx.get_stage() == stage and timeline.get_current_time() < .05
                and (state["task"] is None or state["task"].done())):
            state["task"] = asyncio.ensure_future(replay())

    assert UsdPhysics.ArticulationRootAPI.Get(stage, ARM_BASE)
    state["subscription"] = timeline.get_timeline_event_stream().create_subscription_to_pop(
        event_received, name="Echo Trash collision replay")
    builtins._echo_collision_replay = state
