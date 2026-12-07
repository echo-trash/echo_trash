"""Isaac Sim용 OnRobot 2FGP20 대칭 파지 제어기.

이 모듈은 M1013의 /World/M1013/Tool_2FGP20 경로에 있는 두 프리즘 관절을
대칭으로 닫고, 양쪽 핑거 접촉력이 안정적으로 감지될 때만 파지 성공을 반환합니다.
Isaac Sim Python 환경에서 asyncio 태스크로 호출해야 합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


DEFAULT_TOOL_PATH = "/World/M1013/Tool_2FGP20"
CLOSE_STEP_M = 0.001
CONTACT_FORCE_N = 40.0
STABLE_CONTACT_FRAMES = 8
MAX_CLOSE_FRAMES = 600


@dataclass(frozen=True)
class GraspResult:
    success: bool
    reason: str
    negative_force_n: float
    positive_force_n: float
    negative_target_m: float
    positive_target_m: float
    frames: int


async def create_contact_sensors(tool_path: str = DEFAULT_TOOL_PATH) -> tuple[Any, Any]:
    """각 핑거의 Rigid Body에 전체 접촉을 읽는 센서를 추가합니다."""
    from isaacsim.sensors.physics import ContactSensor
    import omni.usd
    import omni.kit.app
    from pxr import UsdPhysics

    stage = omni.usd.get_context().get_stage()
    sensors = []
    for side in ("Negative", "Positive"):
        body_path = f"{tool_path}/Finger{side}"
        if not stage.GetPrimAtPath(body_path).IsValid():
            raise RuntimeError(f"그리퍼 핑거를 찾을 수 없습니다: {body_path}")
        # 센서는 CollisionAPI가 붙은 실리콘 패드 메시 아래에 두어 실제 접촉을 읽습니다.
        candidates = [
            prim for prim in stage.Traverse()
            if str(prim.GetPath()).startswith(body_path + "/")
            and "Siliconepart" in str(prim.GetPath())
            and prim.GetTypeName() == "Mesh"
            and prim.HasAPI(UsdPhysics.CollisionAPI)
        ]
        if not candidates:
            raise RuntimeError(f"실리콘 패드 콜라이더를 찾을 수 없습니다: {body_path}")
        sensor_path = str(candidates[0].GetPath()) + "/ContactSensor"
        # radius=-1은 해당 핑거 Rigid Body의 접촉력을 합산해 읽습니다.
        sensors.append(
            ContactSensor(
                prim_path=sensor_path,
                name=f"2fgp20_{side.lower()}_contact",
                min_threshold=0.0,
                max_threshold=1000.0,
                radius=-1,
            )
        )
    # PhysX가 센서 프림을 등록한 다음 핸들을 초기화합니다.
    await omni.kit.app.get_app().next_update_async()
    for sensor in sensors:
        sensor.initialize()
    return sensors[0], sensors[1]


def set_open(stage: Any, tool_path: str = DEFAULT_TOOL_PATH) -> None:
    """두 핑거를 설정된 열린 기준점(관절 목표 0m)으로 되돌립니다."""
    for joint_name in ("FingerNegativeSlide", "FingerPositiveSlide"):
        joint = stage.GetPrimAtPath(f"{tool_path}/{joint_name}")
        if not joint.IsValid():
            raise RuntimeError(f"그리퍼 관절을 찾을 수 없습니다: {joint_name}")
        joint.GetAttribute("drive:linear:physics:targetPosition").Set(0.0)


async def close_until_contact(
    negative_sensor: Any,
    positive_sensor: Any,
    *,
    tool_path: str = DEFAULT_TOOL_PATH,
    contact_force_n: float = CONTACT_FORCE_N,
    stable_frames: int = STABLE_CONTACT_FRAMES,
    max_frames: int = MAX_CLOSE_FRAMES,
) -> GraspResult:
    """두 핑거를 천천히 닫고 양쪽 접촉력이 유지될 때만 파지를 확정합니다.

    한쪽이 먼저 닿으면 그쪽 목표를 유지하고 반대쪽만 조금씩 이동해 상자를
    한쪽으로 밀지 않도록 합니다. 관절 끝까지 닫혀도 양쪽 접촉이 없으면 실패입니다.
    """
    import omni.kit.app
    import omni.timeline
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_playing():
        return GraspResult(False, "physics_not_playing", 0.0, 0.0, 0.0, 0.0, 0)

    negative_path = f"{tool_path}/FingerNegativeSlide"
    positive_path = f"{tool_path}/FingerPositiveSlide"
    negative_joint = stage.GetPrimAtPath(negative_path)
    positive_joint = stage.GetPrimAtPath(positive_path)
    if not negative_joint.IsValid() or not positive_joint.IsValid():
        raise RuntimeError("2FGP20 프리즘 관절을 찾을 수 없습니다.")

    negative_drive = negative_joint.GetAttribute("drive:linear:physics:targetPosition")
    positive_drive = positive_joint.GetAttribute("drive:linear:physics:targetPosition")
    negative_target = float(negative_drive.Get() or 0.0)
    positive_target = float(positive_drive.Get() or 0.0)
    negative_limit = float(negative_joint.GetAttribute("physics:upperLimit").Get())
    positive_limit = float(positive_joint.GetAttribute("physics:lowerLimit").Get())
    negative_contact_frames = 0
    positive_contact_frames = 0
    both_stable = 0
    negative_force = positive_force = 0.0
    app = omni.kit.app.get_app()

    for frame in range(1, max_frames + 1):
        negative_frame = negative_sensor.get_current_frame() or {}
        positive_frame = positive_sensor.get_current_frame() or {}
        negative_force = float(negative_frame.get("force", 0.0))
        positive_force = float(positive_frame.get("force", 0.0))

        negative_contact_frames = (
            negative_contact_frames + 1 if negative_force >= contact_force_n else 0
        )
        positive_contact_frames = (
            positive_contact_frames + 1 if positive_force >= contact_force_n else 0
        )
        if (
            negative_contact_frames >= stable_frames
            and positive_contact_frames >= stable_frames
        ):
            both_stable += 1
        else:
            both_stable = 0

        if both_stable >= stable_frames:
            return GraspResult(
                True, "bilateral_contact_stable", negative_force, positive_force,
                negative_target, positive_target, frame
            )

        # 이 USD에서는 Negative 관절의 +방향과 Positive 관절의 -방향이 안쪽 닫힘입니다.
        if negative_contact_frames < stable_frames and negative_target < negative_limit:
            negative_target = min(negative_limit, negative_target + CLOSE_STEP_M)
            negative_drive.Set(negative_target)
        if positive_contact_frames < stable_frames and positive_target > positive_limit:
            positive_target = max(positive_limit, positive_target - CLOSE_STEP_M)
            positive_drive.Set(positive_target)

        await app.next_update_async()

    return GraspResult(
        False, "contact_not_confirmed_before_joint_limit", negative_force,
        positive_force, negative_target, positive_target, max_frames
    )
