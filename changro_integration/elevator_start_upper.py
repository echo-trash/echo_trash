#!/usr/bin/env python3
"""엘리베이터 카를 처음부터 2층(윗층)에 두기 (Stop 상태에서 실행).

jhk 장면은 카가 B1(관절 0)에서 시작 → 로봇이 2층에서 호출하면 카가 올라올 때까지 기다림.
여기서는 Play 전에 카 몸체를 층 높이(3.31 m)만큼 올리고 승강 관절(CarLiftJoint) 목표도 그 높이로 맞춤.
→ Play 하면 카가 2층에 서 있고, elevator_robot.py 는 카 높이를 읽어 floor='upper' 로 시작.
isaac_proxy.py 는 장면을 새로 만들 때(setup_scene 직후) 자동으로 적용함.

사용: python3 changro_integration/elevator_start_upper.py [--play]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 같은 폴더의 closed_loop_grasp
from closed_loop_grasp.isaac_adapter import IsaacRemoteSession  # noqa: E402

CODE = r"""
import omni.usd, omni.timeline
from pxr import Gf, UsdGeom, UsdPhysics
tl = omni.timeline.get_timeline_interface()
st = omni.usd.get_context().get_stage()
ROOT = "/World/Corridor_All/ElevatorSystem"
H = 0.010 - (-3.300)                                   # second_floor/elevator_controller.FLOOR_HEIGHT
car, jp = st.GetPrimAtPath(ROOT + "/Car"), st.GetPrimAtPath(ROOT + "/CarLiftJoint")
if tl.is_playing():
    print("@@playing: Stop 후 실행하세요")
elif not (car.IsValid() and jp.IsValid()):
    print("@@no_elevator")
else:
    drv = UsdPhysics.DriveAPI.Get(jp, "linear")
    # 몇 번 실행해도 같은 결과: 카 원점 높이를 'B1 높이(관절 기준점 z) + 층 높이' 로 절대값 지정 (Stop 뒤 값이 B1/2층 어느 쪽이든)
    z_up = float(UsdPhysics.PrismaticJoint(jp).GetLocalPos0Attr().Get()[2]) + H
    t = car.GetAttribute("xformOp:translate")
    v = t.Get(); t.Set(type(v)(v[0], v[1], z_up))
    drv.GetTargetPositionAttr().Set(float(H))
    print(f"@@car_upper (카 z {z_up:.3f} m, 관절 목표 {H:.3f} m)")
# 이전 실행의 엘리베이터 제어기(elevator_robot.RobotElevator)가 남아 있으면 그 상태도 2층으로 (안 하면 매 프레임 B1 목표를 보냄)
import builtins
r = getattr(builtins, "_elev_robot", None)
if r is not None and not tl.is_playing():
    r.floor, r.target, r.car_cmd, r.phase, r.reserved, r.after = "upper", "upper", float(H), "idle", False, None
    r.door_cmd = {"upper": 0.0, "lower": 0.0}
    print("@@ctrl_upper")
"""


def apply(s) -> str:
    out = s.run_code(CODE)
    return ", ".join(l[2:] for l in out.splitlines() if l.startswith("@@"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.1")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--play", action="store_true", help="적용 후 Play 하고 카 높이 확인")
    a = ap.parse_args()
    s = IsaacRemoteSession(host=a.host, port=a.port, timeout=60)
    print("[elev]", apply(s))
    if a.play:
        import time
        s.run_code("import omni.timeline; omni.timeline.get_timeline_interface().play(); print('play')")
        time.sleep(4)
        print("[elev] 카 높이:", s.run_code(
            "import omni.usd; from pxr import UsdGeom; st=omni.usd.get_context().get_stage(); "
            "print(round(UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath('/World/Corridor_All/ElevatorSystem/Car')).ExtractTranslation()[2], 3))").splitlines()[-1],
              "(2층 ≈ 0.01, B1 ≈ -3.30 기준 카 원점)")
