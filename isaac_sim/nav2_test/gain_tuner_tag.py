"""Gain Tuner 창에 우리 AMR 관절이 나오게 Robot Schema 표시를 임시로 붙임 (12-02 jhk)

왜: Isaac 5.1 Gain Tuner 는 관절 목록을 Robot Schema(IsaacRobotAPI 의 robotJoints 관계)에서 읽음.
    build_robot.py 로 만든 우리 AMR USD 에는 이 표시가 없어 로봇을 골라도 표가 비고,
    로그에 "AttributeError: 'JointWidget' object has no attribute 'delegate'" 가 남음.
하는 일: /World/arm_amr (원하면 tray_amr 도) 에 IsaacRobotAPI, 강체에 IsaacLinkAPI, 관절에 IsaacJointAPI 를 붙이고
         robotLinks / robotJoints 관계를 채움. 장면의 **세션 층**에만 씀 → 로봇 USD 파일은 안 바뀜, 장면을 다시 만들면 사라짐.
게인 값 자체는 하나도 안 바꿈. 단, Gain Tuner 창의 'SAVE GAINS TO PHYSICS LAYER'·슬라이더·Test 는 값을 바꾸니 보기만.

실행 (Play 중, 로봇이 가만히 있을 때. 저장소 루트):
  python3 isaac_sim/send_isaac.py isaac_sim/nav2_test/gain_tuner_tag.py
→ Gain Tuner 의 Robot Selection 에서 다른 로봇을 골랐다가 /World/arm_amr 다시 선택 (목록 새로 읽음)
"""
import builtins

import omni.usd
from pxr import Usd, UsdPhysics

ROBOTS = list(getattr(builtins, "_gt_robots", None) or ["/World/arm_amr"])   # Tray 도: builtins._gt_robots = ["/World/arm_amr", "/World/tray_amr"]

try:
    from usd.schema.isaac import robot_schema as RS
except ImportError:
    import robot_schema as RS   # noqa: F401  (확장 경로가 다를 때)

st = omni.usd.get_context().get_stage()
st.SetEditTarget(Usd.EditTarget(st.GetSessionLayer()))      # 세션 층에만 (파일 안 바뀜)
for root in ROBOTS:
    rp = st.GetPrimAtPath(root)
    if not rp.IsValid():
        print(f"[gain_tuner_tag] {root} 없음 → 건너뜀")
        continue
    links, joints = [], []
    for pr in Usd.PrimRange(rp):
        if pr.HasAPI(UsdPhysics.RigidBodyAPI):
            links.append(pr)
        elif pr.IsA(UsdPhysics.Joint) and not pr.IsA(UsdPhysics.FixedJoint):
            joints.append(pr)
    if not rp.HasAPI(RS.Classes.ROBOT_API.value):
        RS.ApplyRobotAPI(rp)
    for pr in links:
        if not pr.HasAPI(RS.Classes.LINK_API.value):
            RS.ApplyLinkAPI(pr)
    for pr in joints:
        if not pr.HasAPI(RS.Classes.JOINT_API.value):
            RS.ApplyJointAPI(pr)
    rp.GetRelationship(RS.Relations.ROBOT_LINKS.name).SetTargets([p.GetPath() for p in links])
    rp.GetRelationship(RS.Relations.ROBOT_JOINTS.name).SetTargets([p.GetPath() for p in joints])
    print(f"[gain_tuner_tag] {root}: 링크 {len(links)}개, 관절 {len(joints)}개 표시 → Gain Tuner 에서 로봇 다시 선택")
    print("   관절:", ", ".join(p.GetName() for p in joints))

# --- 열려 있는 Gain Tuner 창 다시 채우기 ------------------------------------------------
# Gain Tuner 버그(5.1): 로봇을 고르면 1프레임만 기다렸다가 링크 질량으로 관성을 계산하는데,
#   우리 AMR 은 링크 22개라 그 안에 질량 계산이 안 끝남 → 관성 계산을 조용히 포기 → 표를 안 그림
#   (60프레임 뒤 같은 계산 = 관절 16개 정상, 12-02 확인). → 질량 계산이 끝난 뒤 관성 다시 계산 + 표 다시 그림
import asyncio  # noqa: E402
import gc  # noqa: E402

import omni.kit.app  # noqa: E402

GT_ROBOT = ROBOTS[0]
WAIT_FRAMES = 90


async def _refresh_gain_tuner():
    ubs = [o for o in gc.get_objects() if type(o).__name__ == "UIBuilder" and hasattr(o, "_gains_tuner")]
    if not ubs:
        print("[gain_tuner_tag] Gain Tuner 창이 안 열려 있음 → 창을 연 뒤 이 스크립트 다시 실행"); return
    for ub in ubs:
        if ub._gains_tuner._robot_prim_path != GT_ROBOT:
            ub._on_articulation_selection(GT_ROBOT)          # 창에서 고른 것과 같은 처리
        for _ in range(WAIT_FRAMES):
            await omni.kit.app.get_app().next_update_async()
        ub._gains_tuner.compute_joints_acumulated_inertia()
        n = len(ub._gains_tuner._joint_acumulated_inertia)
        ub._gains_tuning_frame.rebuild()
        ub._test_gains_frame.rebuild()
        print(f"[gain_tuner_tag] Gain Tuner 표 다시 그림: {GT_ROBOT} 관절 {n}개")


asyncio.ensure_future(_refresh_gain_tuner())
print(f"[gain_tuner_tag] {WAIT_FRAMES}프레임 뒤 Gain Tuner 표를 다시 그림 (창이 열려 있어야 함)")
