"""AMR 에 붙은 팔(/World/arm_amr) 관절 게인 보기 — 읽기만 함 (12-02 jhk)

두 군데 값을 나란히 출력:
  USD   : 관절 prim 의 Drive (Property 창에 보이는 값). 회전 관절 강성·감쇠는 '/deg' 단위
  물리  : 지금 PhysX 가 실제로 쓰는 값 (articulation view). 코드가 실행 중에 바꾼 값
          (mm_config.ARM_GAIN_OVERRIDES, 점군 촬영 중 관절 고정 등) 은 여기에만 보임. 단위 /rad
Play 중에 실행 (정지 상태면 물리 값은 못 읽음).

실행 (저장소 루트):
  python3 isaac_sim/send_isaac.py isaac_sim/nav2_test/show_arm_gains.py
"""
import math

import omni.timeline
import omni.usd
from pxr import Usd, UsdPhysics

ROOT_PRIM = "/World/arm_amr"
ART_ROOT = "/World/arm_amr/base_link"          # pick_place_bags 와 같은 articulation 경로
SHOW = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6")   # 팔 관절 (그리퍼 등은 아래에 따로)

st = omni.usd.get_context().get_stage()
usd = {}
for pr in Usd.PrimRange(st.GetPrimAtPath(ROOT_PRIM)):
    for kind in ("angular", "linear"):
        if pr.HasAPI(UsdPhysics.DriveAPI, kind):
            d = UsdPhysics.DriveAPI(pr, kind)
            usd[pr.GetName()] = (kind, d.GetStiffnessAttr().Get(), d.GetDampingAttr().Get(), d.GetMaxForceAttr().Get(), str(pr.GetPath()))

live = {}
if omni.timeline.get_timeline_interface().is_playing():
    from isaacsim.core.simulation_manager import SimulationManager
    v = SimulationManager.get_physics_sim_view().create_articulation_view(ART_ROOT)
    names = list(v.shared_metatype.dof_names)
    k, c, f = v.get_dof_stiffnesses()[0], v.get_dof_dampings()[0], v.get_dof_max_forces()[0]
    live = {n: (float(k[i]), float(c[i]), float(f[i])) for i, n in enumerate(names)}
else:
    print("[gains] 정지 상태 → USD 값만 (물리 값은 Play 중에 다시 실행)")


def fmt(x):
    return "-" if x is None else f"{x:.4g}"


print(f"{'관절':<22}{'USD 강성':>12}{'(→/rad)':>12}{'USD 감쇠':>11}{'USD 최대힘':>11} | {'물리 kp':>11}{'물리 kd':>10}{'물리 최대힘':>11}")
order = [n for n in SHOW if n in usd or n in live] + sorted((set(usd) | set(live)) - set(SHOW))
for n in order:
    kind, s, d, mf, _ = usd.get(n, ("?", None, None, None, ""))
    s_rad = s * 180.0 / math.pi if (s is not None and kind == "angular") else s   # /deg → /rad
    lk, lc, lf = live.get(n, (None, None, None))
    flag = ""
    if lk is not None and s_rad and abs(lk - s_rad) > 1e-3 * max(1.0, abs(s_rad)):
        flag = "  ← 실행 중 바뀜"
    print(f"{n:<22}{fmt(s):>12}{fmt(s_rad):>12}{fmt(d):>11}{fmt(mf):>11} | {fmt(lk):>11}{fmt(lc):>10}{fmt(lf):>11}{flag}")
