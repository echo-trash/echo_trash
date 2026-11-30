# 2단계 (Stop 상태에서 실행): 차 정면에 5 L·10 L·20 L 봉투 3개 나란히 스폰 + Tray AMR 을 Arm AMR 오른쪽에 배치 (세션 레이어, 원본 수정 없음)
# 그리퍼를 연 상태 바깥 폭이 약 0.42 m → 봉투 중심 간 0.50 m 로 띄워 옆 봉투에 손가락이 안 닿게 함
import builtins, numpy as np, omni.usd, omni.timeline
import os
from pathlib import Path
def _repo_root():
    # 저장소 루트: ECHO_TRASH_ROOT 환경변수 > __file__/cwd 상위 탐색 > 기본 홈 경로
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    candidates = []
    f = globals().get("__file__")
    if f:
        p = Path(f).resolve()
        candidates.extend([p] + list(p.parents))
    candidates.extend([Path.cwd()] + list(Path.cwd().parents))
    candidates.extend([Path.home() / "workspace" / "echo_trash", Path.home() / "echo_trash"])
    for cand in candidates:
        if (cand / "AGENTS.md").is_file() and (cand / "assets" / "robot").is_dir():
            return cand
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")
ROOT = _repo_root()
from pxr import Usd, UsdGeom, UsdPhysics, Gf
s = getattr(builtins, "_pick_sub", None)
if s is not None: s.unsubscribe(); builtins._pick_sub = None
omni.timeline.get_timeline_interface().stop()      # 강체 추가는 정지 상태에서. Play 는 사용자가 누름
st = omni.usd.get_context().get_stage(); st.SetEditTarget(Usd.EditTarget(st.GetSessionLayer()))
for p in ("/World/test_bag", "/World/test_bags"):
    if st.GetPrimAtPath(p): st.RemovePrim(p)
# Part 4 시험 봉투(볼록 충돌체)
BAG_SRC = (str(ROOT / "isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd"), "/World/CurvedGripper_TestBags/M1013_Row2/TiedBagModel")
# 용량별 최종 파라미터 (팀 표): 5 L 0.17x0.17x0.30 / 10 L 0.21x0.21x0.35 / 20 L 0.27x0.27x0.45 m. 질량은 가정값
# 간격: 열린 그리퍼 손가락이 중심에서 ±0.21 m → 이웃 봉투 가장자리와 3 cm 이상 띄움
BAGS = [  # 이름, 크기(폭,폭,높이 m), 질량 kg, 차 기준 (전방 m, 좌측 m), 바구니 안 놓을 위치 (차 전방 방향 오프셋 m)
    ("bag20L", (0.27, 0.27, 0.45), 5.0, (1.05, 0.40), 0.19),
    ("bag10L", (0.21, 0.21, 0.35), 3.0, (1.05, 0.00), -0.06),
    ("bag5L", (0.17, 0.17, 0.30), 1.5, (1.05, -0.36), -0.24),
]
# M0609 (팔 길이 0.9 m) 는 받침대 위에서 차 중심 1.05 m 앞 봉투에 안 닿음 (오프라인 IK: 파지 높이 0.155 m 기준 0.80 m 까지)
#  → 우선 20 L 하나만, 팀원 시험과 같은 '팔 바닥 → 봉투 중심 0.78 m' (차 중심 기준 0.765 m) 에 둠
if getattr(builtins, "_arm_variant", "m0609c") == "m0609c":
    BAGS = [("bag20L", (0.27, 0.27, 0.45), 5.0, (0.765, 0.0), 0.0)]
# 데모 위치로 Arm AMR 이동 (복도 중간, 앞이 넓은 곳). 시나리오 시작 위치(엘리베이터 앞)는 setup_scene.py 가 씀
DEMO_ARM_POSE = (-2.5, -1.7, 180.0)
_axf = UsdGeom.Xformable(st.GetPrimAtPath("/World/arm_amr")); _axf.ClearXformOpOrder()
_axf.AddTranslateOp().Set(Gf.Vec3d(DEMO_ARM_POSE[0], DEMO_ARM_POSE[1], 0.0)); _axf.AddRotateZOp().Set(DEMO_ARM_POSE[2])
car = UsdGeom.Xformable(st.GetPrimAtPath("/World/arm_amr")).ComputeLocalToWorldTransform(0)
cp = np.array(car.ExtractTranslation()); fwd = np.array(car.TransformDir(Gf.Vec3d(1, 0, 0))); left = np.array(car.TransformDir(Gf.Vec3d(0, 1, 0)))
# Tray 배치: builtins._tray_layout = "inline"(기본, 11-30) | "side"
#   inline = Arm 바로 뒤 일렬 (중심 간격 TRAY_BEHIND_M, 차체 길이 0.752 m → 틈 약 10 cm) → 재배치 후보가 좌우 모두 살아남
#   side   = Arm 오른쪽 0.75 m (예전) → Tray 쪽은 충돌 금지, 반대쪽은 바구니가 멀어 재배치 후보가 정면 한 줄만 남았음
TRAY_LAYOUT = getattr(builtins, "_tray_layout", None) or "inline"
TRAY_BEHIND_M = 0.85
TRAY_SIDE_M = 0.75
INLINE_DROP_FWD_M = 0.15     # 일렬일 때 바구니 중심에서 Arm 쪽으로 당겨 넣는 거리 (바구니 길이 0.70, 봉투 폭 0.27 → 최대 0.215)
tpos = cp - fwd * TRAY_BEHIND_M if TRAY_LAYOUT == "inline" else cp - left * TRAY_SIDE_M
txf = UsdGeom.Xformable(st.GetPrimAtPath("/World/tray_amr")); txf.ClearXformOpOrder()
txf.AddTranslateOp().Set(Gf.Vec3d(float(tpos[0]), float(tpos[1]), 0.0)); txf.AddRotateZOp().Set(float(np.degrees(np.arctan2(fwd[1], fwd[0]))))
basket_c = tpos + fwd * (-0.015)          # tray_config.STAND.center_xy
RIM_Z = 0.45 + 0.03 + 0.35                # 받침대 윗면 + 무게 센서 + 바구니 높이
st.DefinePrim("/World/test_bags", "Xform")
out = []
bc = UsdGeom.BBoxCache(0, ["default"])
for name, size, mass, (df, dl), drop_off in BAGS:
    root = st.DefinePrim(f"/World/test_bags/{name}", "Xform"); b = st.DefinePrim(f"/World/test_bags/{name}/TiedBagModel", "Xform")
    b.GetReferences().AddReference(*BAG_SRC)
    UsdPhysics.RigidBodyAPI.Apply(b); UsdPhysics.MassAPI.Apply(b).CreateMassAttr(mass)
    bc.Clear(); r0 = bc.ComputeWorldBound(b).ComputeAlignedRange(); s0 = np.array(r0.GetMax()) - np.array(r0.GetMin())
    xf = UsdGeom.Xformable(root); t_op = xf.AddTranslateOp(); xf.AddScaleOp().Set(Gf.Vec3f(*(np.array(size) / s0)))
    target = cp + fwd * df + left * dl
    bc.Clear(); r = bc.ComputeWorldBound(b).ComputeAlignedRange(); c = (np.array(r.GetMin()) + np.array(r.GetMax())) / 2
    t_op.Set(Gf.Vec3d(target[0] - c[0], target[1] - c[1], 0.01 - r.GetMin()[2]))
    bc.Clear(); r = bc.ComputeWorldBound(b).ComputeAlignedRange(); sz = np.array(r.GetMax()) - np.array(r.GetMin())
    d = basket_c + fwd * (INLINE_DROP_FWD_M if TRAY_LAYOUT == "inline" else drop_off)
    out.append({"name": name, "path": str(b.GetPath()), "center": np.array([target[0], target[1], 0.01 + sz[2] / 2]),
                "drop": np.array([d[0], d[1], RIM_Z + 0.05 + sz[2] / 2])})     # 봉투 바닥이 테두리 위 5 cm
    print(name, "size", np.round(sz, 3).tolist(), "mass", mass, "center", np.round(out[-1]["center"], 3).tolist(), "drop", np.round(out[-1]["drop"], 3).tolist())
builtins._bags = out
builtins._tray_dir = (-fwd / np.linalg.norm(fwd)) if TRAY_LAYOUT == "inline" else (-left / np.linalg.norm(left))
builtins._tray_xy = np.array(tpos[:2], dtype=float)     # 재배치 후보 충돌 금지 구역 기준 (Tray 차체 중심)
print("tray layout:", TRAY_LAYOUT)
print("tray at", np.round(tpos, 3).tolist())
