"""봉투 시나리오 ① — 현관문 앞에 20 L 봉투를 놓고, Arm AMR 이 설 자리(Nav2 목표)를 계산해 파일로 남긴다 (11-30 jhk).

흐름: setup_scene.py(로봇은 엘리베이터 앞) → 이 스크립트(Stop 상태에서 봉투 추가) → Play
      → Nav2 + tray_follower → go_to_bag.py (Arm 이 봉투 앞으로) → Tray 일렬 도킹 → nav_pick_bag.py (싣기)

- 봉투: 문 앞면에서 복도 쪽으로 BAG_FROM_DOOR_M 떨어진 곳 (주민이 문 앞에 내놓은 상황)
- Arm 목표: 봉투에서 복도 쪽으로 APPROACH_DIST_M. 기본은 옆 파지 (차는 복도 방향, 봉투는 차 옆 → 팔만 옆으로 돌려 집음)
- Tray 는 tray_follower 가 Arm 바로 뒤 0.85 m 에 일렬로 붙임 (복도 방향 일렬)
- 결과 파일: test_results/nav_bag_target.json (go_to_bag.py / nav_pick_bag.py 가 같이 읽음 → 좌표는 여기서만 정함)

사용 (8227 Isaac, setup_scene 로드 후):
  python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/nav_spawn_bag.py   → Play
"""
import builtins
import json
import math
import os
from pathlib import Path

import numpy as np
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

# ---------------------------------------------------------------------------
# 설정 상수 (m, deg)
# ---------------------------------------------------------------------------
# 봉투를 놓을 문 (여러 개 가능): builtins._target_doors = ["Door_3_West", ...] 또는 환경변수 ECHO_DOORS="1,2,3" (번호)
#   기본 = 문 3곳 모두 (봉투 3개 × 5 kg = 15 kg → 만재 시험). 하나만: ECHO_DOORS=1 또는 builtins._target_door = "Door_1_North"
DOOR_NAMES = {1: "Door_1_North", 2: "Door_2_South", 3: "Door_3_West"}
if getattr(builtins, "_target_doors", None):
    TARGET_DOORS = list(builtins._target_doors)
elif getattr(builtins, "_target_door", None):
    TARGET_DOORS = [builtins._target_door]
else:
    TARGET_DOORS = [DOOR_NAMES[int(x)] for x in os.environ.get("ECHO_DOORS", "1,2,3").split(",") if x.strip()]
# 문마다 복도 쪽 방향 (월드). changro 맵: North 문은 복도 북쪽 벽(복도는 -y), South 는 남쪽 벽, West 는 서쪽 끝
DOOR_TO_CORRIDOR = {"Door_1_North": (0.0, -1.0), "Door_2_South": (0.0, 1.0), "Door_3_West": (1.0, 0.0)}
BAG_FROM_DOOR_M = 0.35       # 문 앞면 → 봉투 중심
APPROACH_DIST_M = 0.765      # Arm 차체 중심 → 봉투 중심 (spawn_bags / 재배치 데모와 같은 값)
# 사용자가 GUI 로 배치한 봉투 중심 xy (11-30, 월드 m). 있으면 문 기준 계산값 대신 사용 (Arm 목표는 여기서 복도 쪽으로 APPROACH_DIST_M)
BAG_XY_OVERRIDE = {
    "Door_1_North": (-2.874, -0.497),
    "Door_2_South": (-3.057, -2.870),
    "Door_3_West": (-8.181, -2.353),
}
# 12-02 (WORKLOG 62): 위 좌표 = '봉투 놓는 구역(빨간 점선)' 중심. 봉투는 구역 안 어디든 놓일 수 있음 → YOLO 로 실제 위치를 찾음.
#   시험용으로 봉투를 구역 중심에서 옮겨 놓기 (월드 dx, dy m, 점선 테두리는 구역 중심 그대로):
#   builtins._bag_offsets = {"Door_3_West": (0.12, 0.0)} 또는 환경변수 ECHO_BAG_OFFSET="3:0.12,0;1:0,-0.10"
#   구역 0.5 m 안에 봉투(폭 ~0.27 m)가 들어가려면 한 방향 ±ZONE_OFFSET_MAX_M 까지
ZONE_OFFSET_MAX_M = 0.12
BAG_OFFSETS = dict(getattr(builtins, "_bag_offsets", None) or {})
for _it in filter(None, os.environ.get("ECHO_BAG_OFFSET", "").split(";")):
    _k, _v = _it.split(":")
    BAG_OFFSETS[DOOR_NAMES[int(_k)]] = tuple(float(x) for x in _v.split(","))
# 봉투 놓는 구역 표시 (사용자 11-30): 봉투 중심에 빨간 점선 테두리. 화면 표시 전용 (충돌 없음 → 주행·파지 영향 없음)
ZONE_ROOT = "/World/bag_zones"
ZONE_SIZE_M = 0.5            # 한 변 (봉투 바닥 0.27 m + 여유)
ZONE_THICK_M = 0.002         # 바닥(z 0.01) 바로 위 얇은 선
ZONE_LINE_W_M = 0.02         # 선 굵기
ZONE_DASH_M = 0.06           # 점선 한 칸 길이
ZONE_GAP_M = 0.04            # 점선 사이 빈칸
ZONE_RGB = (0.85, 0.05, 0.05)
# 옆 파지 (11-30 사용자 제안): 두 로봇이 복도 방향으로 일렬로 선 채 Arm 이 팔만 옆으로 돌려 집음
#   → 봉투 쪽으로 차를 돌릴 필요 없고, Tray 는 따라오던 길 그대로 Arm 뒤에 붙음 (복도를 가로막지 않음)
#   False = 예전 방식 (Arm 이 봉투를 정면으로 봄 → Tray 가 복도를 가로질러 뒤에 서야 해서 공간 부족으로 막혔음)
#   ⇒ 11-30 옆 파지 시험: 5 kg 봉투를 좁은 좌우 방향(바퀴 폭 0.37 m)으로 들고 휘두르면 반대쪽 바퀴가 뜨며
#     브레이크가 걸린 채로도 차체가 5~65 mm·최대 6° 밀려 매번 실패 (정면 파지 시연은 성공).
#   ⇒ 정면 파지 ②안 (사용자): Arm 만 봉투 쪽으로 돌아서고, Tray 는 복도 방향 그대로 Arm 옆에 붙음 → ECHO_SIDE_PICK=0
#     (tray_follower 가 Arm 의 앞·뒤·옆 중 Tray 가 있는 쪽에 회전 없이 도킹)
#   ⇒ 그런데 밀림의 큰 원인은 changro 맵의 움직이는 문짝이었음 (WORKLOG 39번, 문 고정 후 0.0~0.3 mm)
#     → 사용자: 문 고정한 뒤 옆 파지부터 다시 시험 → 기본 = 옆 파지
#   ⇒ 12-01 사용자: Arm 은 봉투를 정면으로 봐야 함 (옆으로 들면 힘이 부족, 미션에서 문2 차체 5.7° 끌림 → 실패)
#     → 기본 = 정면 파지. 옆 파지 시험은 ECHO_SIDE_PICK=1 또는 builtins._side_pick = True
_sp = getattr(builtins, "_side_pick", None)
SIDE_PICK = bool(_sp) if _sp is not None else os.environ.get("ECHO_SIDE_PICK", "0") == "1"
BAG = ("bag20L", (0.27, 0.27, 0.45), 5.0)   # 이름, 크기(폭,폭,높이), 질량 kg


def _repo_root() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    f = globals().get("__file__")
    for c in ([Path(f).resolve()] + list(Path(f).resolve().parents) if f else []) + [Path.home() / "echo_trash"]:
        if (c / "AGENTS.md").is_file():
            return c
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")


ROOT = _repo_root()
OUT_JSON = ROOT / "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"
BAG_SRC = (str(ROOT / "isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd"), "/World/CurvedGripper_TestBags/M1013_Row2/TiedBagModel")

omni.timeline.get_timeline_interface().stop()          # 강체 추가는 정지 상태에서 (로봇도 시작 위치로 돌아감)
st = omni.usd.get_context().get_stage()
st.SetEditTarget(Usd.EditTarget(st.GetSessionLayer()))  # 맵 파일은 안 건드림
for p in ("/World/test_bag", "/World/test_bags"):
    if st.GetPrimAtPath(p):
        st.RemovePrim(p)

st.DefinePrim("/World/test_bags", "Xform")
if st.GetPrimAtPath(ZONE_ROOT):
    st.RemovePrim(ZONE_ROOT)
st.DefinePrim(ZONE_ROOT, "Xform")
_zmat = UsdShade.Material.Define(st, f"{ZONE_ROOT}/RedMat")         # 빨간 무광 재질 (RTX 에서도 보이게)
_zsh = UsdShade.Shader.Define(st, f"{ZONE_ROOT}/RedMat/Shader")
_zsh.CreateIdAttr("UsdPreviewSurface")
_zsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*ZONE_RGB))
_zsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
_zmat.CreateSurfaceOutput().ConnectToSource(_zsh.ConnectableAPI(), "surface")
bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
spawn_xy = np.array(UsdGeom.Xformable(st.GetPrimAtPath("/World/arm_amr")).ComputeLocalToWorldTransform(0).ExtractTranslation())[:2]
doors_out = {}
for TARGET_DOOR in TARGET_DOORS:
    # 1) 문 위치 → 봉투 위치
    door = st.GetPrimAtPath(f"/World/Corridor_All/Doors/{TARGET_DOOR}")
    if not door.IsValid():
        raise RuntimeError(f"{TARGET_DOOR} 없음 (changro 맵인지 확인: builtins._scene_map)")
    bc.Clear(); r = bc.ComputeWorldBound(door).ComputeAlignedRange()
    dc = (np.array(r.GetMin()) + np.array(r.GetMax())) / 2
    n = np.array(DOOR_TO_CORRIDOR[TARGET_DOOR] + (0.0,))
    half_thick = abs(float(np.dot(np.array(r.GetMax()) - np.array(r.GetMin()), n))) / 2
    bag_xy = dc[:2] + n[:2] * (half_thick + BAG_FROM_DOOR_M)
    if TARGET_DOOR in BAG_XY_OVERRIDE:
        bag_xy = np.array(BAG_XY_OVERRIDE[TARGET_DOOR], dtype=float)
    zone_xy = bag_xy.copy()                               # 점선 구역 중심 (지도 정보)
    _off = np.array(BAG_OFFSETS.get(TARGET_DOOR, (0.0, 0.0)), dtype=float)
    if np.any(np.abs(_off) > ZONE_OFFSET_MAX_M + 1e-9):
        print(f"[nav_bag] 경고: {TARGET_DOOR} 봉투 옮김 {_off.tolist()} m 가 구역 밖으로 나감 (한 방향 최대 {ZONE_OFFSET_MAX_M} m)")
    bag_xy = zone_xy + _off

    # 2) 봉투 스폰 (spawn_bags.py 와 같은 방식: 원본 모델을 크기에 맞게 스케일). 이름 = bag_d<문번호>
    _, size, mass = BAG
    num = TARGET_DOOR.split("_")[1]
    name = f"bag_d{num}"
    root = st.DefinePrim(f"/World/test_bags/{name}", "Xform")
    b = st.DefinePrim(f"/World/test_bags/{name}/TiedBagModel", "Xform")
    b.GetReferences().AddReference(*BAG_SRC)
    UsdPhysics.RigidBodyAPI.Apply(b)
    UsdPhysics.MassAPI.Apply(b).CreateMassAttr(mass)
    bc.Clear(); r0 = bc.ComputeWorldBound(b).ComputeAlignedRange(); s0 = np.array(r0.GetMax()) - np.array(r0.GetMin())
    xf = UsdGeom.Xformable(root); t_op = xf.AddTranslateOp(); xf.AddScaleOp().Set(Gf.Vec3f(*(np.array(size) / s0)))
    bc.Clear(); r1 = bc.ComputeWorldBound(b).ComputeAlignedRange(); c1 = (np.array(r1.GetMin()) + np.array(r1.GetMax())) / 2
    t_op.Set(Gf.Vec3d(bag_xy[0] - c1[0], bag_xy[1] - c1[1], 0.01 - r1.GetMin()[2]))
    bc.Clear(); r2 = bc.ComputeWorldBound(b).ComputeAlignedRange(); sz = np.array(r2.GetMax()) - np.array(r2.GetMin())
    bag_center = np.array([bag_xy[0], bag_xy[1], 0.01 + sz[2] / 2])
    # 봉투 구역 빨간 점선 테두리 (복도 축 정렬, 충돌 API 없음): 네 변을 짧은 막대(dash)로 나눠 그림
    zr = f"{ZONE_ROOT}/zone_d{num}"
    st.DefinePrim(zr, "Xform")
    h = ZONE_SIZE_M / 2
    n_dash = max(1, int(round((ZONE_SIZE_M + ZONE_GAP_M) / (ZONE_DASH_M + ZONE_GAP_M))))
    step = ZONE_SIZE_M / n_dash                       # 변 길이에 딱 맞게 칸 간격 조정 (모서리에서 시작)
    k = 0
    for (x0, y0, dx, dy) in ((-h, -h, 1, 0), (h, -h, 0, 1), (h, h, -1, 0), (-h, h, 0, -1)):
        for i in range(n_dash):
            t = (i + 0.5) * step                          # dash 중심
            L = step - ZONE_GAP_M                         # dash 길이 (양끝 빈칸 절반씩)
            cx, cy = zone_xy[0] + x0 + dx * t, zone_xy[1] + y0 + dy * t
            d = UsdGeom.Cube.Define(st, f"{zr}/dash_{k:02d}"); k += 1
            d.CreateSizeAttr(1.0)
            d.CreateDisplayColorAttr([Gf.Vec3f(*ZONE_RGB)])
            dxf = UsdGeom.Xformable(d)
            dxf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, 0.01 + ZONE_THICK_M / 2))
            sx, sy = (L, ZONE_LINE_W_M) if dx else (ZONE_LINE_W_M, L)
            dxf.AddScaleOp().Set(Gf.Vec3f(sx, sy, ZONE_THICK_M))
            UsdShade.MaterialBindingAPI.Apply(d.GetPrim()).Bind(_zmat)

    # 3) Arm 목표: 봉투에서 복도 쪽으로 APPROACH_DIST_M
    arm_xy = bag_xy + n[:2] * APPROACH_DIST_M
    if SIDE_PICK:
        # 차 방향 = 복도 방향 (문 방향에 수직). 두 방향 중 엘리베이터(출발점)에서 멀어지는 쪽 = 지나가던 방향
        along = np.array([-n[1], n[0]])
        if float(np.dot(arm_xy - spawn_xy, along)) < 0:
            along = -along
        arm_yaw_deg = math.degrees(math.atan2(along[1], along[0]))
    else:
        arm_yaw_deg = math.degrees(math.atan2(-n[1], -n[0]))   # 봉투를 바라봄
    doors_out[TARGET_DOOR] = {
        "door": TARGET_DOOR, "door_num": int(num),
        "bag": {"name": name, "path": str(b.GetPath()), "center": bag_center.round(4).tolist(), "size": sz.round(4).tolist()},
        "zone_center": [round(float(zone_xy[0]), 4), round(float(zone_xy[1]), 4)], "zone_size_m": ZONE_SIZE_M,
        "bag_offset": np.round(_off, 4).tolist(),
        "arm_goal_world": {"x": round(float(arm_xy[0]), 4), "y": round(float(arm_xy[1]), 4), "yaw_deg": round(arm_yaw_deg, 2)},
        "approach_dist_m": APPROACH_DIST_M,
        "side_pick": SIDE_PICK,
    }
    print(f"[nav_bag] {TARGET_DOOR} 구역 중심 {np.round(zone_xy, 3).tolist()}, 봉투 {np.round(bag_center, 3).tolist()} (옮김 {_off.tolist()}) / Arm 목표 (월드) "
          f"({arm_xy[0]:.3f}, {arm_xy[1]:.3f}, {arm_yaw_deg:.1f}°)")

# 파일: 문별 목표 + (예전 호환) 첫 문의 값을 맨 위에도
target = dict(doors_out[TARGET_DOORS[0]])
target["doors"] = doors_out
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps(target, ensure_ascii=False, indent=2), encoding="utf-8")
builtins._nav_bag_target = target
print(f"[nav_bag] 봉투 {len(doors_out)}개 → {OUT_JSON.name} 저장. Play 를 누르세요.")
