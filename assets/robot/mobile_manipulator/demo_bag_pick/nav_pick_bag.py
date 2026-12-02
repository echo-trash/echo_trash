"""봉투 시나리오 ③ — Nav2 로 봉투 앞에 선 Arm AMR 이 봉투를 집어 뒤에 붙은 Tray AMR 바구니에 싣는다 (11-30 jhk).

pick_place_bags.py 는 원래 spawn_bags.py 가 정한 고정 배치(봉투·투입점·Tray 방향)를 씀.
여기서는 Nav2 로 '실제로 도착한' 두 로봇의 현재 자세로 그 값들을 다시 계산해 넘긴다.
  - 투입점: Tray 바구니 중심에서 Arm 쪽으로 INLINE_DROP_FWD_M (spawn_bags 일렬 배치와 같은 규칙)
  - 라이다는 끄지 않음 (builtins._lite_demo = False) → 싣는 동안에도 Nav2·tray_follower 위치 추정 유지

사용 (Play 중, go_to_bag.py 도착 + tray_follower DOCKED 후):
  python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/nav_pick_bag.py
"""
import builtins
import json
import math
import os
from pathlib import Path

import numpy as np
import omni.timeline
import omni.usd

# spawn_bags.py 와 같은 값 (일렬 배치)
BASKET_OFFSET_FWD_M = -0.015             # tray_config.STAND.center_xy (Tray 중심 기준 바구니 중심)
RIM_Z = 0.45 + 0.03 + 0.35               # 받침대 윗면 + 무게 센서 + 바구니 높이
DROP_CLEAR_M = 0.05                      # 봉투 바닥이 테두리 위로 뜨는 높이
MAX_TRAY_GAP_ERR_M = 0.15                # Tray 가 일렬 자리(0.85 m)에서 이보다 벗어나 있으면 경고
# 봉투 여러 개 넣는 자리 (바구니 안쪽 0.68 x 0.48 m, 봉투 폭 0.27 m). 팔이 닿는 건 바구니의 Arm 쪽 절반뿐이라
#   1·2번째는 Arm 쪽 앞부분 좌우, 3번째는 그 위 가운데. (Arm 쪽 거리, 옆 거리, 추가 높이) m
#   몇 번째인지는 builtins._nav_drop_slot (mission_runner 가 지정, 0부터). 없으면 0
# 높이는 세 칸 모두 같게 (11-30 사용자): 3번째만 +0.22 m 였을 때 놓는 높이 ~1.33 m·대기 ~1.46 m → 팔이 못 닿음 (drop_unreachable).
#   3번째가 ①② 위에 얹힐 만큼(윗면 + 여유)만 모든 칸에서 더 듦
DROP_STACK_Z_M = 0.10
DROP_SLOTS = [(0.15, 0.105, DROP_STACK_Z_M), (0.15, -0.105, DROP_STACK_Z_M), (0.12, 0.0, DROP_STACK_Z_M)]
# 안쪽부터 채우기 (11-30 사용자): 바구니 칸을 '먼 쪽(안쪽) → Arm 쪽(앞)' 순서로 두고, 빈 칸 중 팔이 닿는 가장 안쪽에 넣음
#   (Arm 쪽 거리, 옆 거리) m. 바구니 안쪽 폭(Arm 방향) 0.48 → 먼 줄 -0.09 (뒤 벽에서 봉투 반폭 + 1.5 cm), 길이 0.68 → 옆 ±0.15
#   닿는지는 pick_place_bags 가 실제 투입 경로(carry→above→drop→retreat)를 풀어 보고 고름. 끄려면 builtins._drop_far_first = False
BASKET_SLOTS_FAR_FIRST = [(-0.09, 0.15), (-0.09, -0.15), (0.15, 0.105), (0.15, -0.105), (0.12, 0.0)]
SLOT_OCCUPIED_R_M = 0.16                 # 다른 봉투 중심이 칸 중심에서 이 거리 안이면 찬 칸
# 12-01 (WORKLOG 61, 사용자 A안): 고정 칸 5개 → 바구니 안 격자에서 '기존 봉투와 가장 먼 자리' 순 후보.
#   문 1 실패: 앞서 넣은 두 봉투가 떨어진 뒤 가운데로 미끄러져 고정 칸 4개가 '찬 칸' → 남은 1칸이 팔 먼 쪽(1.16 m)이라 못 닿음
#   (재배치 15곳도 전부 drop_unreachable/keepout). 칸이 아니라 실제 빈 공간 기준으로 고르고, 닿는지는 pick_place_bags 가 경로를 풀어 판단.
FREE_GRID_A_M = (-0.09, 0.15)            # Arm 쪽 거리 범위 (예전 칸 범위와 같음: 먼 줄 -0.09 ~ 앞 0.15)
FREE_GRID_L_M = (-0.15, 0.15)            # 옆 거리 범위
FREE_GRID_STEP_M = 0.03
FREE_SCORE_CAP_M = 0.30                  # 기존 봉투와 이만큼 떨어지면 더 멀어도 같은 점수 (빈 바구니에선 '안쪽 먼저' 가 이김)
FREE_FAR_BONUS = 0.20                    # 안쪽(먼 쪽) 가산: 점수 += -a x 이 값 (예전 '안쪽부터 채우기' 유지)
FREE_MAX_CANDS = 12                      # 경로를 풀어 볼 후보 수 (하나 확인 ~수십 ms)
FREE_MIN_SPACING_M = 0.05                # 후보끼리 최소 간격 (비슷한 자리만 줄줄이 시도하지 않게)
BASKET_HALF_AL_M = (0.30, 0.40)          # 바구니 안에 든 봉투 판정 (Arm 방향, 옆 방향 반폭 + 여유)


def _repo_root() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    f = globals().get("__file__")
    for c in ([Path(f).resolve()] + list(Path(f).resolve().parents) if f else []) + [Path.home() / "echo_trash"]:
        if (c / "AGENTS.md").is_file():
            return c
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")


def _pose(path: str):
    """물리 시뮬 중 현재 월드 자세 (x, y, yaw). Fabric 값 우선 (USD 값은 Play 중 갱신이 안 될 수 있음)."""
    try:
        from isaacsim.core.prims import SingleXFormPrim
        p, q = SingleXFormPrim(path).get_world_pose()          # q = (w, x, y, z)
        w, x, y, z = [float(v) for v in q]
    except Exception:
        from pxr import Usd, UsdGeom
        m = UsdGeom.Xformable(omni.usd.get_context().get_stage().GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        p = m.ExtractTranslation(); r = m.ExtractRotationQuat(); w = r.GetReal(); x, y, z = r.GetImaginary()
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([float(p[0]), float(p[1])]), yaw


ROOT = _repo_root()
if not omni.timeline.get_timeline_interface().is_playing():
    raise RuntimeError("Play 중에 실행하세요 (Nav2 도착 후)")
_tj = ROOT / "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"
if not _tj.is_file() or not omni.usd.get_context().get_stage().GetPrimAtPath("/World/test_bags").IsValid():
    raise RuntimeError("봉투가 없음 → ① nav_spawn_bag.py 먼저 실행 (Stop 됨) → Play → ② go_to_bag.py → ③ 이 스크립트")
t = json.loads(_tj.read_text(encoding="utf-8"))
# 여러 문에 봉투가 있으면 builtins._nav_pick_door (mission_runner 가 지정) 의 봉투를 집음. 없으면 첫 문
_door = getattr(builtins, "_nav_pick_door", None)
if _door and "doors" in t:
    if _door not in t["doors"]:
        raise RuntimeError(f"{_door} 봉투 없음 (nav_spawn_bag 에서 놓은 문: {list(t['doors'])})")
    t = t["doors"][_door]

arm_xy, arm_yaw = _pose("/World/arm_amr/base_link")
tray_xy, tray_yaw = _pose("/World/tray_amr/base_link")
arm_fwd = np.array([math.cos(arm_yaw), math.sin(arm_yaw)])
tray_fwd = np.array([math.cos(tray_yaw), math.sin(tray_yaw)])
basket_c = tray_xy + tray_fwd * BASKET_OFFSET_FWD_M
to_arm = (arm_xy - basket_c) / max(1e-6, float(np.linalg.norm(arm_xy - basket_c)))
_slot = DROP_SLOTS[min(int(getattr(builtins, "_nav_drop_slot", 0) or 0), len(DROP_SLOTS) - 1)]
to_left = np.array([-to_arm[1], to_arm[0]])
drop_xy = basket_c + to_arm * _slot[0] + to_left * _slot[1]

bag = t["bag"]
# 12-02 (WORKLOG 65): 한 구역에 봉투가 여러 개면 어댑터가 인식한 봉투를 지정 (builtins._nav_pick_bag_path). 없으면 예전처럼 첫 봉투
_want = getattr(builtins, "_nav_pick_bag_path", None)
if _want:
    bag = next((e for e in (t.get("bags") or [t["bag"]]) if e["path"] == _want), bag)
    if bag["path"] != _want:
        print(f"[nav_pick] 경고: 지정한 봉투 {_want} 가 {_door} 목록에 없음 → {bag['path']}")
size = np.array(bag["size"])
gap = float(np.linalg.norm(arm_xy - tray_xy))
g = t["arm_goal_world"]
arm_err = float(np.linalg.norm(arm_xy - np.array([g["x"], g["y"]])))
yaw_err = math.degrees((arm_yaw - math.radians(g["yaw_deg"]) + math.pi) % (2 * math.pi) - math.pi)
print(f"[nav_pick] Arm ({arm_xy[0]:.3f}, {arm_xy[1]:.3f}, {math.degrees(arm_yaw):.1f}°) 목표 대비 {arm_err * 100:.1f} cm / {yaw_err:+.1f}°, "
      f"Tray 간격 {gap:.3f} m, 투입점 ({drop_xy[0]:.3f}, {drop_xy[1]:.3f})")
if abs(gap - 0.85) > MAX_TRAY_GAP_ERR_M:
    print(f"[nav_pick] 경고: Tray 가 일렬 자리에서 {abs(gap - 0.85):.2f} m 벗어남 (DOCKED 확인)")

# 안쪽부터 채우기: 바구니에 이미 든 봉투 위치를 읽어 빈 칸만, 안쪽 → 앞 순서로 후보 목록
_drop_z = RIM_Z + DROP_CLEAR_M + size[2] / 2 + DROP_STACK_Z_M
_drop_cands = []
if getattr(builtins, "_drop_far_first", True):
    from isaacsim.core.simulation_manager import SimulationManager as _SM
    _sv = _SM.get_physics_sim_view()
    _in_basket = []
    _all = [e["path"] for _dd in (json.loads(_tj.read_text(encoding="utf-8")).get("doors") or {}).values() for e in (_dd.get("bags") or [_dd["bag"]])]
    for _path in dict.fromkeys(_all):                     # 12-02: 구역마다 봉투 여러 개
        if _path == bag["path"]:
            continue
        try:
            _bp = _sv.create_rigid_body_view(_path).get_transforms().reshape(-1)[:3].astype(float)
        except Exception:  # noqa: BLE001
            continue
        _rel = _bp[:2] - basket_c
        if _bp[2] > RIM_Z - 0.35 and abs(float(_rel @ to_arm)) < BASKET_HALF_AL_M[0] and abs(float(_rel @ to_left)) < BASKET_HALF_AL_M[1]:
            _in_basket.append(_bp[:2])
    # 격자 후보: 기존 봉투까지 최소 거리(상한 FREE_SCORE_CAP_M) + 안쪽 가산 점수 순. 16 cm 넘게 떨어진 자리를 먼저,
    #   그런 자리가 팔에 안 닿으면 덜 떨어진 자리(봉투끼리 살짝 겹쳐 얹힘, 투입 높이에 DROP_STACK_Z_M 여유 있음)도 차례로
    _grid = []
    for _a in np.arange(FREE_GRID_A_M[0], FREE_GRID_A_M[1] + 1e-6, FREE_GRID_STEP_M):
        for _l in np.arange(FREE_GRID_L_M[0], FREE_GRID_L_M[1] + 1e-6, FREE_GRID_STEP_M):
            _xy = basket_c + to_arm * _a + to_left * _l
            _dmin = min([float(np.linalg.norm(_xy - _b)) for _b in _in_basket] or [9.0])
            _sc = min(_dmin, FREE_SCORE_CAP_M) - FREE_FAR_BONUS * _a
            _grid.append((_dmin >= SLOT_OCCUPIED_R_M, _sc, _dmin, float(_a), float(_l), _xy))
    _grid.sort(key=lambda g: (not g[0], -g[1]))
    _picked = []
    for _ok, _sc, _dmin, _a, _l, _xy in _grid:
        if all(float(np.linalg.norm(_xy - _p[5])) >= FREE_MIN_SPACING_M for _p in _picked):
            _picked.append((_ok, _sc, _dmin, _a, _l, _xy))
        if len(_picked) >= FREE_MAX_CANDS:
            break
    _drop_cands = [np.array([g[5][0], g[5][1], _drop_z]) for g in _picked]
    print(f"[nav_pick] 바구니 안 봉투 {len(_in_basket)}개 → 빈 자리 후보 {len(_drop_cands)}개 "
          f"(16 cm 이상 떨어짐 {sum(g[0] for g in _picked)}개). 앞 3개 (Arm쪽, 옆, 봉투까지) "
          + ", ".join(f"({g[3]:+.2f}, {g[4]:+.2f}, {min(g[2], 9):.2f})" for g in _picked[:3]))
if not _drop_cands:   # 끔 또는 칸이 다 참 → 예전 방식 (mission_runner 가 준 번호의 칸)
    _drop_cands = [np.array([drop_xy[0], drop_xy[1], RIM_Z + DROP_CLEAR_M + size[2] / 2 + _slot[2]])]

# pick_place_bags.py 가 읽는 값 (spawn_bags.py 가 하던 일). drop = 첫 후보, drop_cands = 닿는 칸 고를 후보 (안쪽부터)
builtins._bags = [{
    "name": bag["name"], "path": bag["path"],
    "center": np.array(bag["center"], dtype=float),
    "drop": _drop_cands[0],
    "drop_cands": _drop_cands,
}]
# Arm → Tray 실제 방향 (옆 파지: Arm 뒤 / 정면 파지 ②안: Arm 옆, 11-30)
_to_tray = (tray_xy - arm_xy) / max(1e-6, float(np.linalg.norm(tray_xy - arm_xy)))
builtins._tray_dir = np.array([_to_tray[0], _to_tray[1], 0.0])
builtins._tray_xy = np.array(tray_xy, dtype=float)
builtins._lite_demo = False          # 라이다·카메라 유지
# 재배치 모드 (11-30 사용자 승인): 못 잡거나 문·벽에 닿으면 팔을 풀고 접은 뒤 '어디로 옮길지'를 결과로 남김
#   → mission_runner 가 Arm 을 옮기고(Tray 도 따라 다시 일렬) 이 스크립트를 다시 실행. 옆 파지면 차 방향 유지, 복도 따라 앞뒤만
builtins._reposition_mode = True
builtins._repos_inline = True   # 재배치 때 차 방향 유지 (옆 파지·정면 ②안 모두: Tray 가 회전 없이 다시 붙게, 11-30)
if getattr(builtins, "_nav_last_door", None) != t["door"]:
    # 새 문: 서 봤던 자리·닿았던 곳 기록 초기화 (같은 문 재시도 때는 유지 → 같은 자리·같은 방향 반복 안 함)
    builtins._repos_visited = []
    builtins._env_contact_pts = []
    builtins._nav_last_door = t["door"]
builtins._carry_toward_bag = bool(t.get("side_pick", False))   # 옆 파지: 봉투 쪽에서 바로 뒤 바구니로 (90° 회전)

fp = str(Path(__file__).resolve().parent / "pick_place_bags.py") if globals().get("__file__") else str(ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/pick_place_bags.py")

# ---------------------------------------------------------------------------
# 파지 전 팔·그리퍼 초기화 (11-30 사용자 승인): 앞 문에서 실패한 자세 그대로 다음 문 파지를 시작하면
#   pick_place_bags 가 그 꼬인 자세를 '홈'(q_now)으로 잡아 계속 망가짐 → 먼저 처음 자세 + 그리퍼 열림으로 되돌린 뒤 시작.
#   처음 자세 = 로봇 USD 에 적힌 관절 드라이브 목표값 (스폰 때 자세). 관절·충돌 설정은 안 바꿈 (목표값만 보냄)
# ---------------------------------------------------------------------------
RESET_S = 3.0              # 되돌리는 시간 (시뮬 s)
RESET_TOL_DEG = 2.0        # 관절 최대 오차가 이 안이면 완료
RESET_TIMEOUT_S = 10.0     # 이 시간 넘으면 경고만 하고 파지 시작
_ARMJ = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
_FINGERS = ["FingerNegativeSlide", "FingerPositiveSlide"]

# 이전 파지(실패해 재시도 중일 수 있음) 정지 + 상태를 새로 시작 → mission_runner 가 예전 done=True 를 잘못 읽지 않게
for _k in ("_pick_sub", "_nav_reset_sub", "_nav_reset_upd", "_look_sub"):
    _sb = getattr(builtins, _k, None)
    if _sb is not None:
        _sb.unsubscribe(); setattr(builtins, _k, None)
builtins._m13_state = {"phase": "reset_home", "done": False}


def _home_q():
    from pxr import UsdPhysics
    st_ = omni.usd.get_context().get_stage()
    root_ = getattr(builtins, "_arm_prim", "/World/arm_amr")
    found = {}
    for pr in st_.Traverse():
        if str(pr.GetPath()).startswith(root_) and pr.GetName() in _ARMJ and pr.IsA(UsdPhysics.RevoluteJoint):
            t_ = UsdPhysics.DriveAPI(pr, "angular").GetTargetPositionAttr().Get()
            if t_ is not None:
                found[pr.GetName()] = math.radians(float(t_))
    if len(found) == 6:
        return np.array([found[j] for j in _ARMJ])
    return getattr(builtins, "_arm_home_q", None)


from isaacsim.core.simulation_manager import SimulationManager
import omni.kit.app
import omni.physx
_v = SimulationManager.get_physics_sim_view().create_articulation_view("/World/arm_amr/base_link")
_dofs = list(_v.shared_metatype.dof_names)
_ai = [_dofs.index(j) for j in _ARMJ]
_si = [_dofs.index(j) for j in _FINGERS]
_q0 = _v.get_dof_positions().reshape(-1)[_ai].astype(float)
_s0 = _v.get_dof_positions().reshape(-1)[_si].astype(float)
_qh = _home_q()
if _qh is None:
    _qh = _q0.copy()
    print("[nav_pick] 경고: 처음 자세를 못 찾음 → 지금 자세 그대로 시작", flush=True)
builtins._arm_home_q = _qh
_R = {"t": 0.0, "go": False}
print(f"[nav_pick] 팔 초기화 시작: 최대 관절 차이 {np.degrees(np.max(np.abs(_q0 - _qh))):.1f}°, 그리퍼 {np.round(_s0, 3).tolist()} → 열림", flush=True)


def _start_pick_after_reset(_e=None):
    if getattr(builtins, "_nav_reset_upd", None) is not None:
        builtins._nav_reset_upd.unsubscribe(); builtins._nav_reset_upd = None
    exec(compile(open(fp, encoding="utf-8").read(), fp, "exec"), {"__name__": "__nav_pick__", "__file__": fp})
    print("[nav_pick] 파지 시작 — 결과는 콘솔 '[pick] 결과:' 줄", flush=True)


def _reset_step(dt):
    if _R["go"]:
        return
    _R["t"] += dt
    s = min(1.0, _R["t"] / RESET_S); s = s * s * (3.0 - 2.0 * s)
    tg = _v.get_dof_position_targets().copy()
    tg = tg.reshape(1, -1)
    tg[0, _ai] = _q0 + (_qh - _q0) * s
    tg[0, _si] = _s0 * (1.0 - s)               # 열림 = 0 (pick_place_bags OPEN)
    _v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))
    err = float(np.degrees(np.max(np.abs(_v.get_dof_positions().reshape(-1)[_ai] - _qh))))
    if (s >= 1.0 and err < RESET_TOL_DEG) or _R["t"] > RESET_TIMEOUT_S:
        _R["go"] = True
        builtins._nav_reset_sub.unsubscribe(); builtins._nav_reset_sub = None
        print(f"[nav_pick] 팔 초기화 {'완료' if err < RESET_TOL_DEG else '시간 초과(경고)'}: 관절 오차 {err:.1f}°", flush=True)
        # 파지 스크립트는 물리 콜백 밖(다음 앱 업데이트)에서 실행 (콜백 안에서 새 구독을 만들지 않게)
        builtins._nav_reset_upd = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(_start_pick_after_reset)


builtins._nav_reset_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_reset_step)
print("[nav_pick] 접수됨 — 팔 초기화 후 파지 자동 시작", flush=True)
