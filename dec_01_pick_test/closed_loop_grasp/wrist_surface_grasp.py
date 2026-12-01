"""손목 깊이 카메라 표면 분석 → 최적 파지 위치 → 집어서 들어 올리기 (새로 작성, 기존 플래너 미사용).

사용하는 기존 부분: 로봇 연결(IsaacRemoteSession.attach, 차체 브레이크 포함), 손목 카메라 촬영(IsaacObservationSource),
USD 기구학 IK(backend.ik). 팔·그리퍼 이동은 이 파일에서 관절 목표를 직접 보냄.

알고리즘
  1) 대기 자세 촬영 → 봉투 대략 위치 → 좌·우 비스듬한 시점(IK, 경로 전체 봉투 금지구역 8 cm 이격)으로 추가 촬영
  2) 표면 점(base_link)을 높이 2 cm 단면으로 자르고, 단면마다 닫는 방향 θ(0~165°, 15° 간격)별로 폭 측정
     폭 = 닫힘축으로 투영한 점들의 범위 (앞면만 보인 단면은 대칭 가정 없이 '관측된 범위'만 사용)
  3) 점수 = 쥘 수 있는 폭(12~30 cm) 필수 + 꽉 쥘 여유(좁을수록 +) + 높이(몸통 30~60%) + 양쪽 접촉면 관측 + 중심 근접
  4) 1위 → IK: 위(+0.22) → 대기(접근축 0.15 뒤) → 직선 하강 → 닫기 → 4 cm 씩 들기 → 봉투 물리 높이로 성공 판정

사용: python3 src/part3_perception/closed_loop_grasp/wrist_surface_grasp.py --host 10.10.0.1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_PART3_DIR = Path(__file__).resolve().parents[1]
if str(_PART3_DIR) not in sys.path:
    sys.path.insert(0, str(_PART3_DIR))

from closed_loop_grasp.config import GraspSystemConfig
from closed_loop_grasp.isaac_adapter import IsaacObservationSource, IsaacRemoteSession, ReplicatorMaskProvider

# 그리퍼 (2FGP20): 손가락 슬라이드 0(최대 개구 0.35 m) ~ 0.125(0.10 m)
RAW_OPEN_M, SLIDE_MAX = 0.35, 0.125
TCP_IN_HOUSING = np.array([0.295, 0.0, 0.0])
W_MIN, W_MAX = 0.12, 0.30          # 쥘 수 있는 물체 폭 (손가락이 닿고 꽉 쥘 여유 + 벌림 여유 2.5 cm)
SLICE_M = 0.02
THETAS_DEG = np.arange(0, 180, 15)
H_PREF = (0.30, 0.60)              # 몸통 높이 대비 선호 파지 높이
TILT_DEG = 10.0                    # 수직에서 로봇 반대쪽으로 기울인 접근
PRE_M, HOVER_M = 0.15, 0.22
LIFT_STEP, LIFT_TOTAL, LIFT_OK = 0.04, 0.24, 0.10
KEEP_PAD_M = 0.08                  # 스캔 이동 시 봉투 금지 구역 이격
# 하우징 바닥(손가락 뿌리) = TCP 에서 접근축 뒤로 0.155 m. 봉투가 이 아래 HOUSING_GAP 안에 오면 하우징으로 누르게 됨 → 그만큼 위로 물림
HOUSING_BOTTOM_X, HOUSING_GAP = 0.14, 0.03
PAD_X = (0.20, 0.355)              # 하늘색 패드 구간 (하우징 프레임 x)
PAD_MIN_PTS = 40                   # 두 패드 사이(물린 뒤)에 있어야 할 봉투 표면 점 수
# 봉투 물렁함 근사 (PhysX 유연 접촉): 누르는 힘 / 강성 = 눌림 깊이 (200 N / 5000 = 4 cm)
SOFT_STIFF, SOFT_DAMP, BAG_FRICTION = 5000.0, 150.0, 0.8


TRAY_USD_REL = "assets/robot/tray_amr/tray_amr.usd"
PLACE_CLEAR_M = 0.06               # 봉투 바닥 ↔ 바구니 벽 윗면 여유
PLACE_STEP_M = 0.05
CARRY_VMAX = 0.25                  # 봉투 든 채 이동 속도 (rad/s), 빠르면 관성으로 빠짐
DROP_M = 0.10                      # 봉투가 TCP 기준 예상 높이보다 이만큼 내려가면 떨어진 것으로 판단
STAND_CLEAR_R = 0.55               # 당길 때 1축에서 최소 수평 거리 (스탠드·제어기 박스 위로 봉투가 걸리지 않게)


def find_tray(s, repo: str, xy=None) -> dict:
    """장면의 Tray AMR 바구니를 찾음 (사용자가 옮긴 위치 그대로 사용). 없을 때만 추가, --tray-xy 를 주면 그 위치로 이동.
    반환: 바구니 박스(로컬 범위 lo/hi, 로컬→월드 M), 월드→base_link 는 호출 쪽에서 변환."""
    mv = "None" if xy is None else f"({xy[0]}, {xy[1]})"
    return json.loads(s.run_code(f"""
import json, omni.usd
from pxr import UsdGeom, Gf
st = omni.usd.get_context().get_stage()
tray = None
for p in st.GetPrimAtPath("/World").GetChildren():
    if "tray" in p.GetName().lower():
        tray = p; break
mv = {mv}
if tray is None:
    import omni.timeline; omni.timeline.get_timeline_interface().stop()
    tray = st.DefinePrim("/World/tray_amr", "Xform"); tray.GetReferences().AddReference({repo + "/" + TRAY_USD_REL!r})
    mv = mv or (-0.45, 0.0)
if mv is not None:
    xf = UsdGeom.Xformable(tray); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(mv[0], mv[1], 0.0))
from pxr import Usd
bc = UsdGeom.BBoxCache(0, ["default"])
cand = [p for p in Usd.PrimRange(tray) if "basket" in p.GetName().lower() and "joint" not in p.GetName().lower()
        and not bc.ComputeWorldBound(p).ComputeAlignedRange().IsEmpty()]   # 조인트(basket_joint)·빈 박스 제외
cand.sort(key=lambda p: (p.GetName() != "trash_basket", len(p.GetPath().pathString)))
bk = cand[0] if cand else tray
bb = bc.ComputeWorldBound(bk)
r = bb.GetRange()
M = [[float(bb.GetMatrix()[i][j]) for j in range(4)] for i in range(4)]
print(json.dumps({{"path": str(bk.GetPath()), "lo": list(r.GetMin()), "hi": list(r.GetMax()), "M": M}}))""").splitlines()[-1])


def T_world_base(s) -> np.ndarray:
    return np.array(json.loads(s.run_code(
        "import json, omni.usd, numpy as np; from pxr import UsdGeom; st=omni.usd.get_context().get_stage(); "
        "print(json.dumps(np.array(UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath('/World/arm_amr/base_link')), dtype=float).T.tolist()))"
    ).splitlines()[-1]))


VIEW_COLORS = {"home": (1.0, 0.85, 0.1), "left": (0.2, 0.9, 0.3), "right": (0.25, 0.55, 1.0)}


def draw_cloud(s, Twb, clouds, grasp=None, max_pts=1800):
    """찍은 점군을 Isaac 뷰포트에 표시 (시점별 색: 대기=노랑, 좌=초록, 우=파랑). grasp=(TCP, 닫힘축, 폭) 이면 닫힘선(하늘색)+TCP(자홍)."""
    rng = np.random.default_rng(0)
    n_each = max(1, max_pts // max(1, len(clouds)))
    pts, cols = [], []
    for name, P in clouds:
        if not len(P):
            continue
        sel = rng.choice(len(P), min(len(P), n_each), replace=False)
        W = (Twb[:3, :3] @ P[sel].T).T + Twb[:3, 3]
        pts += [tuple(round(float(v), 4) for v in w) for w in W]
        cols += [VIEW_COLORS.get(name, (1, 1, 1)) + (1.0,)] * len(sel)
    ln = ""
    if grasp is not None:
        tcp, cl, w = grasp
        a = Twb[:3, :3] @ (tcp - 0.5 * w * cl) + Twb[:3, 3]; b = Twb[:3, :3] @ (tcp + 0.5 * w * cl) + Twb[:3, 3]
        t = Twb[:3, :3] @ tcp + Twb[:3, 3]
        ln = (f"dd.draw_lines([{tuple(a.round(4).tolist())}], [{tuple(b.round(4).tolist())}], [(0.2, 0.85, 1.0, 1.0)], [8])\n"
              f"dd.draw_points([{tuple(t.round(4).tolist())}], [(1.0, 0.2, 1.0, 1.0)], [18])\n")
    try:
        s.run_code("from isaacsim.util.debug_draw import _debug_draw\n"
                   "dd = _debug_draw.acquire_debug_draw_interface(); dd.clear_points(); dd.clear_lines()\n"
                   f"dd.draw_points({pts}, {cols}, [5] * {len(pts)})\n" + ln + "print('ok')")
        print(f"[Viz] 점군 {len(pts)}점 표시 (노랑=대기, 초록=좌, 파랑=우{', 하늘색 선=파지 닫힘선' if grasp is not None else ''})")
    except Exception as e:   # 표시 실패는 파지에 영향 없음
        print(f"[Viz] 표시 실패: {e}")


def make_bag_soft(s) -> str:
    """봉투 충돌체에 유연 접촉 물리 재질 바인딩 (시뮬 재시작 후 적용)."""
    return s.run_code(f"""
import omni.usd
from pxr import Usd, UsdPhysics, UsdShade, PhysxSchema
st = omni.usd.get_context().get_stage()
mp = "/World/PhysicsMaterials/BagSoft"
mat = UsdShade.Material.Define(st, mp)
pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
pm.CreateStaticFrictionAttr({BAG_FRICTION}); pm.CreateDynamicFrictionAttr({BAG_FRICTION}); pm.CreateRestitutionAttr(0.0)
px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
px.CreateCompliantContactStiffnessAttr({SOFT_STIFF}); px.CreateCompliantContactDampingAttr({SOFT_DAMP})
n = 0
for p in Usd.PrimRange(st.GetPrimAtPath("/World/trash_bag")):
    if p.HasAPI(UsdPhysics.CollisionAPI):
        UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics"); n += 1
print("soft colliders", n)""").splitlines()[-1]


def fit_pads(T_g, appr, P):
    """하우징 아래 여유가 HOUSING_GAP 이 되도록 접근축 뒤로 물린 거리와, 물린 뒤 두 패드 사이 봉투 점 수."""
    R = T_g[:3, :3]
    L = (P - T_g[:3, 3]) @ R                          # 하우징 프레임 (x = 접근축, y = 닫힘축)
    foot = (np.abs(L[:, 1]) < 0.20) & (np.abs(L[:, 2]) < 0.12)       # 하우징 발자국 안의 점
    back = 0.0
    if np.any(foot):
        back = max(0.0, float(HOUSING_BOTTOM_X + HOUSING_GAP - L[foot, 0].min()))
    L2 = L.copy(); L2[:, 0] += back                   # 물린 뒤 (점이 하우징에서 그만큼 멀어짐)
    between = (L2[:, 0] > PAD_X[0]) & (L2[:, 0] < PAD_X[1]) & (np.abs(L2[:, 1]) < 0.17) & (np.abs(L2[:, 2]) < 0.075)
    return back, int(np.sum(between))


# ---------------------------------------------------------------- 저수준 이동 (관절 목표 직접)
class Arm:
    def __init__(self, s: IsaacRemoteSession):
        self.s = s

    def q(self) -> np.ndarray:
        return np.array(json.loads(self.s.run_code(
            "import builtins, json; c=builtins._clg; print(json.dumps(c['v'].get_dof_positions().reshape(-1)[c['ai']].astype(float).tolist()))"
        ).splitlines()[-1]))

    def goto(self, q, vmax=0.6, timeout=8.0) -> float:
        """관절 목표 전송 후 도달(0.02 rad)까지 대기. 남은 최대 오차(rad) 반환."""
        self.s.run_code(f"import builtins, numpy as np; c=builtins._clg; c['arm_vmax']={vmax}; c['q_target']=np.array({[float(x) for x in q]})")
        t0, err = time.time(), 9.0
        while time.time() - t0 < timeout:
            err = float(np.max(np.abs(self.q() - np.asarray(q))))
            if err < 0.02:
                break
            time.sleep(0.1)
        return err

    def grip(self, slide: float, wait=1.2):
        self.s.run_code(f"import builtins; builtins._clg['grip_slide_target']={float(slide)}")
        time.sleep(wait)
        d = json.loads(self.s.run_code(
            "import builtins, json; c=builtins._clg; p=c['v'].get_dof_positions().reshape(-1); "
            "print(json.dumps({'s0': float(p[c['si'][0]]), 's1': float(p[c['si'][1]]), 'f': float(c['contact_N'])}))").splitlines()[-1])
        return RAW_OPEN_M - (abs(d["s0"]) + abs(d["s1"])), d["f"]


def phys_pos(s, path) -> np.ndarray:
    return np.array(json.loads(s.run_code(
        f"import omni.physx, json; print(json.dumps(list(omni.physx.get_physx_interface().get_rigidbody_transformation({path!r})['position'])))"
    ).splitlines()[-1]))


# ---------------------------------------------------------------- 관측 → 표면 점
def surface_points(obs) -> np.ndarray:
    m = obs.mask & np.isfinite(obs.depth_m) & (obs.depth_m > 0.15)
    v, u = np.nonzero(m)
    z = obs.depth_m[v, u]
    k = obs.intrinsics
    pc = np.stack([(u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z], 1)
    return pc @ obs.T_base_cam[:3, :3].T + obs.T_base_cam[:3, 3]


def housing_pose(tcp, approach, closing):
    x = approach / np.linalg.norm(approach)
    y = closing - np.dot(closing, x) * x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    if z[2] < 0:
        y, z = -y, -z
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = tcp - T[:3, :3] @ TCP_IN_HOUSING
    return T


def look_at(cam, tgt):
    z = (tgt - cam) / np.linalg.norm(tgt - cam)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, cam
    return T


def arm_points(backend, q) -> np.ndarray:
    Ts = backend.fk(q)
    pts = [Ts[i][:3, 3] + (Ts[i + 1][:3, 3] - Ts[i][:3, 3]) * a for i in range(2, len(Ts) - 1) for a in (0.5, 1.0)]
    T = Ts[-1]   # 하우징 + 손가락 끝 몇 점
    for p in ([0.0, 0, 0], [0.14, 0.2, 0], [0.14, -0.2, 0], [0.355, 0.17, 0], [0.355, -0.17, 0], [0.355, 0, 0]):
        pts.append(T[:3, :3] @ np.array(p) + T[:3, 3])
    return np.array(pts)


def box_clear(P, lo, hi) -> float:
    d = np.maximum(np.maximum(lo - P, P - hi), 0.0)
    return float(np.min(np.linalg.norm(d, axis=1)))


# ---------------------------------------------------------------- 표면 분석 → 파지 후보
def analyze(P: np.ndarray):
    top = float(P[:, 2].max())
    body_top = 0.80 * top                      # 위 20% 는 매듭·목
    c_all = np.median(P[P[:, 2] < body_top, :2], axis=0)
    cands = []
    for z0 in np.arange(0.03, body_top, SLICE_M):
        S = P[(P[:, 2] >= z0) & (P[:, 2] < z0 + SLICE_M)]
        if len(S) < 30:
            continue
        rel = (z0 + SLICE_M / 2) / body_top
        for th in THETAS_DEG:
            a = np.radians(th)
            ax, pe = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            pr, pp = S[:, :2] @ ax, S[:, :2] @ pe
            lo, hi = np.percentile(pr, 2), np.percentile(pr, 98)
            w = float(hi - lo)
            if not (W_MIN <= w <= W_MAX):
                continue
            mid_pe = float(np.median(pp))
            # 양쪽 접촉면 관측: 닫힘축 양 끝 2 cm 띠 안에, 단면 중앙(수직 방향 ±3 cm) 점이 있는가
            band = np.abs(pp - mid_pe) < 0.03
            n_lo, n_hi = int(np.sum(band & (pr < lo + 0.02))), int(np.sum(band & (pr > hi - 0.02)))
            seen = min(n_lo, n_hi) / 10.0
            center = ax * (lo + hi) / 2 + pe * mid_pe
            score = (2.0 * (W_MAX - w) / (W_MAX - W_MIN)                                     # 꽉 쥘 여유
                     + 1.5 * (1.0 if H_PREF[0] <= rel <= H_PREF[1] else 0.3)                # 높이
                     + 1.5 * min(1.0, seen)                                                  # 양쪽 접촉면 관측
                     - 3.0 * float(np.linalg.norm(center - c_all)))                          # 중심 근접
            cands.append(dict(z=z0 + SLICE_M / 2, rel=rel, theta=float(th), width=w, seen=min(n_lo, n_hi),
                              center=[float(center[0]), float(center[1])], score=float(score)))
    cands.sort(key=lambda c: -c["score"])
    return cands, top, body_top


def _rot(axis, deg):
    a = np.radians(deg); K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _move_line(arm, backend, q0, R0, p_from, p_to, close_ax, tag, held=None, max_tilt=90):
    """TCP 를 직선으로 이동 (5 cm 간격). IK 가 안 되면 닫힘축 기울임(±90°)·수직축 회전을 바꿔 재시도 (봉투는 패드 사이 유지). 성공 시 마지막 q, 실패 시 None."""
    n = max(1, int(np.ceil(np.linalg.norm(p_to - p_from) / PLACE_STEP_M)))
    qk, tilt = q0, (0, 0)
    for k in range(1, n + 1):
        w = p_from + (p_to - p_from) * k / n
        okn = False
        opts = sorted({tilt} | {(t, y) for t in range(-max_tilt, max_tilt + 1, 15) for y in (0, 45, -45, 90, -90, 180)},
                      key=lambda o: abs(o[0] - tilt[0]) + 0.5 * abs(((o[1] - tilt[1]) + 180) % 360 - 180))
        for dt in opts:
            Tk = np.eye(4); Tk[:3, :3] = _rot(np.array([0, 0, 1.0]), dt[1]) @ _rot(close_ax, dt[0]) @ R0; Tk[:3, 3] = w - Tk[:3, :3] @ TCP_IN_HOUSING
            qn, okn, _ = backend.ik(Tk, qk, iters=100)
            if okn:
                tilt = dt; break
        if not okn:
            print(f"[Place] {tag}: IK 실패 at {np.round(w, 3).tolist()} (base_link)")
            return None
        # 자세가 크게 바뀌는 단계(관절 0.5 rad 이상)는 더 천천히 → 봉투가 흔들려 빠지지 않게
        arm.goto(qn, 0.15 if np.max(np.abs(qn - qk)) > 0.5 else CARRY_VMAX, timeout=15.0); qk = qn
        if held is not None and not held(f"{tag} {k}/{n}"):
            return None
    print(f"[Place] {tag}: {n}단계 완료 (닫힘축 기울임 {tilt[0]}°, 수직축 회전 {tilt[1]}°)")
    return qk


def place_in_basket(s, arm, backend, basket, q_l, Twb, bag0, rise, res, out) -> bool:
    """들어 올린 봉투를 로봇 뒤(어느 방향이든) Tray 바구니에 넣기.
    ① 제자리 수직 상승(바구니 벽 위 높이) → ② 1축 쪽으로 당김 → ③ 1축(J1)만 회전 → ④ 바구니 위 → ⑤ 열기. 매 단계 봉투 낙하 감시."""
    F = lambda x: np.asarray(x, dtype=float)
    Twb, bag0, rise = F(Twb), F(bag0), float(rise)
    for k in ("c_base", "M_np", "lo_l", "hi_l"):
        basket[k] = F(basket[k])
    basket["top_base"] = float(basket["top_base"])
    T_now = F(backend.fk(q_l)[-1])
    tcp_now = T_now[:3, :3] @ TCP_IN_HOUSING + T_now[:3, 3]
    mount = F(backend.fk(q_l)[0])[:3, 3]                            # 팔 마운트 = 1축 위치 (base_link)
    bag_z_base = float((np.linalg.inv(Twb) @ np.r_[bag0[:3] + [0, 0, rise], 1])[2])
    hang = float(tcp_now[2] - bag_z_base)                        # TCP 아래로 늘어진 봉투 길이
    z_tgt = basket["top_base"] + hang + PLACE_CLEAR_M
    z_carry = max(z_tgt, tcp_now[2])
    cb = basket["c_base"].copy()
    # 바구니 박스(base_link) 를 0.18 m 줄인 영역에서 팔 1축에 가장 가까운 점 = 목표 xy (바구니 중심은 팔이 안 닿음)
    cbox = (np.linalg.inv(Twb) @ basket["M_np"] @ np.array([[x, y, z, 1] for x in (basket["lo_l"][0], basket["hi_l"][0])
            for y in (basket["lo_l"][1], basket["hi_l"][1]) for z in (basket["lo_l"][2], basket["hi_l"][2])]).T).T[:, :3]
    blo, bhi = cbox.min(0)[:2] + 0.18, cbox.max(0)[:2] - 0.18
    mount0 = F(backend.fk(q_l)[0])[:3, 3]
    cb[:2] = np.clip(mount0[:2], np.minimum(blo, bhi), np.maximum(blo, bhi))
    print(f"[Place] 늘어짐 {hang:.2f} m → 운반 높이 {z_carry:.2f} m, 바구니 위 TCP 목표 {np.round([cb[0], cb[1], z_tgt], 2).tolist()}")
    Tbw = np.linalg.inv(Twb)

    def held(tag):
        """봉투가 아직 손에 있는지: 봉투 높이(base) 가 'TCP 높이 - 늘어짐' 보다 DROP_M 이상 낮으면 떨어진 것."""
        bz = float((Tbw @ np.r_[F(phys_pos(s, "/World/trash_bag/TiedBagModel"))[:3], 1])[2])
        Tq = F(backend.fk(arm.q())[-1]); tz = float((Tq[:3, :3] @ TCP_IN_HOUSING + Tq[:3, 3])[2])
        if bz < tz - hang - DROP_M:
            print(f"[Place] 봉투 떨어짐! ({tag}) 봉투 높이 {bz:.2f} m, 예상 {tz - hang:.2f} m")
            res.update(place_ok=False, dropped_at=tag); json.dump(res, open(out / "result.json", "w"), indent=1)
            return False
        return True

    arm.grip(SLIDE_MAX, 0.3)                                     # 닫힘 명령 유지 확인
    # ① 제자리에서 수직으로 바구니 벽 위 높이까지 (자세는 닫힘축 기울임 ±45° 까지만 허용)
    p1 = np.r_[tcp_now[:2], z_carry]
    q1 = _move_line(arm, backend, q_l, T_now[:3, :3], tcp_now, p1, T_now[:3, 1], "수직 상승", held, max_tilt=45)
    if q1 is None and "dropped_at" in res:
        return False
    if q1 is None:   # 먼 곳에서 끝까지 못 올리면 당기면서 올림
        q1 = arm.q(); T1 = F(backend.fk(q1)[-1]); p0 = T1[:3, :3] @ TCP_IN_HOUSING + T1[:3, 3]
        d0 = p0[:2] - mount[:2]
        q1 = _move_line(arm, backend, q1, T1[:3, :3], p0, np.r_[mount[:2] + d0 / np.linalg.norm(d0) * STAND_CLEAR_R, z_carry],
                        T1[:3, 1], "당기며 상승", held)
        if q1 is None:
            return False
    # ② 1축 쪽으로 당김 (높이 유지)
    T1 = F(backend.fk(q1)[-1]); p1 = T1[:3, :3] @ TCP_IN_HOUSING + T1[:3, 3]
    d = p1[:2] - mount[:2]; r = np.linalg.norm(d)
    if r > STAND_CLEAR_R + 0.02:
        q1 = _move_line(arm, backend, q1, T1[:3, :3], p1, np.r_[mount[:2] + d / r * STAND_CLEAR_R, z_carry], T1[:3, 1], "당김", held)
        if q1 is None:
            return False
    # ③ J1 회전만 (팔 전체가 강체처럼 돌아 IK 불필요, 짧은 방향, 천천히)
    dphi = math.atan2(cb[1] - mount[1], cb[0] - mount[0]) - math.atan2(d[1], d[0])
    dphi = (dphi + math.pi) % (2 * math.pi) - math.pi
    n = max(1, int(np.ceil(abs(dphi) / math.radians(15))))
    for k in range(1, n + 1):
        qs = q1.copy(); qs[0] += dphi * k / n
        arm.goto(qs, CARRY_VMAX, timeout=15.0)
        if not held(f"1축 회전 {k}/{n}"):
            return False
    print(f"[Place] 1축 회전 {math.degrees(dphi):.0f}° ({n}단계)")
    T2 = F(backend.fk(qs)[-1]); p2 = T2[:3, :3] @ TCP_IN_HOUSING + T2[:3, 3]
    # ④ 바구니 위로 (높이 유지하며 수평 이동 후 목표 높이)
    q3 = _move_line(arm, backend, qs, T2[:3, :3], p2, np.array([cb[0], cb[1], z_tgt]), T2[:3, 1], "바구니 위로", held)
    if q3 is None:
        return False
    # ⑤ 열기 → 낙하 → 판정 (바구니 로컬 박스 안인지)
    arm.grip(0.0, 2.0); time.sleep(1.5)
    bp = F(phys_pos(s, "/World/trash_bag/TiedBagModel"))
    pl = (np.linalg.inv(basket["M_np"]) @ np.r_[bp[:3], 1])[:3]
    lo, hi = basket["lo_l"], basket["hi_l"]
    inside = bool(lo[0] < pl[0] < hi[0] and lo[1] < pl[1] < hi[1] and pl[2] > lo[2] - 0.05)
    res.update(place_ok=inside, bag_final_world=bp.tolist(), place_hang_m=hang, place_z_tgt=z_tgt, place_rot_deg=math.degrees(dphi))
    json.dump(res, open(out / "result.json", "w"), indent=1)
    print(f"[Place] {'바구니 안 적재 성공' if inside else '적재 실패'}: 봉투 월드 위치 {np.round(bp[:3], 3).tolist()}")
    return inside


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.1")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--out", default="logs/wrist_grasp")
    ap.add_argument("--keep", action="store_true", help="실패해도 Stop→Play 안 함")
    ap.add_argument("--place", action="store_true", help="집은 뒤 Tray AMR 바구니에 넣기")
    ap.add_argument("--tray-xy", type=float, nargs=2, default=None, help="주면 Tray 를 이 월드 xy 로 옮김 (기본: 지금 위치 그대로)")
    ap.add_argument("--remote-repo", default="/home/rokey/echo_trash_closedloop")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = GraspSystemConfig()

    s = IsaacRemoteSession(host=a.host, port=a.port, timeout=60)
    s.run_code("import builtins; builtins._clg = None; print('reset')")
    basket = find_tray(s, a.remote_repo, a.tray_xy) if a.place else None
    print(f"[Soft] {make_bag_soft(s)} (강성 {SOFT_STIFF:.0f} N/m, 감쇠 {SOFT_DAMP:.0f}, 마찰 {BAG_FRICTION})")
    s.run_code("import omni.timeline; omni.timeline.get_timeline_interface().stop()"); time.sleep(2)   # 재질은 재생 시작 때 적용
    s.run_code("import omni.timeline; omni.timeline.get_timeline_interface().play()"); time.sleep(3)
    backend = s.attach(arm_root="/World/arm_amr", bag_prim="/World/trash_bag")
    arm = Arm(s)
    cam = IsaacObservationSource(s, ReplicatorMaskProvider(target_label="trash_bag"))
    q_home = arm.q()
    Twb = T_world_base(s); Tbw = np.linalg.inv(Twb)
    if basket:
        M = np.array(basket["M"]).T                              # Gf 행 벡터 → 열 벡터 규약
        lo_l, hi_l = np.array(basket["lo"]), np.array(basket["hi"])
        corners = np.array([[x, y, z, 1] for x in (lo_l[0], hi_l[0]) for y in (lo_l[1], hi_l[1]) for z in (lo_l[2], hi_l[2])])
        cb = (Tbw @ M @ corners.T).T[:, :3]                       # 바구니 꼭짓점 (base_link)
        basket.update(M_np=M, c_base=cb.mean(0), top_base=float(cb[:, 2].max()), lo_l=lo_l, hi_l=hi_l)
        print(f"[Tray] {basket['path']}: 중심(base) {np.round(cb.mean(0)[:2], 2).tolist()}, 윗면 z {basket['top_base']:.2f} m, 크기 {np.round(cb.max(0)[:2] - cb.min(0)[:2], 2).tolist()} m")
    bag0 = phys_pos(s, "/World/trash_bag/TiedBagModel")

    # 1) 촬영: 대기 자세
    o0 = cam.get_observation()
    P = [surface_points(o0)]
    names = ["home"]
    T_h_cam = np.linalg.inv(backend.fk(q_home)[-1]) @ o0.T_base_cam
    lo0, hi0 = P[0].min(0), P[0].max(0)
    c0 = np.array([lo0[0] + 0.5 * (hi0[1] - lo0[1]), 0.5 * (lo0[1] + hi0[1]), 0.5 * hi0[2]])
    keep_lo = np.array([lo0[0], lo0[1], 0.0]) - KEEP_PAD_M
    keep_hi = np.array([lo0[0] + (hi0[1] - lo0[1]), hi0[1], hi0[2]]) + KEEP_PAD_M
    print(f"[Scan] 대기 자세 {len(P[0])}점, 대략 중심 {np.round(c0, 3).tolist()}")
    # 좌·우 비스듬한 시점
    u = c0[:2] / np.linalg.norm(c0[:2])
    for name, az in (("left", 1), ("right", -1)):
        done = False
        for ang in (70, 55, 40):
            for el in (50, 62, 74):
                for d in (0.60, 0.70):
                    r = math.radians(az * ang)
                    dir_xy = -np.array([u[0] * math.cos(r) - u[1] * math.sin(r), u[0] * math.sin(r) + u[1] * math.cos(r)])
                    e = math.radians(el)
                    camp = np.array([c0[0] + d * math.cos(e) * dir_xy[0], c0[1] + d * math.cos(e) * dir_xy[1], c0[2] + d * math.sin(e)])
                    for roll in (0, 90, -90, 180):
                        T_cam = look_at(camp, c0)
                        R = np.eye(4); rr = math.radians(roll)
                        R[:3, :3] = [[math.cos(rr), -math.sin(rr), 0], [math.sin(rr), math.cos(rr), 0], [0, 0, 1]]
                        q, ok, err = backend.ik(T_cam @ R @ np.linalg.inv(T_h_cam), q_home, iters=100)
                        if not ok or err > 0.01:
                            continue
                        path_ok = all(box_clear(arm_points(backend, (1 - t) * q_home + t * q), keep_lo, keep_hi) > 0.0
                                      and arm_points(backend, (1 - t) * q_home + t * q)[:, 2].min() > 0.05 for t in np.linspace(0, 1, 15))
                        if not path_ok:
                            continue
                        arm.goto(q, 0.5)
                        time.sleep(0.5)
                        o = cam.get_observation()
                        P.append(surface_points(o)); names.append(name)
                        print(f"[Scan] {name}: 방위 {az*ang}° 고각 {el}° 거리 {d} m → {len(P[-1])}점")
                        arm.goto(q_home, 0.5)
                        done = True
                        break
                    if done: break
                if done: break
            if done: break
        if not done:
            print(f"[Scan] {name}: 안전한 시점 없음")
    clouds = list(zip(names, P))
    draw_cloud(s, Twb, clouds)
    P = np.vstack(P)
    np.save(out / "surface_points.npy", P)

    # 2~3) 표면 분석
    cands, top, body_top = analyze(P)
    print(f"[Surface] 점 {len(P)}, 최고점 {top:.3f} m, 몸통 상단 {body_top:.3f} m, 후보 {len(cands)}개")
    print(f"{'#':>2} {'높이m':>6} {'상대':>4} {'닫힘θ°':>6} {'폭cm':>5} {'양면점':>5} {'점수':>5}  중심xy")
    for i, c in enumerate(cands[:8]):
        print(f"{i+1:>2} {c['z']:>6.3f} {c['rel']:>4.2f} {c['theta']:>6.0f} {c['width']*100:>5.1f} {c['seen']:>5} {c['score']:>5.2f}  {np.round(c['center'], 3).tolist()}")
    json.dump(cands[:20], open(out / "candidates.json", "w"), indent=1)

    # 4) 상위 후보부터 IK 가능한 첫 번째로 실행 (한 번만 집음)
    chosen = None
    for c in cands[:20]:
        tcp = np.array([c["center"][0], c["center"][1], c["z"]])
        uu = tcp[:2] / np.linalg.norm(tcp[:2])
        t = math.radians(TILT_DEG)
        appr = np.array([uu[0] * math.sin(t), uu[1] * math.sin(t), -math.cos(t)])
        cl = np.array([math.cos(math.radians(c["theta"])), math.sin(math.radians(c["theta"])), 0.0])
        T_g = housing_pose(tcp, appr, cl)
        back, n_pad = fit_pads(T_g, appr, P)
        if n_pad < PAD_MIN_PTS:
            continue
        T_g[:3, 3] -= appr * back
        tcp = tcp - appr * back
        c = dict(c, backoff=back, pad_pts=n_pad, z_tcp=float(tcp[2]))
        T_p = T_g.copy(); T_p[:3, 3] -= appr * PRE_M
        T_hv = T_p.copy(); T_hv[2, 3] += HOVER_M
        q_hv, ok1, _ = backend.ik(T_hv, q_home, iters=150)
        q_p, ok2, _ = backend.ik(T_p, q_hv, iters=150)
        path, qk = [], q_p
        for k in range(1, 7):
            Tk = T_p.copy(); Tk[:3, 3] += appr * PRE_M * k / 6
            qk, okk, _ = backend.ik(Tk, qk, iters=80)
            if not okk:
                break
            path.append(qk)
        lift, ql = [], path[-1] if path else None
        if ok1 and ok2 and len(path) == 6:
            for k in range(1, int(round(LIFT_TOTAL / LIFT_STEP)) + 1):
                Tk = T_g.copy(); Tk[2, 3] += LIFT_STEP * k
                ql, okl, _ = backend.ik(Tk, ql, iters=80)
                if not okl:
                    break
                lift.append(ql)
        if ok1 and ok2 and len(path) == 6 and len(lift) >= 3:
            chosen = (c, q_hv, q_p, path, lift)
            break
    if chosen is None:
        print("[Grasp] IK 가능한 후보 없음 → 집지 않음")
        return 1
    c, q_hv, q_p, path, lift = chosen
    print(f"[Grasp] 하우징 여유 맞춤: {c['backoff']*100:.1f} cm 위로 → TCP 높이 {c['z_tcp']:.3f} m, 패드 사이 봉투 점 {c['pad_pts']}")
    draw_cloud(s, Twb, clouds, grasp=(np.array([c["center"][0], c["center"][1], c["z_tcp"]]),
                                      np.array([math.cos(math.radians(c["theta"])), math.sin(math.radians(c["theta"])), 0.0]), c["width"]))
    print(f"[Grasp] 선택: 높이 {c['z']:.3f} m, 닫힘 {c['theta']:.0f}°, 폭 {c['width']*100:.1f} cm (들기 IK {len(lift)*LIFT_STEP:.2f} m)")

    arm.grip(0.0, 0.6)                                    # 최대 개구
    arm.goto(q_hv, 0.6); arm.goto(q_p, 0.5)
    for qk in path:
        arm.goto(qk, 0.3)
    w, f = arm.grip(SLIDE_MAX, 2.0)                       # 끝까지 닫기 → 봉투에 막혀 멈춤
    print(f"[Grasp] 닫힘: 폭 {w*100:.1f} cm, 접촉력 {f:.0f} N")
    for ql in lift:
        arm.goto(ql, 0.35)
    time.sleep(1.0)
    w2, f2 = arm.grip(SLIDE_MAX, 0.2)
    rise = float(phys_pos(s, "/World/trash_bag/TiedBagModel")[2] - bag0[2])
    hz = float(phys_pos(s, "/World/arm_amr/m0609_2fgp20/Tool_2FGP20/Housing")[2])
    ok = rise >= LIFT_OK
    res = dict(choice=c, close_width=w, close_force=f, hold_force=f2, bag_rise_m=rise, housing_z=hz, success=ok)
    json.dump(res, open(out / "result.json", "w"), indent=1)
    print(f"[Result] {'성공' if ok else '실패'}: 봉투 {rise*100:.1f} cm 상승, 유지 폭 {w2*100:.1f} cm / 힘 {f2:.0f} N, 하우징 높이 {hz:.3f} m")
    if ok and basket:
        try:
            ok = place_in_basket(s, arm, backend, basket, np.asarray(lift[-1], dtype=float), Twb, bag0, rise, res, out)
        except Exception:
            import traceback; traceback.print_exc()
            print("[Place] 적재 코드 오류 → 봉투를 든 채로 멈춤 (위 Traceback 을 보내 주세요)")
            ok, a.keep = False, True
    if not ok and not a.keep:
        s.run_code("import omni.timeline; omni.timeline.get_timeline_interface().stop()"); time.sleep(2)
        s.run_code("import omni.timeline; omni.timeline.get_timeline_interface().play()")
        print("[Result] 실패 → Stop → Play")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
