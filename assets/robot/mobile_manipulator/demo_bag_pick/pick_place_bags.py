# 3단계(autoplay 가 Play 때 실행): M1013 + 2FGP20(A안) 로 차 앞 봉투 여러 개를 차례로 집어 Tray 바구니에 넣기 (20 L + 10 L) (Part 4 방식: 몸통 수평 접근 → 슬라이드 ±0.08 m → 인양)
# Lula 설정이 없어 USD 관절 정의(localPos/Rot, 축)로 직접 FK → 수치 IK(감쇠 최소자승). 실행 전 FK 를 시뮬 링크 위치와 대조
import builtins, numpy as np, omni.physx, omni.usd, omni.timeline
import omni.graph.core as _og
from scipy.spatial.transform import Rotation as _Rot
from pxr import Usd, UsdGeom, UsdPhysics, Gf
from isaacsim.core.simulation_manager import SimulationManager

ARM = getattr(builtins, "_arm_prim", "/World/arm_amr/m1013_2fgp20")     # setup_scene.py 가 팔 선택에 맞춰 지정
VARIANT = getattr(builtins, "_arm_variant", "m0609c")
# 팔별 파지 방식
#  m1013a: 수평 접근, Housing 기준 0.28 m 파지, 슬라이드 위치 목표 ±0.12 (닿으면 최대 힘으로 쥠), 집기 → 트레이 적재까지
#  m0609c: 팀원 M0609 시험(isaac_sim/M0609_FORCE_GRASP.md) 방식 — Housing 기준 0.295 m, 봉투 중심 7 cm 아래 + 15 mm 더 밀어 넣기,
#          핑거당 접촉력 목표(echo:targetPadForceN, 기본 85 N)로 닫기.
#          단, 팀원처럼 0.25 m 뒤에서 수평으로 밀고 들어가면 그리퍼가 차체 범퍼(x 0.39 m, 높이 0.35 m) 안쪽을 지나감
#          → 수평 자세 그대로 봉투 앞 위에서 '수직으로 내려와' 손가락이 봉투 양옆(여유 각 4 cm)을 감싸게 함
#          (45° 숙임 접근은 그리퍼 몸체 윗모서리가 봉투 앞-위로 파고들어 버림).
#          1차 시험(집어 들고 5 s 버티기) 성공 → 2차: 들고 → 옆 Tray 바구니 위로 → 놓기 (PICK_ONLY = False)
M0609C = VARIANT == "m0609c"
APPROACH_PITCH_DEG = 45.0 if M0609C else 0.0     # 접근 시 그리퍼 숙임 (아래로 +). 차체/범퍼 간섭 회피 + 바닥 반력 활용
GRASP_DZ = -0.07 if M0609C else 0.0              # 봉투 중심 대비 파지 높이 (m)
GRASP_DEPTH = 0.015 if M0609C else 0.0           # 접근 방향으로 더 밀어 넣기 (m)
PRE_DIST = 0.30                                  # m1013a: 접근 시작점 = 파지점에서 전방 축 뒤로 (m)
PRE_BACK_M = 0.16                                # m0609c: 대각선 접근 시작점 (접근축 뒤 m, 차체 간섭 회피)
DESCEND_FROM = (0.38, 0.08)                      # m0609c: hover/pre z 오프셋 (m)
EARLY_CONTACT_FORCE_N = 5.0                      # approach 중 조기 접촉 감지 임계값 (N)
EARLY_CONTACT_MIN_S = 0.40                       # approach 진행률 40% 이후부터 조기 접촉 체크
PICK_ONLY = False                                # True = 집어 들고 HOLD_S 버티기까지만 (트레이 적재 안 함)
HOLD_S = 5.0                                     # PICK_ONLY: 들어 올린 뒤 버티는 시간 (s)
# m0609c 운반 경로 (오프라인 IK 로 전부 도달 확인, WORKLOG 21번)
CARRY_BACK = 0.15                                # 들고 이동: 파지점에서 몸쪽으로 (m) → 팔 토크 줄임
CARRY_Z = 1.15                                   # 들고 이동 파지점 높이 (m) → 봉투 바닥 ≈ 0.95 m (바구니 테두리 0.83 m 위 12 cm)
DROP_EXTRA = 0.05                                # spawn_bags 의 '테두리 위 5 cm' 에 더 올림 (m) → 인양 때 4 cm 미끄러짐 감안
FORCE_GRIP = M0609C                              # 접촉력 제어 닫기 (팀원 방식)
FORCE_GAIN = 1e-5                                # m/N, 한 물리 스텝당 닫힘 보정 (팀원 값)
FORCE_STEP_MAX = 0.00035                         # m, 한 스텝 최대 보정 (120 Hz → 최대 4.2 cm/s)
SLIDE_MAX = 0.085                                # m, 접촉력 제어 시 최대 닫힘 (팀원 값)
CLOSE_TIMEOUT_S = 4.0
ARMJ = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
CHAIN = ["Model/base_link", "Model/link_1", "Model/link_2", "Model/link_3", "Model/link_4", "Model/link_5", "Model/link_6",
         "Model/tool0", "Tool_2FGP20/Housing"]
GRIP_OFF = np.array([0.295 if M0609C else 0.28, 0.0, 0.0])   # Housing 기준 파지 중심 (패드 x 0.13~0.35 의 중앙쯤)
SLIDE_CLOSE = (0.12, -0.12)   # 20 L(폭 0.27)·10 L(폭 0.21) 공용: 닿는 곳에서 멈추고 최대 200 N 으로 쥠
VMAX = 0.8                                    # 관절 보간 최대 속도 rad/s (빈손)
for k in ("_pick_sub", "_avoid_sub", "_fold_sub", "_drive_sub"):
    s = getattr(builtins, k, None)
    if s is not None:
        s.unsubscribe(); setattr(builtins, k, None)
st = omni.usd.get_context().get_stage()

def gf2np(M): return np.array(M).T
def qrot(q):   # Gf.Quat → 3x3
    return gf2np(Gf.Matrix4d().SetRotate(Gf.Quatd(q)))[:3, :3]
def H(pos, q):
    M = np.eye(4); M[:3, :3] = qrot(q); M[:3, 3] = np.array(pos, float); return M
def axis_rot(ax, a):
    c, s = np.cos(a), np.sin(a); R = np.eye(4)
    if ax == "X": R[1:3, 1:3] = [[c, -s], [s, c]]
    elif ax == "Y": R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
    else: R[0:2, 0:2] = [[c, -s], [s, c]]
    return R

# --- 관절 체인 (USD 관절 정의: body0 → body1) ---
joints = {}
for p in Usd.PrimRange(st.GetPrimAtPath(ARM)):
    if p.IsA(UsdPhysics.Joint):
        j = UsdPhysics.Joint(p); b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]; b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        if b1:
            joints[b1[0]] = (p, b0[0] if b0 else None)
links_seq = []
for a, b in zip(CHAIN[:-1], CHAIN[1:]):
    p, b0 = joints[f"{ARM}/{b}"]
    assert b0 == f"{ARM}/{a}", (b, b0)
    j = UsdPhysics.Joint(p)
    J0 = H(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()); J1 = H(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
    if p.IsA(UsdPhysics.RevoluteJoint):
        rj = UsdPhysics.RevoluteJoint(p)
        links_seq.append((J0, np.linalg.inv(J1), rj.GetAxisAttr().Get(), p.GetName(),
                          np.radians(rj.GetLowerLimitAttr().Get()), np.radians(rj.GetUpperLimitAttr().Get())))
    else:
        links_seq.append((J0, np.linalg.inv(J1), None, p.GetName(), 0, 0))
rev = [x[3] for x in links_seq if x[2] is not None]
assert rev == ARMJ, rev
LO = np.array([x[4] for x in links_seq if x[2] is not None]); HI = np.array([x[5] for x in links_seq if x[2] is not None])

def fk(T_base, q):
    T = T_base.copy(); i = 0; out = [T.copy()]
    for J0, J1i, ax, _, _, _ in links_seq:
        if ax is not None:
            T = T @ J0 @ axis_rot(ax, q[i]) @ J1i; i += 1
        else:
            T = T @ J0 @ J1i
        out.append(T.copy())
    return out          # 각 CHAIN 링크 월드 자세

def ik(T_base, T_goal, q0, iters=120):
    q = q0.copy()
    def err(q):
        T = fk(T_base, q)[-1]
        ep = T_goal[:3, 3] - T[:3, 3]
        Re = T_goal[:3, :3] @ T[:3, :3].T
        ang = _Rot.from_matrix(Re).as_rotvec()   # 회전 벡터(축×각). 반대칭 부분만 쓰면 180° 뒤집힘이 오차 0 이 됨
        return np.concatenate([ep, 0.3 * ang])
    for _ in range(iters):
        e = err(q)
        if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 3e-3:
            return q, True, e
        Jm = np.zeros((6, 6))
        for k in range(6):
            dq = np.zeros(6); dq[k] = 1e-4; Jm[:, k] = (err(q + dq) - e) / -1e-4
        q = np.clip(q + Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-3 * np.eye(6), e), LO, HI)
    return q, False, err(q)

sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view("/World/arm_amr/base_link")
m = v.shared_metatype; dofs = list(m.dof_names); lnk = list(m.link_names); L = lnk.index
ai = [dofs.index(j) for j in ARMJ]; si = [dofs.index("FingerNegativeSlide"), dofs.index("FingerPositiveSlide")]
def link_T(T, name):
    t = T[L(name)]; x, y, z, w = t[3:7]; return H(t[:3], Gf.Quatd(float(w), float(x), float(y), float(z)))
Tl = v.get_link_transforms().reshape(len(lnk), 7)
q_now = v.get_dof_positions().reshape(-1)[ai].astype(float)
T_base = link_T(Tl, "base_link_0")
F = fk(T_base, q_now)
fk_err = {n.split("/")[-1]: round(float(np.linalg.norm(F[i][:3, 3] - link_T(Tl, n.split("/")[-1])[:3, 3])) * 1000, 2)
          for i, n in enumerate(CHAIN) if n.split("/")[-1] in lnk and n != "Model/base_link"}
print("FK 대조 (mm):", fk_err)

# --- 목표: 몸통 수평 접근 (Housing x = 차 전방, z = 위) → 들기 → 바구니 쪽(Housing x = 트레이 방향)으로 옮겨 놓기 ---
car = link_T(Tl, "base_link"); fwd = car[:3, 0] * np.array([1, 1, 0]); fwd /= np.linalg.norm(fwd)
side = builtins._tray_dir
R_front = np.column_stack([fwd, np.cross([0, 0, 1], fwd), [0, 0, 1]])
R_side = np.column_stack([side, np.cross([0, 0, 1], side), [0, 0, 1]])
_c, _s = np.cos(np.radians(APPROACH_PITCH_DEG)), np.sin(np.radians(APPROACH_PITCH_DEG))
R_pick = R_front @ np.array([[_c, 0, _s], [0, 1, 0], [-_s, 0, _c]])   # 그리퍼 y 축 기준으로 숙임 → x(접근 축)가 앞-아래
AX = R_pick[:, 0]
def goal(grip_world, Rg):
    T = np.eye(4); T[:3, :3] = Rg; T[:3, 3] = grip_world - Rg @ GRIP_OFF; return T
GRID = [np.radians([0, a2, a3, 0, a5, 0]) for a2 in (20, 45, 70) for a3 in (60, 90, 120) for a5 in (-60, 0, 60)]
if M0609C:   # 일자(I자) 체결 + 25deg 하향 접근 기준 핵심 시드 (IK 지연 최소화)
    GRID = [np.radians([0, a2, a3, 0, a5, -180]) for a2 in (90, 120) for a3 in (30, 60) for a5 in (-75, -45)]
# 파지 자세 기준값: 여러 IK 해 중 이 자세에 가장 가까운 해를 고름
GRASP_REF = np.radians([0, 85, 100, 0, -50, -180]) if M0609C else None
def solve(g, Rg, seed, local, avoid_singular=False, ref=None):
    best = None
    ref = seed if ref is None else ref
    # 기준 시드(seed)에서 바로 수렴하면 나머지 그리드 탐색을 생략해 초기 렉 제거
    seeds = [seed] if local else [seed] + GRID
    for idx, s0 in enumerate(seeds):
        q, ok, e = ik(T_base, goal(g, Rg), s0)
        if ok and avoid_singular and abs(np.degrees(q[4])) < 10:
            continue
        if ok and local and np.max(np.abs(np.degrees(q - seed)[1:5])) > 85:
            continue                                   # 시작값에서 크게 벗어난 해(팔을 뒤로 넘기는 형태) 버림
        if ok:
            if best is None or np.max(np.abs(q - ref)) < np.max(np.abs(best - ref)):
                best = q
            if idx == 0:
                return best
    return best
yaw_turn = (np.arctan2(side[1], side[0]) - np.arctan2(fwd[1], fwd[0]) + np.pi) % (2 * np.pi) - np.pi
OPEN = (0.0, 0.0)
SEQ, plan_ok, ik_report = [], True, {}
for bg in builtins._bags:
    C_, D_ = bg["center"], bg["drop"]; P = {}
    n = bg["name"]
    if M0609C:
        # 대각선 25° 하향 접근: ready -> hover -> pre -> grasp (차체 간섭 회피 + 바닥 압력 활용 + 조기 접촉 시 즉시 close)
        G = C_ + AX * GRASP_DEPTH + [0, 0, GRASP_DZ]
        pre_pt = G - AX * PRE_BACK_M + [0, 0, DESCEND_FROM[1]]
        hover_pt = G - AX * 0.10 + [0, 0, DESCEND_FROM[0]]
        P["ready"] = np.radians([0, 45, 70, 0, -45, -180])
        P["grasp"] = solve(G, R_pick, GRASP_REF, False, avoid_singular=True)
        P["pre"] = solve(pre_pt, R_pick, P["grasp"], True) if P["grasp"] is not None else None
        P["hover"] = solve(hover_pt, R_pick, P["pre"], True) if P["pre"] is not None else None
        P["lift"] = solve(G + [0, 0, 0.30], R_front, P["grasp"], True) if P["grasp"] is not None else None
        ik_report[n] = {k: (np.round(np.degrees(q), 1).tolist() if q is not None else "실패") for k, q in P.items()}
        ik_report[n]["grasp_point"] = np.round(G, 3).tolist()
        carry_pt = np.array([*(G - fwd * CARRY_BACK)[:2], CARRY_Z])
        Dg = D_ + side * GRASP_DEPTH + [0, 0, GRASP_DZ + DROP_EXTRA]
        if not PICK_ONLY and P["lift"] is not None:
            # 바구니에서 봉투와 파지점의 상대 위치는 집을 때와 같음 (봉투 중심 기준 접근축 +15 mm, 아래 7 cm)
            carry_ref = np.radians([0, -16, 113, 0, -7, -180])
            P["carry"] = solve(carry_pt, R_front, carry_ref, False, ref=carry_ref)
            if P["carry"] is not None:
                sd = P["carry"].copy(); sd[0] += yaw_turn      # 들어 올린 자세에서 받침만 트레이 쪽으로 돈 자세를 시작값으로
                P["above"] = solve(Dg + [0, 0, 0.15], R_side, sd, True)
                P["drop"] = solve(Dg, R_side, P["above"], True) if P["above"] is not None else None
                P["retreat"] = solve(Dg - side * 0.25 + [0, 0, 0.15], R_side, P["drop"], True) if P["drop"] is not None else None
            ik_report[n] = {k: (np.round(np.degrees(q), 1).tolist() if q is not None else "실패") for k, q in P.items()}
            ik_report[n]["grasp_point"] = np.round(G, 3).tolist(); ik_report[n]["drop_point"] = np.round(Dg, 3).tolist()

        # 순수 시각용 IK 목표점 마커 (물리 충돌 없음: 구 = 그리퍼 파지 중심, 막대 = 접근 방향)
        _mk_root = "/World/IK_Targets"
        if st.GetPrimAtPath(_mk_root).IsValid():
            st.RemovePrim(_mk_root)
        UsdGeom.Xform.Define(st, _mk_root)
        _pts_viz = [
            ("hover", hover_pt, AX, (1.0, 0.85, 0.1)),
            ("pre", pre_pt, AX, (1.0, 0.55, 0.1)),
            ("grasp", G, AX, (1.0, 0.15, 0.15)),
            ("lift", G + [0, 0, 0.30], fwd, (0.2, 0.85, 0.3)),
        ]
        if not PICK_ONLY:
            _pts_viz += [
                ("carry", carry_pt, fwd, (0.2, 0.55, 1.0)),
                ("above", Dg + [0, 0, 0.15], side, (0.7, 0.3, 1.0)),
                ("drop", Dg, side, (0.95, 0.2, 0.85)),
                ("retreat", Dg - side * 0.25 + [0, 0, 0.15], side, (0.5, 0.8, 0.9)),
            ]
        for _k, _pos, _dir, _col in _pts_viz:
            _ok = P.get(_k) is not None
            _sp = UsdGeom.Sphere.Define(st, f"{_mk_root}/{n}_{_k}")
            _sp.CreateRadiusAttr(0.024 if _ok else 0.042)
            _sp.CreateDisplayColorAttr([Gf.Vec3f(*(_col if _ok else (0.05, 0.05, 0.05)))])
            UsdGeom.Xformable(_sp).AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in _pos]))
            _arr = UsdGeom.Cube.Define(st, f"{_mk_root}/{n}_{_k}_dir")
            _arr.CreateSizeAttr(1.0)
            _arr.CreateDisplayColorAttr([Gf.Vec3f(*(_col if _ok else (0.05, 0.05, 0.05)))])
            _axf = UsdGeom.Xformable(_arr)
            _axf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in (_pos + _dir * 0.06)]))
            _yaw = float(np.degrees(np.arctan2(_dir[1], _dir[0])))
            _axf.AddRotateZOp().Set(_yaw)
            _axf.AddScaleOp().Set(Gf.Vec3f(0.10, 0.012, 0.012))
        need = ("hover", "pre", "grasp", "lift") + (() if PICK_ONLY else ("carry", "above", "drop", "retreat"))
        if any(P.get(k) is None for k in need):
            plan_ok = False; break
        SEQ += [(f"{n}:ready", P["ready"], OPEN), (f"{n}:hover", P["hover"], OPEN), (f"{n}:to_pre", P["pre"], OPEN),
                (f"{n}:approach", P["grasp"], OPEN), (f"{n}:close", P["grasp"], SLIDE_CLOSE), (f"{n}:lift", P["lift"], SLIDE_CLOSE)]
        if PICK_ONLY:
            SEQ.append((f"{n}:hold", P["lift"], SLIDE_CLOSE))
        else:
            SEQ += [(f"{n}:carry", P["carry"], SLIDE_CLOSE), (f"{n}:above", P["above"], SLIDE_CLOSE),
                    (f"{n}:drop", P["drop"], SLIDE_CLOSE), (f"{n}:release", P["drop"], OPEN), (f"{n}:retreat", P["retreat"], OPEN),
                    (f"{n}:home", q_now.copy(), OPEN)]
        continue
    # 잡는 자세를 먼저 풀고(손목 특이자세 |joint_5|<10° 제외), 접근·들기는 그 근처 해만 → 봉투 앞에서 손목이 비틀리지 않음
    P["grasp"] = solve(C_, R_front, q_now, False, avoid_singular=True)
    P["pre"] = solve(C_ - fwd * 0.30, R_front, P["grasp"], True) if P["grasp"] is not None else None
    P["lift"] = solve(C_ + [0, 0, 0.30], R_front, P["grasp"], True) if P["grasp"] is not None else None
    P["hover"] = solve(C_ - fwd * 0.30 + [0, 0, 0.35], R_front, P["pre"], True) if P["pre"] is not None else None   # 접근 지점 위 경유 → 위에서 내려옴
    P["carry"] = solve(C_ - fwd * 0.30 + [0, 0, 0.95], R_front, P["lift"], False) if P["lift"] is not None else None
    if P["carry"] is not None:
        sd = P["carry"].copy(); sd[0] += yaw_turn     # 들어 올린 자세에서 받침만 트레이 쪽으로 돈 자세를 시작값으로
        P["above"] = solve(D_ + [0, 0, 0.15], R_side, sd, True)
        P["drop"] = solve(D_, R_side, P["above"], True) if P["above"] is not None else None
        P["retreat"] = solve(D_ - side * 0.25 + [0, 0, 0.15], R_side, P["drop"], True) if P["drop"] is not None else None
    ik_report[bg["name"]] = {k: (np.round(np.degrees(q), 1).tolist() if q is not None else "실패") for k, q in P.items()}
    if any(P.get(k) is None for k in ("hover", "pre", "grasp", "lift", "carry", "above", "drop", "retreat")):
        plan_ok = False; break
    SEQ += [(f"{n}:hover", P["hover"], OPEN), (f"{n}:to_pre", P["pre"], OPEN), (f"{n}:approach", P["grasp"], OPEN), (f"{n}:close", P["grasp"], SLIDE_CLOSE),
            (f"{n}:lift", P["lift"], SLIDE_CLOSE), (f"{n}:carry", P["carry"], SLIDE_CLOSE), (f"{n}:above", P["above"], SLIDE_CLOSE),
            (f"{n}:drop", P["drop"], SLIDE_CLOSE), (f"{n}:release", P["drop"], OPEN), (f"{n}:retreat", P["retreat"], OPEN),
            (f"{n}:home", q_now.copy(), OPEN)]       # 다음 봉투 전에 처음(세운) 자세로 → 옆 봉투 위를 낮게 휩쓸지 않게
if not PICK_ONLY:
    SEQ.append(("settle", q_now.copy(), OPEN))
print("IK:", ik_report)
bag_views = {bg["name"]: sv.create_rigid_body_view(bg["path"]) for bg in builtins._bags}
def bag_pos():
    return {k: np.round(bv.get_transforms().reshape(-1)[:3], 3).tolist() for k, bv in bag_views.items()}
def tray_kg():
    return round(float(_og.Controller.attribute("/World/tray_amr/ROS_Sensors/WeightSensor.outputs:weightKg").get()), 2)

# 접촉력 제어 (팀원 m0609_force_grasp.py 와 같은 방식): 각 핑거 ↔ 봉투 사이 힘만 읽어 약한 쪽은 더 닫고 센 쪽은 풀어 목표에 맞춤
FC = None
if FORCE_GRIP and plan_ok:
    _fa = st.GetPrimAtPath(ARM).GetAttribute("echo:targetPadForceN")
    _target = float(_fa.Get()) if _fa and _fa.Get() is not None else 85.0
    _bag = builtins._bags[0]["path"]
    _sens = [sv.create_rigid_contact_view(f"{ARM}/Tool_2FGP20/{f}", [_bag]) for f in ("FingerNegative", "FingerPositive")]
    if any(x is None or x.sensor_count != 1 or x.filter_count != 1 for x in _sens):
        raise RuntimeError("핑거 접촉력 센서 초기화 실패 (FingerNegative/Positive ↔ 봉투)")
    FC = {"target": _target, "lo": max(50.0, _target - 10.0), "hi": _target + 10.0, "cmd": np.zeros(2), "filt": np.zeros(2),
          "stable": 0, "peak": np.zeros(2), "active": False}
    print(f"접촉력 제어: 핑거당 목표 {_target:.0f} N (안정 범위 {FC['lo']:.0f}~{FC['hi']:.0f} N)")
SIGN = np.array([1.0, -1.0])     # FingerNegativeSlide + = 닫힘, FingerPositiveSlide − = 닫힘

def force_update(dt):
    meas = np.array([float(np.linalg.norm(x.get_contact_force_matrix(dt)[0, 0])) for x in _sens])
    if not np.all(np.isfinite(meas)):
        meas = np.zeros(2)
    FC["filt"] = 0.8 * FC["filt"] + 0.2 * meas
    FC["peak"] = np.maximum(FC["peak"], meas)
    FC["cmd"] = np.clip(FC["cmd"] + np.clip((FC["target"] - FC["filt"]) * FORCE_GAIN, -FORCE_STEP_MAX, FORCE_STEP_MAX), 0.0, SLIDE_MAX)
    ok = np.all((FC["filt"] >= FC["lo"]) & (FC["filt"] <= FC["hi"]))
    FC["stable"] = FC["stable"] + 1 if ok else 0
    return FC["cmd"] * SIGN

S = {"phase": "init", "done": False, "log": [], "fk_err_mm": fk_err, "plan_ok": plan_ok, "ik_report": ik_report, "t": 0.0, "variant": VARIANT}
builtins._m13_state = S
if plan_ok:
    S.update(i=0, st=0.0, q_from=q_now.copy(), s_from=np.zeros(2))

    def on_step(dt):
        if S["done"]:
            return
        S["t"] += dt; S["st"] += dt
        name, qg, sg = SEQ[S["i"]]; S["phase"] = name; kind = name.split(":")[-1]
        slow = kind in ("carry", "above", "drop")      # 봉투를 든 채 크게 움직일 때는 천천히
        slow = slow or (FC is not None and FC["active"])  # 접촉력으로 쥐고 있을 때는 천천히
        Tdur = {"close": 1.2, "release": 0.8, "settle": 2.0, "hold": HOLD_S}.get(kind, max(1.0, float(np.max(np.abs(qg - S["q_from"]))) / (0.6 if slow else VMAX)))
        if FC is not None and kind == "release" and FC["active"]:
            FC["active"] = False                       # 놓기: 접촉력 제어 끄고, 마지막 슬라이드 명령값에서부터 연다
            S["s_from"] = FC["cmd"] * SIGN
            FC["cmd"] = np.zeros(2); FC["filt"] = np.zeros(2); FC["stable"] = 0
        if FC is not None and kind == "close":
            FC["active"] = True
            Tdur = CLOSE_TIMEOUT_S if FC["stable"] < 15 else min(S["st"], CLOSE_TIMEOUT_S)   # 양쪽 힘이 15 스텝 연속 범위 안이면 다음 단계
        s = min(1.0, S["st"] / Tdur); s = s * s * (3 - 2 * s)
        tg = v.get_dof_position_targets().reshape(1, -1).copy()
        tg[0, ai] = S["q_from"] + (qg - S["q_from"]) * s
        if FC is not None and FC["active"]:
            tg[0, si] = force_update(dt)
        else:
            tg[0, si] = S["s_from"] + (np.array(sg) - S["s_from"]) * s
        v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))
        # 안전장치: 차체 기울기 5° 초과 → 현재 관절 위치로 고정하고 중단
        T_ = v.get_link_transforms().reshape(len(lnk), 7); tilt_ = float(np.degrees(np.arccos(np.clip(link_T(T_, "base_link")[2, 2], -1, 1))))
        S["max_tilt"] = max(S.get("max_tilt", 0.0), tilt_)
        if tilt_ > 5.0:
            qq_ = v.get_dof_positions().reshape(-1); tg[0, ai] = qq_[ai]; v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))
            S["log"].append({"phase": name, "ABORT": f"차체 기울기 {tilt_:.1f}° > 5°", "bags": bag_pos()})
            S["done"] = True; S["aborted"] = name
            return
        # approach 중 40% 이후 핑거 접촉이 감지되면 목표점까지 억지로 더 밀지 않고 즉시 close로 전환
        early_hit = False
        if FC is not None and kind == "approach" and s >= EARLY_CONTACT_MIN_S:
            meas_app = np.array([float(np.linalg.norm(x.get_contact_force_matrix(dt)[0, 0])) for x in _sens])
            if np.all(np.isfinite(meas_app)) and np.max(meas_app) >= EARLY_CONTACT_FORCE_N:
                S["early_hits"] = S.get("early_hits", 0) + 1
                if S["early_hits"] >= 3:
                    early_hit = True
            else:
                S["early_hits"] = 0
        else:
            S["early_hits"] = 0

        if early_hit or S["st"] >= Tdur + 0.3:
            qq = v.get_dof_positions().reshape(-1)
            S["log"].append({"phase": name, "q_err_deg": round(float(np.degrees(np.max(np.abs(qq[ai] - qg)))), 2),
                             "early_contact": early_hit,
                             "slides": np.round(qq[si], 3).tolist(), "bags": bag_pos(), "tilt_deg": round(tilt_, 2), "tray_kg": tray_kg()})
            if FC is not None and FC["active"]:
                S["log"][-1].update(pad_force_n=np.round(FC["filt"], 1).tolist(), peak_force_n=np.round(FC["peak"], 1).tolist(),
                                    force_stable=FC["stable"] >= 15, t_phase=round(S["st"], 2))
            print(f"[pick] {name} 완료: {S['log'][-1]}", flush=True)
            if early_hit and S["i"] + 1 < len(SEQ) and SEQ[S["i"] + 1][0].endswith(":close"):
                # 조기 접촉 위치에서 바로 파지하도록 close 목표 관절도 현재 위치로 맞춤
                _next_name, _, _next_sg = SEQ[S["i"] + 1]
                SEQ[S["i"] + 1] = (_next_name, qq[ai].copy(), _next_sg)
                S["q_from"] = qq[ai].copy()
            else:
                S["q_from"] = qg.copy()
            S["s_from"] = np.array(sg, float); S["i"] += 1; S["st"] = 0.0; S["early_hits"] = 0
            if S["i"] >= len(SEQ):
                S["done"] = True

    builtins._pick_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)
    print("pick started", len(SEQ), "steps")
