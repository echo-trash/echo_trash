# 3단계(autoplay 가 Play 때 실행): M1013 + 2FGP20(A안) 로 차 앞 봉투 여러 개를 차례로 집어 Tray 바구니에 넣기 (20 L + 10 L) (Part 4 방식: 몸통 수평 접근 → 슬라이드 ±0.08 m → 인양)
# Lula 설정이 없어 USD 관절 정의(localPos/Rot, 축)로 직접 FK → 수치 IK(감쇠 최소자승). 실행 전 FK 를 시뮬 링크 위치와 대조
import builtins, numpy as np, omni.physx, omni.usd, omni.timeline
import omni.graph.core as _og
from pxr import Usd, UsdGeom, UsdPhysics, Gf
from isaacsim.core.simulation_manager import SimulationManager

ARM = "/World/arm_amr/m1013_2fgp20"
ARMJ = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
CHAIN = ["Model/base_link", "Model/link_1", "Model/link_2", "Model/link_3", "Model/link_4", "Model/link_5", "Model/link_6",
         "Model/tool0", "Tool_2FGP20/Housing"]
GRIP_OFF = np.array([0.28, 0.0, 0.0])         # Housing 기준 파지 중심 (패드 x 0.11~0.37 의 중앙쯤)
SLIDE_CLOSE = (0.12, -0.12)   # 20 L(폭 0.27)·10 L(폭 0.21) 공용: 닿는 곳에서 멈추고 최대 200 N 으로 쥠
VMAX = 1.0                                    # 관절 보간 최대 속도 rad/s (빈손)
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

def ik(T_base, T_goal, q0, iters=300):
    q = q0.copy()
    def err(q):
        T = fk(T_base, q)[-1]
        ep = T_goal[:3, 3] - T[:3, 3]
        Re = T_goal[:3, :3] @ T[:3, :3].T
        from scipy.spatial.transform import Rotation as _Rot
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
def goal(grip_world, Rg):
    T = np.eye(4); T[:3, :3] = Rg; T[:3, 3] = grip_world - Rg @ GRIP_OFF; return T
GRID = [np.radians([0, a2, a3, 0, a5, 0]) for a2 in (20, 45, 70) for a3 in (60, 90, 120) for a5 in (-60, 0, 60)]
def solve(g, Rg, seed, local, avoid_singular=False):
    best = None
    for s0 in ([seed] if local else [seed] + GRID):
        q, ok, e = ik(T_base, goal(g, Rg), s0)
        if ok and avoid_singular and abs(np.degrees(q[4])) < 10:
            continue
        if ok and local and np.max(np.abs(np.degrees(q - seed)[1:5])) > 60:
            continue                                   # 시작값에서 크게 벗어난 해(팔을 뒤로 넘기는 형태) 버림
        if ok and (best is None or np.max(np.abs(q - seed)) < np.max(np.abs(best - seed))):
            best = q
    return best
yaw_turn = (np.arctan2(side[1], side[0]) - np.arctan2(fwd[1], fwd[0]) + np.pi) % (2 * np.pi) - np.pi
OPEN = (0.0, 0.0)
SEQ, plan_ok, ik_report = [], True, {}
for bg in builtins._bags:
    C_, D_ = bg["center"], bg["drop"]; P = {}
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
    n = bg["name"]
    SEQ += [(f"{n}:hover", P["hover"], OPEN), (f"{n}:to_pre", P["pre"], OPEN), (f"{n}:approach", P["grasp"], OPEN), (f"{n}:close", P["grasp"], SLIDE_CLOSE),
            (f"{n}:lift", P["lift"], SLIDE_CLOSE), (f"{n}:carry", P["carry"], SLIDE_CLOSE), (f"{n}:above", P["above"], SLIDE_CLOSE),
            (f"{n}:drop", P["drop"], SLIDE_CLOSE), (f"{n}:release", P["drop"], OPEN), (f"{n}:retreat", P["retreat"], OPEN),
            (f"{n}:home", q_now.copy(), OPEN)]       # 다음 봉투 전에 처음(세운) 자세로 → 옆 봉투 위를 낮게 휩쓸지 않게
SEQ.append(("settle", q_now.copy(), OPEN))
print("IK:", ik_report)
bag_views = {bg["name"]: sv.create_rigid_body_view(bg["path"]) for bg in builtins._bags}
def bag_pos():
    return {k: np.round(bv.get_transforms().reshape(-1)[:3], 3).tolist() for k, bv in bag_views.items()}
def tray_kg():
    return round(float(_og.Controller.attribute("/World/tray_amr/ROS_Sensors/WeightSensor.outputs:weightKg").get()), 2)

S = {"phase": "init", "done": False, "log": [], "fk_err_mm": fk_err, "plan_ok": plan_ok, "t": 0.0}
builtins._m13_state = S
if plan_ok:
    S.update(i=0, st=0.0, q_from=q_now.copy(), s_from=np.zeros(2))

    def on_step(dt):
        if S["done"]:
            return
        S["t"] += dt; S["st"] += dt
        name, qg, sg = SEQ[S["i"]]; S["phase"] = name; kind = name.split(":")[-1]
        slow = kind in ("carry", "above", "drop")      # 봉투를 든 채 크게 움직일 때는 천천히
        Tdur = {"close": 1.2, "release": 0.8, "settle": 2.0}.get(kind, max(1.0, float(np.max(np.abs(qg - S["q_from"]))) / (0.6 if slow else VMAX)))
        s = min(1.0, S["st"] / Tdur); s = s * s * (3 - 2 * s)
        tg = v.get_dof_position_targets().reshape(1, -1).copy()
        tg[0, ai] = S["q_from"] + (qg - S["q_from"]) * s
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
        if S["st"] >= Tdur + 0.3:
            qq = v.get_dof_positions().reshape(-1)
            S["log"].append({"phase": name, "q_err_deg": round(float(np.degrees(np.max(np.abs(qq[ai] - qg)))), 2),
                             "slides": np.round(qq[si], 3).tolist(), "bags": bag_pos(), "tilt_deg": round(tilt_, 2), "tray_kg": tray_kg()})
            S["q_from"], S["s_from"] = qg.copy(), np.array(sg, float); S["i"] += 1; S["st"] = 0.0
            if S["i"] >= len(SEQ):
                S["done"] = True

    builtins._pick_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)
    print("pick started", len(SEQ), "steps")
