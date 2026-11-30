# 3단계(autoplay 가 Play 때 실행): M1013 + 2FGP20(A안) 로 차 앞 봉투 여러 개를 차례로 집어 Tray 바구니에 넣기 (20 L + 10 L) (Part 4 방식: 몸통 수평 접근 → 슬라이드 ±0.08 m → 인양)
# Lula 설정이 없어 USD 관절 정의(localPos/Rot, 축)로 직접 FK → 수치 IK(감쇠 최소자승). 실행 전 FK 를 시뮬 링크 위치와 대조
import builtins, numpy as np, omni.physx, omni.usd, omni.timeline
import omni.graph.core as _og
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
# 파지 방식 (11-28): "top" = 그리퍼를 수직으로 세워 봉투 위에서 내려와 윗부분(목 바로 아래, 폭 0.20~0.25 m)을 옆에서 쥠
#   - 옆(수평)에서 봉투 아래쪽을 잡으면 어깨를 121° 까지 숙여 위팔이 받침대(컨트롤러 박스) 앞 모서리를 6~9 mm 파고듦
#   - 수직 파지는 팔 바닥 앞 0.60 m 까지만 닿음 → spawn_bags 가 봉투를 차 중심 앞 0.58 m 에 둠
#   - 바구니(옆 0.75 m)는 수직 자세로 닿지 않음 → 우선 집어 들고 버티기까지 (PICK_ONLY)
#   - 목(폭 5 cm)은 손가락을 끝까지 오므려도(간격 10~14 cm) 못 잡음
#   "side" = 기존 수평 접근
#   "upper" = 그리퍼 수평(손가락 곡면 패드가 봉투 둘레를 가로로 감쌈), 위에서 수직으로 내려와 봉투 윗부분(바닥 위 0.28 m)을 쥠 (사용자 제안, 11-28)
GRASP_MODE = getattr(builtins, "_grasp_mode", "top") if M0609C else "side"
TOP = GRASP_MODE == "top"
UPPER = GRASP_MODE == "upper"
UPPER_CARRY_Z = 1.18                             # upper: 들고 이동 파지점 높이 (m) → 봉투 바닥 0.90 m (바구니 테두리 0.83 m)
UPPER_DROP_Z = (1.16, 0.10)                      # upper: 놓는 파지점 높이 (봉투 바닥 0.88 m), 위 경유 +0.10 m
TOP_DZ = 0.055                                   # top: 봉투 중심 대비 파지 높이 (m) → 봉투 바닥 위 0.28 m, 손가락 끝 0.225 m (20 L, upper 모드)
TOP_SKIP_HOME = True                             # top: 봉투 사이 처음 자세 복귀 생략 (복귀할 때 link_2 가 팔 바닥 충돌체에 걸려 다음 봉투가 꼬임, 11-28)
TOP_SIDE_LIFT_Z = 0.70                           # top: 옆·뒤 봉투 들어 올리는 파지점 높이 (m)
TOP_MIN_GRIP_Z = 0.0                             # top: 파지점 최저 높이 (m). 0 = 제한 없음 (11-28 팔 0.722 m 때 0.29 → 받침대 낮춘 뒤 해제)
TOP_GRIP_FRAC = 0.50                             # top: 파지 높이 = 봉투 높이 비율. 0.62 → 0.50 (11-28 팔 0.55 m 로 낮춘 뒤 사용자 요청 '더 내려서'). 전 설명: 62 % (20 L 0.45 m → 0.28 m 로 위 TOP_DZ 와 같음, 10 L·5 L 은 비율로)
# top 바구니 적재 (11-28 오프라인 IK): 수직으로 들어 올림 → 그리퍼를 수평(앞)으로 돌려 봉투를 눕힌 채 몸쪽으로
#   → 받침만 돌려 바구니 위 → 눕힌 채 내려놓기 → 손을 위로 빼기 (그리퍼 수직 자세로는 옆 0.75 m 바구니에 안 닿음)
TOP_CARRY = (0.45, 1.00)                         # 들고 이동: 팔 바닥 앞 0.45 m, 파지점 높이 1.00 m (그리퍼 수평)
TOP_CARRY_REF = [-2, -31, 129, 0, 81, -182]      # 오프라인 IK 해 (deg)
TOP_V_SEARCH = False                             # True = 수직 담기 자리를 후보 여러 개로 찾기 (계산이 무거워 Isaac 이 멈춤, 11-28) → 끔
TOP_ROTATE = True                                # False = 그리퍼를 수직 그대로 두고 담기 (사용자 지시 11-28: 돌리지 말고 시도). True = 수평으로 돌려 눕혀 담기
TOP_V_CARRY = [(0.45, 1.15), (0.45, 1.05), (0.50, 0.95), (0.55, 0.85)]   # 수직 들고 이동 후보 (팔 바닥 앞 m, 파지점 높이 m) → 앞에서부터 풀리는 것
TOP_V_DROP_Z = 1.15                              # 수직 놓기 파지점 높이 (봉투 바닥 ≈ 0.87 m, 바구니 테두리 0.83 m)
TOP_V_DROP_SIDE = [0.75, 0.70, 0.65, 0.60, 0.55] # 수직 놓기 옆 거리 후보 (팔 바닥에서 바구니 쪽 m, 바구니 중심 0.75 / 가까운 벽 0.51)
TOP_DROP = (0.66, 1.00, 0.15)                    # 놓기: 팔 바닥에서 바구니 쪽 0.66 m, 파지점 높이 1.00 m (봉투 바닥 0.87 m), 위 경유 +0.15 m
TOP_PAD_FORCE_N = 185.0                          # top: 손가락당 목표 접촉력 (N). 150 → 185 (11-28 사용자 요청, 안정 범위 175~195 N, 손가락 모터 최대 200 N 이내)
TOP_DESCEND = (0.22, 0.10)                       # top: 파지점 위 경유 높이 (m). 0.22 → 손가락 끝이 봉투 윗면 위 4 cm
APPROACH_PITCH_DEG = 0.0                         # 접근 시 그리퍼 숙임 (아래로 +). 0 = 수평
GRASP_DZ = -0.07 if M0609C else 0.0              # 봉투 중심 대비 파지 높이 (m)
GRASP_DEPTH = 0.015 if M0609C else 0.0           # 접근 방향으로 더 밀어 넣기 (m)
PRE_DIST = 0.30                                  # m1013a: 접근 시작점 = 파지점에서 전방 축 뒤로 (m)
DESCEND_FROM = (0.45, 0.10)                      # m0609c: 파지점 위 경유 높이 (m). 0.45 → 손가락 아래끝이 봉투 윗면(0.46 m) 위 7 cm
PICK_ONLY = False                               # True = 집어 들고 HOLD_S 버티기까지만 (트레이 적재 안 함)
HOLD_S = 5.0                                     # PICK_ONLY: 들어 올린 뒤 버티는 시간 (s)
# m0609c 운반 경로 (오프라인 IK 로 전부 도달 확인, WORKLOG 21번)
CARRY_BACK = 0.15                                # 들고 이동: 파지점에서 몸쪽으로 (m) → 팔 토크 줄임
CARRY_Z = 1.15                                   # 들고 이동 파지점 높이 (m) → 봉투 바닥 ≈ 0.95 m (바구니 테두리 0.83 m 위 12 cm)
DROP_EXTRA = 0.05                                # spawn_bags 의 '테두리 위 5 cm' 에 더 올림 (m) → 인양 때 4 cm 미끄러짐 감안
FORCE_GRIP = M0609C                              # 접촉력 제어 닫기 (팀원 방식)
FORCE_GAIN = 1e-5                                # m/N, 한 물리 스텝당 닫힘 보정 (팀원 값)
FORCE_STEP_MAX = 0.00035                         # m, 한 스텝 최대 보정 (120 Hz → 최대 4.2 cm/s)
SLIDE_MAX = 0.12 if TOP else 0.085  # top: 5 L 윗부분(폭 ≈ 0.13 m)까지 닫히게 0.12 (관절 한계 0.13).                                # m, 접촉력 제어 시 최대 닫힘 (팀원 값)
CLOSE_TIMEOUT_S = 4.0
ARMJ = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
CHAIN = ["Model/base_link", "Model/link_1", "Model/link_2", "Model/link_3", "Model/link_4", "Model/link_5", "Model/link_6",
         "Model/tool0", "Tool_2FGP20/Housing"]
GRIP_OFF = np.array([0.295 if M0609C else 0.28, 0.0, 0.0])   # Housing 기준 파지 중심 (패드 x 0.13~0.35 의 중앙쯤)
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
_c, _s = np.cos(np.radians(APPROACH_PITCH_DEG)), np.sin(np.radians(APPROACH_PITCH_DEG))
R_pick = R_front @ np.array([[_c, 0, _s], [0, 1, 0], [-_s, 0, _c]])   # 그리퍼 y 축 기준으로 숙임 → x(접근 축)가 앞-아래
AX = R_pick[:, 0]
def goal(grip_world, Rg):
    T = np.eye(4); T[:3, :3] = Rg; T[:3, 3] = grip_world - Rg @ GRIP_OFF; return T
GRID = [np.radians([0, a2, a3, 0, a5, 0]) for a2 in (20, 45, 70) for a3 in (60, 90, 120) for a5 in (-60, 0, 60)]
# joint_6 은 −180° 쪽 해를 씀 (+180° 와 그리퍼 방향 같음, 가동범위 ±360°).
#  0° → +180° 로 돌리면 joint_6 15~165° 구간에서 그리퍼 몸체 옆면이 link_5 충돌체에 최대 29 mm 겹쳐 손목이 꼬임
#  (11-28 접촉 기록: link_5↔Housing 충격 → joint_4 −368°). 0° → −180° 는 겹침 0 인 구간(180~360° 와 같은 쪽)만 지남
J6_REF_DEG = -180.0
if M0609C:   # 오프라인 IK 로 찾은 M0609 수평 파지 자세 근처 (joint_2 ≈ 121°, joint_3 ≈ 35°, joint_5 ≈ 24°, joint_6 ≈ −180°, 손목이 아래로 섬)
    GRID = [np.radians([0, a2, a3, 0, a5, J6_REF_DEG]) for a2 in (110, 120, 130) for a3 in (10, 25, 40) for a5 in (15, 30, 45)] + GRID
# 파지 자세 기준값: 여러 IK 해 중 이 자세에 가장 가까운 해를 고름
#  (전에는 '현재 자세(Stop 직후 ≈ 0)'에 가장 가까운 해 → Stop 마다 다른 해가 뽑혀 손목 뒤집힌 해가 나오면 hover 계획 실패, 11-28)
GRASP_REF = np.radians([0, 121, 35, 0, 24, J6_REF_DEG]) if M0609C else None
R_top = np.column_stack([[0, 0, -1.0], np.cross(fwd, [0, 0, -1.0]), fwd])   # Housing x = 아래, z = 차 전방, 손가락은 좌우로 닫힘
if TOP:   # 오프라인 IK (봉투 0.58 m 앞, 파지 높이 0.29 m): joint_2 95°, joint_3 29°, joint_5 146°, joint_6 −181°
    GRASP_REF = np.radians([0, 95, 29, 0, 146, J6_REF_DEG])
    GRID = [np.radians([0, a2, a3, 0, a5, J6_REF_DEG]) for a2 in (80, 95, 110) for a3 in (15, 30, 45) for a5 in (130, 145, 160)] + GRID
def solve(g, Rg, seed, local, avoid_singular=False, ref=None):
    best = None
    ref = seed if ref is None else ref
    for s0 in ([seed] if local else [seed] + GRID):
        q, ok, e = ik(T_base, goal(g, Rg), s0)
        if ok and avoid_singular and abs(np.degrees(q[4])) < 10:
            continue
        if ok and local and np.max(np.abs(np.degrees(q - seed)[1:5])) > 60:
            continue                                   # 시작값에서 크게 벗어난 해(팔을 뒤로 넘기는 형태) 버림
        if ok and (best is None or np.max(np.abs(q - ref)) < np.max(np.abs(best - ref))):
            best = q
    return best
yaw_turn = (np.arctan2(side[1], side[0]) - np.arctan2(fwd[1], fwd[0]) + np.pi) % (2 * np.pi) - np.pi
OPEN = (0.0, 0.0)
SEQ, plan_ok, ik_report = [], True, {}
for bg in builtins._bags:
    C_, D_ = bg["center"], bg["drop"]; P = {}
    n = bg["name"]
    if M0609C:   # (PICK_ONLY 여부와 상관없이 M0609 수직 하강 방식. 전에 if PICK_ONLY 로 묶어 둬서 적재 모드에서 M1013 경로로 빠짐, 11-28)
        # 파지점 위 0.45 m → 0.10 m → 파지점 (수직 하강, 자세 수평 유지) → 수직 인양 → (버티기 또는 트레이 적재)
        Rg_, G = (R_top, np.array([C_[0], C_[1], max(0.01 + TOP_GRIP_FRAC * 2 * (C_[2] - 0.01), TOP_MIN_GRIP_Z)])) if TOP else (R_pick, C_ + AX * GRASP_DEPTH + [0, 0, TOP_DZ if UPPER else GRASP_DZ])
        side_bag = False
        if TOP:   # 차 둘레 봉투 (앞/옆/뒤, 11-28): 그리퍼 z 축 = 팔 바닥 → 봉투 방향 → 손가락은 그 방향에 수직으로 닫힘
            #  (옆 봉투에서 손가락이 차 좌우로 벌어지면 차체에 닿으므로, 옆 봉투는 앞뒤로 닫히게)
            d_ = (G - T_base[:3, 3]) * np.array([1, 1, 0]); d_ /= np.linalg.norm(d_)
            Rg_ = np.column_stack([[0, 0, -1.0], np.cross(d_, [0, 0, -1.0]), d_])
            side_bag = float(d_ @ fwd) < 0.85       # 정면에서 30° 넘게 벗어난 봉투
        DF = TOP_DESCEND if TOP else DESCEND_FROM
        ref_ = GRASP_REF
        if TOP:   # 옆에 놓인 봉투: 시작값의 joint_1 을 봉투 방향으로 돌려 둠 (시작값이 모두 joint_1 = 0 이라 옆 0.30 m 봉투에서 IK 가 못 풀림, 11-28)
            v_ = G - T_base[:3, 3]; lf_ = np.cross([0, 0, 1.0], fwd)
            ref_ = GRASP_REF.copy(); ref_[0] = np.arctan2(float(v_ @ lf_), float(v_ @ fwd))
        P["grasp"] = solve(G, Rg_, ref_, False, avoid_singular=True)
        P["pre"] = solve(G + [0, 0, DF[1]], Rg_, P["grasp"], True) if P["grasp"] is not None else None
        P["hover"] = solve(G + [0, 0, DF[0]], Rg_, P["pre"], True) if P["pre"] is not None else None
        # 옆·뒤 봉투는 차 위를 돌아 앞으로 옮기므로 더 높이 듦 (0.80 m 는 IK 실패 → 0.70 m, 시작값 근처 제한 없이 풂, 11-28)
        #  계산 가볍게 (11-28: 시작값 81 개 전역 풀이가 Isaac 화면을 멈춤) → 잡는 자세 근처 풀이만, 높은 데서부터 낮춰 가며 시도
        P["lift"] = None
        if P["grasp"] is not None:
            for lz_ in ((TOP_SIDE_LIFT_Z, 0.60) if side_bag else ()) + (G[2] + 0.30,):
                P["lift"] = solve(np.array([G[0], G[1], max(lz_, G[2] + 0.30)]), Rg_, P["grasp"], True)
                if P["lift"] is not None: break
        ik_report[n] = {k: (np.round(np.degrees(q), 1).tolist() if q is not None else "실패") for k, q in P.items()}
        ik_report[n]["grasp_point"] = np.round(G, 3).tolist()
        if TOP and TOP_V_SEARCH and not PICK_ONLY and P["lift"] is not None:
            base_ = T_base[:3, 3]
            R_top_side = np.column_stack([[0, 0, -1.0], np.cross(side, [0, 0, -1.0]), side])   # 수직 그대로, 몸통만 바구니 쪽
            for cf_, cz_ in TOP_V_CARRY:
                cg = base_ + fwd * cf_; cg[2] = cz_
                P["carry"] = solve(cg, R_top, P["lift"], False)
                if P["carry"] is not None: break
            Dg = None
            if P["carry"] is not None:
                sd = P["carry"].copy(); sd[0] += yaw_turn
                for sl_ in TOP_V_DROP_SIDE:
                    Dg = D_ + side * (sl_ - float((D_ - base_) @ side)); Dg[2] = TOP_V_DROP_Z
                    P["above"] = solve(Dg + [0, 0, 0.10], R_top_side, sd, False)
                    P["drop"] = solve(Dg, R_top_side, P["above"], True) if P["above"] is not None else None
                    if P["drop"] is not None: break
                P["retreat"] = solve(Dg + [0, 0, 0.15], R_top_side, P["drop"], True) if P["drop"] is not None else None
            ik_report[n] = {k: (np.round(np.degrees(q), 1).tolist() if q is not None else "실패") for k, q in P.items()}
            ik_report[n]["grasp_point"] = np.round(G, 3).tolist(); ik_report[n]["drop_point"] = None if Dg is None else np.round(Dg, 3).tolist()
            ik_report[n]["carry_point"] = np.round(cg, 3).tolist()
        elif TOP and not PICK_ONLY and P["lift"] is not None:
            base_ = T_base[:3, 3]
            cg = base_ + fwd * TOP_CARRY[0]; cg[2] = TOP_CARRY[1]
            # TOP_ROTATE False: 같은 이동·놓기 지점을 그리퍼 수직 그대로 (돌리지 않음)
            R_c = R_front if TOP_ROTATE else R_top
            R_d = R_side if TOP_ROTATE else np.column_stack([[0, 0, -1.0], np.cross(side, [0, 0, -1.0]), side])
            P["carry"] = solve(cg, R_c, np.radians(TOP_CARRY_REF) if TOP_ROTATE else P["lift"], False)
            if P["carry"] is not None:
                sd = P["carry"].copy(); sd[0] += yaw_turn
                # 바구니 안 앞뒤 자리가 팔에서 멀어 안 닿으면 바구니 중심 쪽으로 당김 (원래 → 60 % → 중심, 가벼운 풀이 3 번까지, 11-28)
                off_ = float((D_ - base_) @ fwd)
                for k_ in (1.0, 0.6, 0.0):
                    Dk = D_ - fwd * off_ * (1 - k_)
                    Dg = Dk + side * (TOP_DROP[0] - float((Dk - base_) @ side)); Dg[2] = TOP_DROP[1]
                    P["above"] = solve(Dg + [0, 0, TOP_DROP[2]], R_d, sd, True)
                    P["drop"] = solve(Dg, R_d, P["above"], True) if P["above"] is not None else None
                    if P["drop"] is not None: break
                P["retreat"] = solve(Dg + [0, 0, 0.15], R_d, P["drop"], True) if P["drop"] is not None else None
            else:
                Dg = D_
            ik_report[n] = {k: (np.round(np.degrees(q), 1).tolist() if q is not None else "실패") for k, q in P.items()}
            ik_report[n]["grasp_point"] = np.round(G, 3).tolist(); ik_report[n]["drop_point"] = np.round(Dg, 3).tolist()
        elif not PICK_ONLY and P["lift"] is not None:
            # 바구니에서 봉투와 파지점의 상대 위치는 집을 때와 같음 (봉투 중심 기준 접근축 +15 mm, 아래 7 cm)
            Dg = D_ + side * GRASP_DEPTH + [0, 0, GRASP_DZ + DROP_EXTRA]
            if UPPER: Dg[2] = UPPER_DROP_Z[0]
            P["carry"] = solve(np.array([*(G - fwd * CARRY_BACK)[:2], UPPER_CARRY_Z if UPPER else CARRY_Z]), R_front, P["lift"], False)
            if P["carry"] is not None:
                sd = P["carry"].copy(); sd[0] += yaw_turn      # 들어 올린 자세에서 받침만 트레이 쪽으로 돈 자세를 시작값으로
                P["above"] = solve(Dg + [0, 0, UPPER_DROP_Z[1] if UPPER else 0.15], R_side, sd, True)
                P["drop"] = solve(Dg, R_side, P["above"], True) if P["above"] is not None else None
                P["retreat"] = solve(Dg - side * 0.25 + [0, 0, 0.15], R_side, P["drop"], True) if P["drop"] is not None else None
            ik_report[n] = {k: (np.round(np.degrees(q), 1).tolist() if q is not None else "실패") for k, q in P.items()}
            ik_report[n]["grasp_point"] = np.round(G, 3).tolist(); ik_report[n]["drop_point"] = np.round(Dg, 3).tolist()
        need = ("hover", "pre", "grasp", "lift") + (() if PICK_ONLY else ("carry", "above", "drop", "retreat"))
        if any(P.get(k) is None for k in need):
            plan_ok = False; break
        SEQ += [(f"{n}:hover", P["hover"], OPEN), (f"{n}:to_pre", P["pre"], OPEN), (f"{n}:approach", P["grasp"], OPEN),
                (f"{n}:close", P["grasp"], SLIDE_CLOSE), (f"{n}:lift", P["lift"], SLIDE_CLOSE)]
        if PICK_ONLY:
            SEQ.append((f"{n}:hold", P["lift"], SLIDE_CLOSE))
        else:
            SEQ += [(f"{n}:carry", P["carry"], SLIDE_CLOSE), (f"{n}:above", P["above"], SLIDE_CLOSE),
                    (f"{n}:drop", P["drop"], SLIDE_CLOSE), (f"{n}:release", P["drop"], OPEN), (f"{n}:retreat", P["retreat"], OPEN)]
            if not (TOP and TOP_SKIP_HOME):   # B안 (11-28): 봉투 사이 처음 자세 복귀 생략 → 손 뺀 뒤 바로 다음 봉투 위로 (마지막은 settle 이 처음 자세로)
                SEQ.append((f"{n}:home", q_now.copy(), OPEN))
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
    if TOP or UPPER:   # 위쪽 파지: 85 N 에서 인양 때 6 cm 미끄러짐 (11-28) → 150 N (2FGP20 실제 최대 약 400 N 양쪽 합, 손가락 모터 최대 200 N 이내)
        _target = TOP_PAD_FORCE_N
    _bagp = [b["path"] for b in builtins._bags]      # 봉투 여러 개 → 핑거 ↔ 각 봉투 힘을 합쳐 씀 (쥔 봉투만 힘이 생김)
    _sens = [sv.create_rigid_contact_view(f"{ARM}/Tool_2FGP20/{f}", _bagp) for f in ("FingerNegative", "FingerPositive")]
    if any(x is None or x.sensor_count != 1 or x.filter_count != len(_bagp) for x in _sens):
        raise RuntimeError("핑거 접촉력 센서 초기화 실패 (FingerNegative/Positive ↔ 봉투)")
    FC = {"target": _target, "lo": max(50.0, _target - 10.0), "hi": _target + 10.0, "cmd": np.zeros(2), "filt": np.zeros(2),
          "stable": 0, "peak": np.zeros(2), "active": False}
    print(f"접촉력 제어: 핑거당 목표 {_target:.0f} N (안정 범위 {FC['lo']:.0f}~{FC['hi']:.0f} N)")
SIGN = np.array([1.0, -1.0])     # FingerNegativeSlide + = 닫힘, FingerPositiveSlide − = 닫힘

def force_update(dt):
    meas = np.array([float(np.linalg.norm(x.get_contact_force_matrix(dt)[0].sum(axis=0))) for x in _sens])
    if not np.all(np.isfinite(meas)):
        meas = np.zeros(2)
    FC["filt"] = 0.8 * FC["filt"] + 0.2 * meas
    FC["peak"] = np.maximum(FC["peak"], meas)
    FC["cmd"] = np.clip(FC["cmd"] + np.clip((FC["target"] - FC["filt"]) * FORCE_GAIN, -FORCE_STEP_MAX, FORCE_STEP_MAX), 0.0, SLIDE_MAX)
    ok = np.all((FC["filt"] >= FC["lo"]) & (FC["filt"] <= FC["hi"]))
    FC["stable"] = FC["stable"] + 1 if ok else 0
    return FC["cmd"] * SIGN

S = {"phase": "init", "done": False, "log": [], "fk_err_mm": fk_err, "plan_ok": plan_ok, "t": 0.0, "variant": VARIANT, "grasp_mode": GRASP_MODE, "ik": ik_report}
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
        if S["st"] >= Tdur + 0.3:
            qq = v.get_dof_positions().reshape(-1)
            S["log"].append({"phase": name, "q_err_deg": round(float(np.degrees(np.max(np.abs(qq[ai] - qg)))), 2),
                             "slides": np.round(qq[si], 3).tolist(), "bags": bag_pos(), "tilt_deg": round(tilt_, 2), "tray_kg": tray_kg()})
            if FC is not None and FC["active"]:
                S["log"][-1].update(pad_force_n=np.round(FC["filt"], 1).tolist(), peak_force_n=np.round(FC["peak"], 1).tolist(),
                                    force_stable=FC["stable"] >= 15, t_phase=round(S["st"], 2))
            print(f"[pick] {name} 완료: {S['log'][-1]}", flush=True)
            S["q_from"], S["s_from"] = qg.copy(), np.array(sg, float); S["i"] += 1; S["st"] = 0.0
            if S["i"] >= len(SEQ):
                S["done"] = True

    builtins._pick_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)
    print("pick started", len(SEQ), "steps")
