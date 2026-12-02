"""파지 안전 감시 (Isaac 안에서 실행, 12-01 jhk) — 점군 파지(pc_pick) 동안 팔이 벽·문을 누르거나 차체가 끌리면 즉시 팔을 멈춤.

왜 필요한가 (WORKLOG 56번):
  12-01 시험에서 문 3 파지 중 팔(그리퍼 몸통·손목 카메라 쪽)이 벽을 계속 눌러 Arm 차체가 28° 돌아감 → 2·3차 시도도 틀어진 위치로 실패.
  - 팀원 pc_pick 은 '미리 피하기(계획)' 만 있고, 실행 중 팔이 무언가를 누르는지 보는 장치가 없음
    (closed_loop_grasp 의 하우징 접촉 감시는 pc_pick 이 쓰는 Arm.goto 경로에선 호출 안 됨 + Housing 에 접촉 보고 속성이 없어 항상 0 N)
  - 우리 예전 파지(pick_place_bags)는 '차체가 밀렸는지' 로만 판단 → 이미 세게 민 뒤에야 앎
  → 원인 쪽(팔 자체 접촉)을 바로 봄: 팔·그리퍼 링크가 '봉투·자기 몸이 아닌 것' 에 FORCE_LIMIT_N 넘게 닿으면 그 자리에 정지.
    차체 끌림(BASE_DRAG_*)은 보조 감시 (접촉 보고가 빠진 경우 대비).

동작:
  _pg_arm()     : 감시 시작 (차체 처음 자세 기록, PhysX 접촉 보고 + 물리 스텝 구독). 어댑터가 pc_pick 실행 직전에 부름.
  트립(trip)    : 접촉/끌림 감지 → builtins._clg(팀원 팔 제어 캐시)의 목표를 '지금 실제 각도' 로 고정, 속도 0, 그리퍼 열기.
                  pc_pick 이 새 목표를 보내도 매 스텝 다시 덮어씀 (어댑터가 곧 pc_pick 을 끝냄).
  _pg_release() : 고정 풀기 (어댑터가 직접 팔을 빼고 접을 때). 감시 기록은 계속.
  _pg_disarm()  : 구독 해제.
  상태          : builtins._pick_guard (dict) — tripped, reason, link, other, force_n, point, base0, drift, q_safe ...

전제: setup_scene.py 가 Play 전에 팔·그리퍼 강체에 PhysxContactReportAPI 를 붙여 둠 (Play 중에 붙이면 반영 안 될 수 있음).
⚠ 단위: 거리 m, 각도 rad (변수명 _deg 는 도).
"""
import builtins
import math
import time

import numpy as np
import omni.physx
import omni.usd
from pxr import PhysicsSchemaTools, UsdGeom

ARM_ROOT = "/World/arm_amr"
ARM_PRIM = getattr(builtins, "_arm_prim", None) or "/World/arm_amr/m0609_2fgp20"   # 팔·그리퍼 (차체 제외)
BASE_LINK = ARM_ROOT + "/base_link"
IGNORE_OTHER = (ARM_PRIM, "/World/test_bags", "/World/trash_bag")   # 팔 링크끼리·봉투는 닿아도 정상
# 12-01: 예전엔 ARM_ROOT 전체를 무시 → 팔이 자기 AMR 차체·받침대(base_link, arm_mount_link)·바퀴를 쳐도 몰랐음 (사용자 지적).
#   Arm AMR 은 자기 충돌이 켜져 있어(selfCollision True) 실제로 부딪힘 → 이제 '팔 ↔ 자기 차체' 도 정지 대상.
#   단 장착판에 원래 붙어 있는 팔 아래쪽 링크(base_link, base, link_1)는 제외
LINK_SKIP = tuple(ARM_PRIM + s for s in ("/Model/base_link", "/Model/base", "/Model/link_1"))
FORCE_LIMIT_N = 25.0            # 이 힘 넘게 닿으면 정지 (봉투 무게 2.5 kg ≈ 25 N 수준, 벽을 '누르는' 것만 잡게)
BASE_DRAG_M = 0.04              # 차체가 처음보다 이만큼 밀리면 정지 (보조 감시. 예전 jhk 끌림 감시 5 cm / 5°)
BASE_DRAG_DEG = 5.0             #   12-01: 2 cm / 2° 는 접촉 0 N 인데 팔 움직임 반동(0.6 cm / 2.0°)으로 오판 → 올림
SAMPLE_S = 0.1                  # 차체·관절 기록 주기
SAFE_HIST_N = 20                # 트립 직전 '안전했던 관절각' 기록 개수 (2 s)
SAFE_BACK_S = 0.8               # 트립 이 시간 전 관절각을 '빼낼 자세' 로


def _base_pose():
    M = UsdGeom.XformCache().GetLocalToWorldTransform(omni.usd.get_context().get_stage().GetPrimAtPath(BASE_LINK))
    t = M.ExtractTranslation()
    return [float(t[0]), float(t[1]), float(math.atan2(M[0][1], M[0][0]))]   # USD 행벡터: 1행 = x 축 방향


def _arm_q():
    c = getattr(builtins, "_clg", None)
    if not c or c.get("v") is None or c.get("ai") is None:
        return None
    return c["v"].get_dof_positions().reshape(-1)[c["ai"]].astype(float)


def _freeze():
    """팀원 팔 제어 캐시(_clg)의 목표를 고정 각도로 덮어씀 (그 물리 스텝 콜백이 이 값을 따라감)."""
    G = builtins._pick_guard
    c = getattr(builtins, "_clg", None)
    if not c or G.get("q_freeze") is None:
        return
    q = np.array(G["q_freeze"], dtype=float)
    c["q_target"] = q.copy()
    c["q_cmd"] = q.copy()
    c["arm_vmax"] = 0.0
    c["grip_slide_target"] = 0.0      # 그리퍼 열기 (걸린 채로 빼면 차체를 끌고 감 — 예전 jhk 와 같은 순서)


def _trip(reason, **kw):
    G = builtins._pick_guard
    if G.get("tripped"):
        return
    q = _arm_q()
    G.update(tripped=True, reason=reason, t_trip=time.time(), q_freeze=None if q is None else q.tolist(), **kw)
    # 빼낼 자세 = 트립 SAFE_BACK_S 전 기록 (접촉 직전, 들어온 경로 위)
    hist = G.get("q_hist") or []
    back = [h for h in hist if h[0] <= G["t_trip"] - SAFE_BACK_S]
    G["q_safe"] = (back[-1][1] if back else (hist[0][1] if hist else G["q_freeze"]))
    _freeze()
    print(f"[pick_guard] 정지: {reason} {kw}", flush=True)


def _on_contact(headers, data):
    G = getattr(builtins, "_pick_guard", None)
    if not G or not G.get("armed") or G.get("tripped"):
        return
    dt = G.get("dt", 1.0 / 120.0)
    for h in headers:
        a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
        a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        if a0.startswith(ARM_PRIM) and not a0.startswith(LINK_SKIP):
            link, other = a0, a1
        elif a1.startswith(ARM_PRIM) and not a1.startswith(LINK_SKIP):
            link, other = a1, a0
        else:
            continue
        G["n_arm_pairs"] = G.get("n_arm_pairs", 0) + 1      # 진단: 팔이 닿은 접촉 쌍 수 (봉투 포함) — 0 이면 접촉 보고 자체가 안 들어옴
        if other.startswith(IGNORE_OTHER):
            continue
        imp = np.zeros(3); pts = []
        for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
            d = data[i]
            imp += np.array([d.impulse[0], d.impulse[1], d.impulse[2]])
            pts.append([d.position[0], d.position[1], d.position[2]])
        f = float(np.linalg.norm(imp)) / dt
        if f > G.get("f_max", 0.0):
            G["f_max"], G["f_max_pair"] = f, (link, other)
        if f >= FORCE_LIMIT_N:
            p = np.mean(pts, axis=0).tolist() if pts else None
            _trip("arm_contact", link=link, other=other, force_n=round(f, 1), point=p)
            return


def _on_step(dt):
    G = getattr(builtins, "_pick_guard", None)
    if not G or not G.get("armed"):
        return
    G["dt"] = float(dt) if dt > 1e-6 else G.get("dt", 1.0 / 120.0)
    if G.get("tripped"):
        if G.get("hold", True):
            _freeze()
        return
    now = time.time()
    if now - G.get("t_sample", 0.0) < SAMPLE_S:
        return
    G["t_sample"] = now
    q = _arm_q()
    if q is not None:
        G["q_hist"] = (G.get("q_hist") or [])[-(SAFE_HIST_N - 1):] + [(now, q.tolist())]
    b, b0 = _base_pose(), G["base0"]
    dm = math.hypot(b[0] - b0[0], b[1] - b0[1])
    dd = abs(math.degrees((b[2] - b0[2] + math.pi) % (2 * math.pi) - math.pi))
    G["drift"] = [round(dm, 4), round(dd, 2)]
    if dm > BASE_DRAG_M or dd > BASE_DRAG_DEG:
        _trip("base_drag", drift_m=round(dm, 4), drift_deg=round(dd, 2))


def _pg_disarm():
    for k in ("_pg_contact_sub", "_pg_step_sub"):
        s = getattr(builtins, k, None)
        if s is not None:
            s.unsubscribe()
            setattr(builtins, k, None)
    if getattr(builtins, "_pick_guard", None):
        builtins._pick_guard["armed"] = False


def _pg_arm():
    _pg_disarm()
    builtins._pick_guard = {"armed": True, "tripped": False, "hold": True, "base0": _base_pose(), "t_arm": time.time(),
                            "q_hist": [], "drift": [0.0, 0.0], "f_max": 0.0}
    builtins._pg_contact_sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(_on_contact)
    builtins._pg_step_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_on_step)
    print(f"[pick_guard] 감시 시작: 차체 {np.round(builtins._pick_guard['base0'], 3).tolist()}, 접촉 {FORCE_LIMIT_N} N, "
          f"끌림 {BASE_DRAG_M * 100:.0f} cm / {BASE_DRAG_DEG}°", flush=True)


def _pg_release():
    """고정 풀기 — 어댑터가 직접 팔을 빼고 접음. 감시 기록은 계속 (트립 상태 유지)."""
    G = getattr(builtins, "_pick_guard", None)
    if G:
        G["hold"] = False


builtins._pg_arm, builtins._pg_disarm, builtins._pg_release = _pg_arm, _pg_disarm, _pg_release
