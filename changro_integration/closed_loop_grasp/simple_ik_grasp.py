"""단순 IK 파지: 관측 → 봉투 중심·폭 → 몸통 중간을 좌우로 감싸는 자세를 IK 로 직접 풀어 집고 들어 올림 (재시도 없음).

  1) 손목 카메라(대기 자세) + AMR 전방 카메라로 봉투 표면 점 (base_link)
  2) 중심 xy: 좌우 폭의 가운데 / 앞뒤는 '보이는 앞면 + 반지름' (앞면만 보이므로), 높이 = 최고점
  3) TCP = 중심, z = 몸통 높이 * GRASP_HEIGHT_FRAC, 닫힘축 = 로봇→봉투 방향에 수직(좌우), 접근 = 위에서 TILT_DEG 기울여 하강
  4) 위(+0.22) → 대기(접근축 뒤 0.15) → 직선 하강(IK 6단계) → 닫기(접촉력) → 4 cm 씩 들어 올리기
  5) 성공 판정 = 봉투(물리) 높이가 LIFT_OK_M 이상 올라감. 실패 시 Stop → Play

사용: python3 src/part3_perception/closed_loop_grasp/simple_ik_grasp.py --host 10.10.0.1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_PART3_DIR = Path(__file__).resolve().parents[1]
if str(_PART3_DIR) not in sys.path:
    sys.path.insert(0, str(_PART3_DIR))

from closed_loop_grasp.candidate_gen import make_housing_pose
from closed_loop_grasp.config import GraspSystemConfig
from closed_loop_grasp.isaac_adapter import IsaacArmActuator, IsaacObservationSource, IsaacRemoteSession, ReplicatorMaskProvider
from closed_loop_grasp.scan_then_grasp import capture_amr_front, obs_surface_points

GRASP_HEIGHT_FRAC = 0.45   # 몸통(매듭 제외) 높이 대비 파지 높이
TILT_DEG = 15.0            # 수직에서 로봇 반대쪽으로 기울인 접근 각
PRE_STANDOFF_M = 0.15      # 대기 자세: 접근축 뒤로
HOVER_UP_M = 0.22          # 대기 위 높이
DESCEND_STEPS = 6
LIFT_STEP_M, LIFT_TOTAL_M = 0.04, 0.24
LIFT_OK_M = 0.10           # 봉투가 이만큼 올라가야 성공
KNOT_CUT_FRAC = 0.80       # 최고점 대비 이 위는 매듭으로 보고 몸통 높이·폭 계산에서 제외


def bag_z(session) -> float:
    return float(session.run_code(
        "import omni.physx; print(omni.physx.get_physx_interface().get_rigidbody_transformation('/World/trash_bag/TiedBagModel')['position'][2])"
    ).splitlines()[-1])


def base_x(session) -> float:
    return float(session.run_code(
        "import omni.physx; print(omni.physx.get_physx_interface().get_rigidbody_transformation('/World/arm_amr/base_link')['position'][0])"
    ).splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.1")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--out", default="logs/simple_ik")
    ap.add_argument("--keep", action="store_true", help="실패해도 Stop→Play 하지 않고 장면 유지 (원인 확인용)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = GraspSystemConfig()
    g = cfg.gripper
    tcp_in_h = np.array(g.tcp_in_housing)

    s = IsaacRemoteSession(host=a.host, port=a.port, timeout=60)
    s.run_code("import builtins; builtins._clg = None; print('reset')")
    backend = s.attach(arm_root="/World/arm_amr", bag_prim="/World/trash_bag")   # 차체 브레이크 포함
    arm = IsaacArmActuator(s, cfg)
    obs_src = IsaacObservationSource(s, ReplicatorMaskProvider(target_label="trash_bag"), cfg=cfg, obstacle_prims=["/World/Wall"])
    q_home = arm.get_joint_positions().copy()
    z0, bx0 = bag_z(s), base_x(s)

    # 1) 관측
    P = [obs_surface_points(obs_src.get_observation())]
    try:
        P.append(obs_surface_points(capture_amr_front(s, "/World/arm_amr", "/World/trash_bag", ["/World/Wall"])))
    except Exception as e:
        print(f"[IK] AMR 카메라 실패(건너뜀): {e}")
    P = np.vstack([p for p in P if len(p)])
    top = float(P[:, 2].max())
    body = P[P[:, 2] < KNOT_CUT_FRAC * top]
    # 2) 중심·폭 (로봇 방향 기준 좌표: u = 로봇→봉투, v = 좌우)
    c_xy = np.median(body[:, :2], axis=0)
    u = c_xy / np.linalg.norm(c_xy)
    v = np.array([-u[1], u[0]])
    pu, pv = body[:, :2] @ u, body[:, :2] @ v
    width = float(np.percentile(pv, 98) - np.percentile(pv, 2))
    front_u = float(np.percentile(pu, 2))
    cu, cv = front_u + 0.5 * width, 0.5 * (np.percentile(pv, 98) + np.percentile(pv, 2))   # 단면을 원으로 가정
    center = cu * u + cv * v
    body_h = KNOT_CUT_FRAC * top
    tcp = np.array([center[0], center[1], GRASP_HEIGHT_FRAC * body_h])
    print(f"[IK] 표면 {len(P)}점, 폭 {width:.3f} m, 몸통 높이 {body_h:.3f} m → 파지 TCP {np.round(tcp, 3).tolist()}")

    # 3) 자세
    t = np.radians(TILT_DEG)
    appr = np.array([u[0] * np.sin(t), u[1] * np.sin(t), -np.cos(t)])
    T_g = make_housing_pose(tcp, appr, np.array([v[0], v[1], 0.0]), tcp_in_h)
    T_pre = T_g.copy(); T_pre[:3, 3] -= appr * PRE_STANDOFF_M
    T_hov = T_pre.copy(); T_hov[2, 3] += HOVER_UP_M
    q_hov, ok1, e1 = backend.ik(T_hov, q_home, iters=150)
    q_pre, ok2, e2 = backend.ik(T_pre, q_hov, iters=150)
    path, q = [], q_pre
    for k in range(1, DESCEND_STEPS + 1):
        T_k = T_pre.copy(); T_k[:3, 3] += appr * PRE_STANDOFF_M * k / DESCEND_STEPS
        q, ok, e = backend.ik(T_k, q, iters=80)
        if not ok:
            break
        path.append(q)
    print(f"[IK] 위 {'OK' if ok1 else 'X'}({e1*100:.1f} cm), 대기 {'OK' if ok2 else 'X'}({e2*100:.1f} cm), 하강 {len(path)}/{DESCEND_STEPS}")
    rep = {"tcp": tcp.tolist(), "width": width, "ik": [bool(ok1), bool(ok2), len(path)]}
    if not (ok1 and ok2 and len(path) == DESCEND_STEPS):
        print("[IK] IK 실패 → 움직이지 않고 종료")
        json.dump(rep, open(out / "result.json", "w"), indent=1)
        return 1

    # 4) 실행
    arm.set_gripper_width(g.max_open_width_m)
    ok = arm.move_joints(q_hov, 0.6) and arm.move_joints(q_pre, 0.5)
    for qk in path:
        ok = ok and arm.move_joints(qk, 0.35)
    if not ok:
        print("[IK] 이동 중 예상치 못한 접촉 → 중단")
    fb = arm.set_gripper_width(0.0, compliant=True)   # 끝까지 닫기 (봉투에 막히면 그 폭에서 멈춤)
    time.sleep(0.6)
    fb = arm.read_sensor_feedback()
    print(f"[IK] 닫힘: 폭 {fb.gripper_width_m:.3f} m, 접촉력 {fb.contact_force_n:.1f} N")
    q_l, lifted = path[-1], 0.0
    for k in range(1, int(round(LIFT_TOTAL_M / LIFT_STEP_M)) + 1):
        T_k = T_g.copy(); T_k[2, 3] += LIFT_STEP_M * k
        qn, okn, _ = backend.ik(T_k, q_l, iters=80)
        if not okn:
            print(f"[IK] 들기 {LIFT_STEP_M*k:.2f} m 에서 IK 실패"); break
        arm.move_joints(qn, 0.4)
        q_l, lifted = qn, LIFT_STEP_M * k
    time.sleep(0.8)
    print("[Diag] " + s.run_code(
        "import builtins, numpy as np; c=builtins._clg; v=c['v']; ai=c['ai']\n"
        "q=v.get_dof_positions().reshape(-1)[ai]; e=v.get_measured_joint_efforts().reshape(-1)[ai] if hasattr(v,'get_measured_joint_efforts') else None\n"
        "mf=v.get_dof_max_forces().reshape(-1)[ai]\n"
        "print('목표-실제(deg)', np.round(np.degrees(c['q_target']-q),1).tolist(), '| q_cmd-목표(deg)', np.round(np.degrees(c['q_cmd']-c['q_target']),1).tolist(), '| 토크', None if e is None else np.round(e,0).tolist(), '| 최대토크', np.round(mf,0).tolist())"
    ).splitlines()[-1])
    fb2 = arm.read_sensor_feedback()
    dz = bag_z(s) - z0
    drift = base_x(s) - bx0
    success = dz >= LIFT_OK_M
    rep.update({"close_width": fb.gripper_width_m, "close_force": fb.contact_force_n, "arm_lift_cmd_m": lifted,
                "bag_rise_m": dz, "hold_force": fb2.contact_force_n, "base_drift_m": drift, "success": success})
    json.dump(rep, open(out / "result.json", "w"), indent=1)
    print(f"[Result] {'성공' if success else '실패'}: 봉투 {dz*100:.1f} cm 상승 (팔 명령 {lifted:.2f} m), 유지력 {fb2.contact_force_n:.0f} N, 차체 밀림 {drift*100:.1f} cm")
    if not success and not a.keep:
        s.run_code("import omni.timeline; omni.timeline.get_timeline_interface().stop()")
        time.sleep(2.0)
        s.run_code("import omni.timeline; omni.timeline.get_timeline_interface().play()")
        print("[Result] 실패 → Stop → Play")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
