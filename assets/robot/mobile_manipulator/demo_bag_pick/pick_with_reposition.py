"""재배치 포함 파지 데모 런처 = Part 2(주행 총괄) 역할을 흉내 내는 Mock 코디네이터 (11-30, jhk).

흐름 (PickTrash.srv 확장안과 같은 대화):
  ① 파지 요청: pick_place_bags.py 를 재배치 모드로 실행 (Part 4 역할)
  ② 응답 확인: S["result"] 가 success 면 끝 / need_reposition 이면 suggested_base_pose 를 받음
  ③ 재배치: /arm_robot/cmd_vel 로 AMR 을 제안 위치까지 이동 (실제 시스템에서는 Part 2 가 Nav2 로 수행)
  ④ 정차·안정화 후 ① 다시 요청 — 재배치 최대 MAX_REPOSITIONS 회. 그래도 못 잡으면 '파지 실패'로 끝
     (실제 시나리오: Part 2 가 팔 접은 상태 확인 후 Tray AMR 대면 투입 알림으로 전환)
  실패 원인 4가지 모두 재배치: grasp_slip(놓침) / base_tilt(차체 5° 초과) / grip_force_low(쥐는 힘 < 35 N) / joint_stall(관절 막힘)
  이미 서 봤던 자리는 builtins._repos_visited 로 플래너에 넘겨 다시 고르지 않음

사용법 (8227 Isaac, env 적용 상태):
  python3 send_isaac.py .../demo_bag_pick/pick_with_reposition.py   → "[repos] 준비 완료" 후 Play(▶)
"""

import builtins
import math
import os
import time
from pathlib import Path

import numpy as np
import omni.kit.app
import omni.physx
import omni.timeline

# ---------------------------------------------------------------------------
# 설정 상수 (단위: m, rad, s)
# ---------------------------------------------------------------------------
ARM_CMD_VEL_TOPIC = "/arm_robot/cmd_vel"   # ICD: Part 2 → Sim
MAX_REPOSITIONS = 3                        # 재배치 최대 횟수 (11-30 사용자 결정) → 파지 시도는 처음 1 + 재배치 후 3 = 최대 4회
START_DELAY_S = 1.0                        # Play 후 첫 파지 요청까지 대기
SETTLE_S = 1.0                             # 정차 후 파지 재요청 전 안정화
POS_TOL_M = 0.03                           # 도착 판정 위치 오차
YAW_TOL_RAD = math.radians(2.0)            # 도착 판정 방향 오차
MAX_V = 0.15                               # 재배치 이동 최대 선속도 (봉투 바로 옆이라 천천히)
MAX_W = 0.35                               # 최대 각속도
MIN_V = 0.05                               # 최소 이동 속도 (조향 스크립트가 0.03 m/s 미만 방향 반전 명령은 무시함)
POS_REENTER_M = 0.08                       # 방향 맞추는 중 이만큼 밀려나야 다시 위치 이동으로 (경계에서 왔다 갔다 방지)


def _repo_root() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    f = globals().get("__file__")
    for cand in ([Path(f).resolve()] + list(Path(f).resolve().parents) if f else []) + [Path.home() / "echo_trash"]:
        if (cand / "AGENTS.md").is_file() and (cand / "assets" / "robot").is_dir():
            return cand
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")


DEMO_DIR = _repo_root() / "assets/robot/mobile_manipulator/demo_bag_pick"
PICK = str(DEMO_DIR / "pick_place_bags.py")


def _run(fp: str):
    exec(compile(open(fp, encoding="utf-8").read(), fp, "exec"), {"__name__": "__main__", "__file__": fp})


# 1) 씬 세팅: run_all (setup_scene + spawn_bags + autoplay) — Arm 주행 그래프는 살림
builtins._keep_arm_drive = True
_run(str(DEMO_DIR / "run_all.py"))
# run_all 이 켠 autoplay(재배치 없는 1회 실행)는 끄고 이 코디네이터가 대신 Play 를 받음
for _k in ("_ap_tl_sub", "_ap_upd_sub", "_repos_upd_sub", "_repos_tl_sub", "_repos_drive_sub"):
    _s = getattr(builtins, _k, None)
    if _s is not None:
        _s.unsubscribe()
        setattr(builtins, _k, None)

# 2) ROS 2 cmd_vel 발행기 (Isaac 내부 rclpy — isaac_sim_env.sh 로 켠 Isaac 이어야 함)
import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402

if not rclpy.ok():
    rclpy.init()
_old = getattr(builtins, "_repos_node", None)
if _old is not None:
    try:
        _old.destroy_node()
    except Exception:
        pass
_node = rclpy.create_node("mock_coordinator_reposition")
builtins._repos_node = _node
_pub = _node.create_publisher(Twist, ARM_CMD_VEL_TOPIC, 10)


def _publish(vx: float, wz: float, vy: float = 0.0):
    t = Twist()
    t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
    _pub.publish(t)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


tl = omni.timeline.get_timeline_interface()
C = {"state": "IDLE", "repos": 0, "t": 0.0, "goal": None, "log": []}
builtins._repos_state = C
builtins._repos_visited = []


def _base_pose():
    """Arm AMR base_link 월드 (x, y, yaw) — 물리 엔진에서 직접 (Mock: 실제는 /arm_robot/odom + AMCL)."""
    T = C["view"].get_link_transforms().reshape(len(C["links"]), 7)[C["links"].index("base_link")]
    x, y, z, w = T[3:7]
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return float(T[0]), float(T[1]), yaw


def _alert_admin(summary: str):
    """파지 최종 실패 → 관리자 알림 문구 (지금은 로그 + builtins._admin_alert + JSON 파일).
    ROS 토픽 발행은 ICD 합의 후 (Part 2 상태머신과 연결되는 공용 약속)."""
    import json
    S = getattr(builtins, "_m13_state", None) or {}
    try:
        x, y, yaw = _base_pose()
    except Exception:
        x = y = yaw = float("nan")
    bag = builtins._bags[0]["name"] if getattr(builtins, "_bags", None) else "?"
    tries = [{"시도": i + 1, "원인": r.get("reposition_reason") or r.get("message"), "제안": r.get("suggested_base_pose")}
             for i, r in enumerate(C["log"])]
    alert = {
        "type": "PICK_FAILURE",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target": bag,
        "summary": summary,
        "attempts": len(C["log"]),
        "repositions": C["repos"],
        "history": tries,
        "arm_amr_pose": {"x": round(x, 3), "y": round(y, 3), "yaw_deg": round(math.degrees(yaw), 1)},
        "bag_pos": (S.get("log") or [{}])[-1].get("bags", {}).get(bag) if S.get("log") else None,
        "next_action": "팔 접음 → Tray AMR 대면 투입 알림으로 전환 (관리자 확인 필요)",
    }
    builtins._admin_alert = alert
    try:
        out = Path(__file__).resolve().parents[1] / "test_results" / "pick_failure_alert.json"
        out.write_text(json.dumps(alert, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        out = None
    lines = [f"[ADMIN_ALERT] 쓰레기 봉투 파지 실패 — {bag}",
             f"  요약: {summary}",
             f"  시도 {alert['attempts']}회 (재배치 {C['repos']}회), Arm AMR 위치 {alert['arm_amr_pose']}"]
    lines += [f"  #{t['시도']}: {t['원인']}" for t in tries]
    lines.append(f"  다음 조치: {alert['next_action']}" + (f"  (저장: {out})" if out else ""))
    print("\n".join(lines), flush=True)


def _fail(summary: str):
    _publish(0.0, 0.0)
    C["state"] = "FAILED"
    print(f"[repos] 실패: {summary}", flush=True)
    _alert_admin(summary)


def _request_pick():
    builtins._reposition_mode = True
    # 지금 서 있는 자리를 '서 봤던 자리'로 기록 → 다음 재배치 후보에서 제외
    x, y, yaw = _base_pose()
    builtins._repos_visited.append((x, y, math.degrees(yaw)))
    try:
        _run(PICK)
    except Exception:
        import traceback
        print(traceback.format_exc(), flush=True)
        _fail("파지 스크립트 실행 오류")
        return
    C["state"] = "PICKING"
    print(f"[repos] 파지 요청 #{C['repos'] + 1} @ ({x:.3f}, {y:.3f}, {math.degrees(yaw):.1f}°)", flush=True)


def _on_drive(dt):
    """재배치 주행: 옆이동+회전 동시로 목표 위치 → 제자리에서 최종 방향 맞춤. 봉투 옆이라 저속."""
    if C["state"] != "DRIVING":
        return
    C["t"] += dt
    gx, gy, gyaw = C["goal"]
    x, y, yaw = _base_pose()
    dx, dy = gx - x, gy - y
    dist = math.hypot(dx, dy)
    vx = vy = wz = 0.0
    yerr = _wrap(gyaw - yaw)
    # 2 s 마다 진행 상황 로그 (안 움직이면 바로 보이게)
    if int(C["t"] / 2.0) != int((C["t"] - dt) / 2.0):
        print(f"[repos]  주행 {C['t']:.0f}s: 남은 {dist:.3f} m, 방향 오차 {math.degrees(yerr):.1f}°", flush=True)
    # 위치 도착 후에는 방향 맞추기 단계로 고정 (제자리 회전 중 몇 mm 밀려도 위치 이동으로 돌아가지 않게)
    if C.get("pos_done") and dist > POS_REENTER_M:
        C["pos_done"] = False
    if not C.get("pos_done") and dist <= POS_TOL_M:
        C["pos_done"] = True
    if not C.get("pos_done"):
        # 4륜 독립조향(옆이동 가능): 회전→직진 모드 전환 없이 차체 기준 속도로 목표에 바로 감 + 최종 방향으로 동시에 회전
        bx = math.cos(yaw) * dx + math.sin(yaw) * dy      # 월드 오차 → 차체 기준
        by = -math.sin(yaw) * dx + math.cos(yaw) * dy
        sp = float(np.clip(0.8 * dist, MIN_V, MAX_V))
        vx, vy = sp * bx / dist, sp * by / dist
        wz = float(np.clip(0.8 * yerr, -MAX_W, MAX_W))
    else:
        if abs(yerr) > YAW_TOL_RAD:
            wz = float(np.clip(1.0 * yerr, -MAX_W, MAX_W))
            wz = math.copysign(max(abs(wz), 0.06), wz)
        else:
            _publish(0.0, 0.0)
            C["state"] = "SETTLING"
            C["settle_t0"] = time.monotonic()
            print(f"[repos] 재배치 도착: ({x:.3f}, {y:.3f}, {math.degrees(yaw):.1f}°), 목표 ({gx:.3f}, {gy:.3f}, {math.degrees(gyaw):.1f}°)", flush=True)
            return
    _publish(vx, wz, vy)


def _on_update(e):
    if not tl.is_playing():
        return
    st_ = C["state"]
    if st_ == "ARMED" and tl.get_current_time() >= START_DELAY_S:
        from isaacsim.core.simulation_manager import SimulationManager
        sv = SimulationManager.get_physics_sim_view()
        if sv is None:
            return
        C["view"] = sv.create_articulation_view("/World/arm_amr/base_link")
        C["links"] = list(C["view"].shared_metatype.link_names)
        _request_pick()
    elif st_ == "PICKING":
        S = getattr(builtins, "_m13_state", None)
        if S is None or not S.get("done"):
            return
        res = S.get("result", {"success": False, "message": "결과 없음 (계획 실패)"})
        C["log"].append({k: v for k, v in res.items() if k != "tried"})
        if res.get("success"):
            C["state"] = "DONE"
            print(f"[repos] 완료: 재배치 {C['repos']}회 후 적재 성공 ({res.get('message')})", flush=True)
        elif res.get("need_reposition") and res.get("arm_not_stowed"):
            _fail("팔을 접지 못한 채 멈춤 (차체 기울기 등) → 주행하지 않음, 현장 확인 필요")
        elif res.get("need_reposition") and C["repos"] < MAX_REPOSITIONS:
            p = res["suggested_base_pose"]
            C["goal"] = (p["x"], p["y"], math.radians(p["yaw_deg"]))
            C["pos_done"] = False
            C["repos"] += 1
            C["t"] = 0.0
            sub = getattr(builtins, "_pick_sub", None)
            if sub is not None:
                sub.unsubscribe()
                builtins._pick_sub = None
            C["state"] = "DRIVING"
            print(f"[repos] 재배치 #{C['repos']} 출발 ({res.get('reposition_reason')}) → {p}", flush=True)
        elif res.get("need_reposition"):
            _fail(f"재배치 {MAX_REPOSITIONS}회 후에도 못 잡음 (마지막 원인 {res.get('reposition_reason')})")
        else:
            _fail(str(res.get("message")))
    elif st_ == "SETTLING":
        if time.monotonic() - C["settle_t0"] >= SETTLE_S:
            _request_pick()


def _on_tl(e):
    if e.type == int(omni.timeline.TimelineEventType.PLAY):
        C.update(state="ARMED", repos=0, t=0.0, goal=None, log=[])
        builtins._repos_visited = []
    elif e.type == int(omni.timeline.TimelineEventType.STOP):
        C["state"] = "IDLE"
        sub = getattr(builtins, "_pick_sub", None)
        if sub is not None:
            sub.unsubscribe()
            builtins._pick_sub = None


builtins._repos_tl_sub = tl.get_timeline_event_stream().create_subscription_to_pop(_on_tl)
builtins._repos_upd_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(_on_update)
builtins._repos_drive_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_on_drive)
print("[repos] 준비 완료 — Play(▶) 를 누르면 파지 → (필요 시) 재배치 → 재파지", flush=True)
