"""조향 각도 접기 (OmniGraph ScriptNode 본문) — build_robot.py 가 이 파일 내용을 USD 안에 그대로 넣는다.

왜 필요한가 (WORKLOG 19번, 11-27 조향 기록):
  Ranger 원본 조향 스크립트는 각도를 ±π(±180°) 범위로 계산하고, (θ, v) == (θ+π, −v) 중 '자기 내부 추정 각도'에
  가까운 쪽을 고른다. 내부 추정은 +π 와 −π 를 붙어 있는 각도로 보지만, 실제 조향 관절은 한계가 ±180° 라 넘어갈 수 없다.
  → 직진 중 바퀴가 ±180° 근처에 있으면 방향이 1° 만 흔들려도 명령이 +179° ↔ −179° 로 뒤집혀,
    실제 바퀴는 짧은 길(2°)이 아니라 반대로 거의 한 바퀴를 돈다 (69 s 주행에 바퀴당 20 회, 약 17.6 바퀴 회전).

동작 (3차, 11-27): 원본 스크립트의 각도 선택을 쓰지 않고, 같은 cmd_vel 로 바퀴별 '굴러가는 방향'을 직접 계산한다.
  ① 기본은 바퀴가 앞으로 구르는 각도 f = atan2(vy_i, vx_i) (바퀴 속도 +).
  ② |f| 가 170° 를 넘으면(바퀴가 거의 뒤로 구름) 반대 가지 f±180° (바퀴 속도 −) 로 바꾸고,
     |f| 가 110° 안으로 돌아오면 다시 + 가지로 (60° 히스테리시스: 경계에서 왔다 갔다 방지).
  ②' 느린 방향 반전 무시: 바퀴 속도 0.03 m/s 미만인데 굴러가는 방향이 직전과 150° 넘게 반대면(정지 중 Nav2 회전 명령이
     ±0.003~0.04 rad/s 로 부호만 떨림) 각도를 유지하고 바퀴를 멈춤 → 정지 상태에서 바퀴가 반 바퀴씩 덜컥이지 않음.
  ③ 실제 정렬 대기: 실제 조향 관절 각도(물리 뷰)와 명령 차이 12° 이하 → 바퀴 속도 100 %, 40° 이상 → 0 %.
  → 앞으로 가는 주행에서는 바퀴 각도가 제자리 회전(±127°/±54°) ↔ 직진(0°) 사이를 끊김 없이 이어서 움직여 뒤집힘이 없다.
     뒤집힘은 후진할 때만 생기므로 Nav2 MPPI vx_min = 0 (후진 금지) 과 함께 쓴다.
  1차(무조건 ±90° 접기): 제자리 회전 때 90° 넘으면 뒤집힘 2~10 회. 2차(직전 각도에 가장 가까운 후보): 출발 직후 4 회 남음.

입력: Linear_X, Linear_Y, Angular_Z (cmd_watchdog 출력 = 원본 조향 노드와 같은 명령), linearGain, angularGain (원본 노드 값)
출력: Steer_Position_Command, Wheel_Velocity_Command (관절 순서 fl, rl, rr, fr — 원본과 같음)
⚠ ScriptNode 전역 이름 공간 공유 (WORKLOG 14번) → 전역 이름에 `_sf_` 접두어.
"""
import numpy as np
from isaacsim.core.simulation_manager import SimulationManager

# 바퀴 위치 (base_link 기준 x, y) — 원본 조향 스크립트와 같은 값·순서 (fl, rl, rr, fr)
_sf_WHEEL_XY = np.array([[0.241, 0.185], [-0.253, 0.185], [-0.253, -0.185], [0.241, -0.185]])
_sf_STEER = ("fl_steering_joint", "rl_steering_joint", "rr_steering_joint", "fr_steering_joint")
_sf_REV_ON = np.deg2rad(170.0)     # + 가지 각도가 이보다 크면 − 가지로 (관절 한계 ±180° 안쪽)
_sf_REV_OFF = np.deg2rad(110.0)    # − 가지에서 + 가지 각도가 이보다 작아지면 복귀
_sf_ALIGN_FULL = np.deg2rad(12.0)  # 명령-실제 차이 이하 → 바퀴 속도 100 %
_sf_ALIGN_ZERO = np.deg2rad(40.0)  # 이상 → 0 % (원본 스크립트와 같은 기준)
_sf_SPEED_EPS = 1e-6
_sf_FLIP_MIN_SPEED = 0.03          # m/s, 이보다 느린 '방향 반전' 명령은 무시 (정지 중 부호 떨림)
_sf_FLIP_ANGLE = np.deg2rad(150.0)
_sf_states = globals().get("_sf_states", {})   # 노드 경로 → 상태 (로봇 여러 대여도 섞이지 않게)


def _sf_key(db):
    return str(db.node.get_prim_path())


def setup(db):
    _sf_states.pop(_sf_key(db), None)


def cleanup(db):
    _sf_states.pop(_sf_key(db), None)


def _sf_wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _sf_actual(db, st):
    """실제 조향 관절 각도 (fl, rl, rr, fr). 물리 뷰를 못 쓰면 None"""
    try:
        sv = SimulationManager.get_physics_sim_view()
        if sv is None or not sv.is_valid:
            return None
        if st.get("sv") is not sv or not st["view"].check():
            # 노드 경로 = <로봇>/steering_wheel_controller/steer_fold → Articulation Root = <로봇>/base_link
            view = sv.create_articulation_view(_sf_key(db).rsplit("/", 2)[0] + "/base_link")
            names = list(view.shared_metatype.dof_names)
            st.update(sv=sv, view=view, idx=np.array([names.index(n) for n in _sf_STEER]))
        v = st["view"]
        return v.get_dof_positions().reshape(v.count, v.max_dofs)[0, st["idx"]].astype(float)
    except Exception:
        return None


def compute(db):
    st = _sf_states.setdefault(_sf_key(db), {})
    prev = st.setdefault("prev", np.zeros(4))      # 직전 조향 명령 (정지 중에는 그대로 유지)
    rev = st.setdefault("rev", np.zeros(4, bool))  # 바퀴별 − 가지 사용 중?
    vx = float(db.inputs.Linear_X)
    vy = float(db.inputs.Linear_Y)
    wz = float(db.inputs.Angular_Z) * float(db.inputs.angularGain or 1.0)
    gain = float(db.inputs.linearGain or 1.0)
    out_s = prev.copy()
    out_w = np.zeros(4)
    for i in range(4):
        x_i, y_i = _sf_WHEEL_XY[i]
        X = vx - wz * y_i          # 바퀴 위치에서의 속도 (차체 기준)
        Y = vy + wz * x_i
        sp = float(np.hypot(X, Y))
        if sp < _sf_SPEED_EPS:
            continue               # 정지: 각도 유지, 바퀴 0
        f = float(np.arctan2(Y, X))   # 바퀴가 앞으로 구르는 방향
        travel_prev = prev[i] + (np.pi if rev[i] else 0.0)   # 직전에 굴러가던 방향
        if sp < _sf_FLIP_MIN_SPEED and abs(_sf_wrap(f - travel_prev)) > _sf_FLIP_ANGLE:
            continue               # 느린 반전 명령: 각도 유지, 바퀴 0
        if not rev[i] and abs(f) > _sf_REV_ON:
            rev[i] = True
        elif rev[i] and abs(f) < _sf_REV_OFF:
            rev[i] = False
        if rev[i]:
            out_s[i] = _sf_wrap(f + np.pi)
            out_w[i] = -sp * gain
        else:
            out_s[i] = f
            out_w[i] = sp * gain
    st["prev"] = out_s.copy()
    # 실제 바퀴가 명령 방향을 볼 때까지 굴리지 않음 (네 바퀴 중 가장 덜 돈 바퀴 기준)
    actual = _sf_actual(db, st)
    if actual is not None:
        err = float(np.max(np.abs(out_s - actual)))
        scale = 1.0 if err <= _sf_ALIGN_FULL else 0.0 if err >= _sf_ALIGN_ZERO else \
            (_sf_ALIGN_ZERO - err) / (_sf_ALIGN_ZERO - _sf_ALIGN_FULL)
        out_w *= scale
    db.outputs.Steer_Position_Command = out_s
    db.outputs.Wheel_Velocity_Command = out_w
    return True
