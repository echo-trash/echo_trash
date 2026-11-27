"""정지 브레이크 (OmniGraph ScriptNode 본문) — build_robot.py 가 이 파일 내용을 USD 안에 그대로 넣는다.

왜 필요한가: Ranger 원본 바퀴 Drive 는 '속도 0 유지(댐핑)'만 있고 위치를 붙잡지 않아,
cmd_vel 이 0 이어도 정지 중에 0.3~1 mm/s 로 천천히 굴러간다 (WORKLOG 10번).

동작:
- cmd_vel(vx, vy, wz) 이 0 으로 holdTime 초 유지 → 바퀴 4개를 현재 각도에 위치 고정 (Drive stiffness 부여)
- 0 이 아닌 명령이 들어오면 즉시 해제 (stiffness 0) → 원본 4륜 조향 컨트롤러가 그대로 주행
- USD 의 Drive 값은 바꾸지 않는다. 실행 중 물리 텐서 API 로만 바꾸므로 Stop 하면 원래대로 돌아간다.

입력: Desired_Linear_Velocity_X/Y, Desired_Angular_Velocity (원본 조향 노드와 같은 연결), deltaSeconds,
      holdTime(s), brakeStiffness(텐서 API 단위, 회전 관절은 1/rad), cmdEps
출력: brakeEngaged (True = 브레이크 걸림)

⚠ ScriptNode 이름 규칙 (WORKLOG 14번): Isaac 의 모든 ScriptNode 는 전역 이름 공간 하나를 같이 쓴다.
  → 다른 스크립트와 겹치지 않게 모든 전역 이름에 `_wb_` 접두어,
  → 로봇이 여러 대여도 섞이지 않게 상태는 노드 경로별 dict 에 저장.
"""
import numpy as np
from isaacsim.core.simulation_manager import SimulationManager

_wb_WHEELS = ("fl_wheel", "rl_wheel", "rr_wheel", "fr_wheel")
# 노드 경로 → 상태. 같은 스크립트를 가진 노드가 나중에 초기화돼도 기존 상태를 지우지 않게 이어 받음
_wb_states = globals().get("_wb_states", {})
_wb_own = globals().get("_wb_own", {})      # 공유 뷰가 무효일 때 직접 만든 물리 뷰 (모든 브레이크 노드 공용)


def _wb_key(db):
    return str(db.node.get_prim_path())


def setup(db):
    _wb_states.pop(_wb_key(db), None)


def cleanup(db):
    _wb_states.pop(_wb_key(db), None)


def _wb_get_sim_view():
    """물리 텐서 뷰. 재생 중 prim 삭제(봉투 디스폰 등)로 Isaac 공유 뷰가 무효화되면 직접 새로 만든다.
    (공유 뷰는 다음 Play 전까지 다시 만들어지지 않아 'invalidated' 에러가 매 프레임 남 — WORKLOG 13번)"""
    sv = SimulationManager.get_physics_sim_view()
    if sv is not None and sv.is_valid:
        return sv
    import omni.timeline
    if not omni.timeline.get_timeline_interface().is_playing():
        return None
    own = _wb_own.get("view")
    if own is None or not own.is_valid:
        import omni.physics.tensors as pt
        import omni.usd
        own = pt.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id())
        own.set_subspace_roots("/")
        print(f"[wb] 공유 물리 뷰 무효 → 직접 생성 (shared={sv}, valid={getattr(sv, 'is_valid', None)})", flush=True)
        _wb_own["view"] = own
    return own


def _wb_init(db, st, sim_view):
    # 노드 경로 = <로봇>/steering_wheel_controller/wheel_brake → 로봇 루트에서 Articulation Root(base_link) 찾기
    robot_root = _wb_key(db).rsplit("/", 2)[0]
    view = sim_view.create_articulation_view(robot_root + "/base_link")
    names = list(view.shared_metatype.dof_names)
    # 뷰만 교체하고 still/engaged 는 유지: 재생 중 뷰가 다시 만들어질 때 '브레이크 걸림' 상태를 잊으면
    # PhysX 에 남아 있는 stiffness 를 풀지 못해 로봇이 계속 멈춰 있게 된다
    st.update(sim_view=sim_view, view=view, idx=np.array([names.index(w) for w in _wb_WHEELS]),
              rows=np.arange(view.count, dtype=np.int32))
    st.setdefault("still", 0.0)
    st.setdefault("engaged", False)


def _wb_set_wheel_stiffness(st, value, hold_positions=False):
    v, idx, rows = st["view"], st["idx"], st["rows"]
    if hold_positions:
        # 현재 바퀴 각도를 목표로 → 그 자리에 고정
        q = v.get_dof_positions().reshape(v.count, v.max_dofs)
        tgt = v.get_dof_position_targets().reshape(v.count, v.max_dofs).copy()
        tgt[:, idx] = q[:, idx]
        v.set_dof_position_targets(tgt, rows)
    k = v.get_dof_stiffnesses().reshape(v.count, v.max_dofs).copy()
    k[:, idx] = value
    v.set_dof_stiffnesses(k, rows)


def compute(db):
    key = _wb_key(db)
    sim_view = _wb_get_sim_view()
    if sim_view is None:
        _wb_states.pop(key, None)    # Stop 상태: 다음 Play 때 다시 초기화
        db.outputs.brakeEngaged = False
        return True
    st = _wb_states.setdefault(key, {})
    if st.get("sim_view") is not sim_view or not st["view"].check():
        _wb_init(db, st, sim_view)

    eps = float(db.inputs.cmdEps or 1e-3)
    cmd_active = (abs(db.inputs.Desired_Linear_Velocity_X) > eps or abs(db.inputs.Desired_Linear_Velocity_Y) > eps
                  or abs(db.inputs.Desired_Angular_Velocity) > eps)
    dt = float(db.inputs.deltaSeconds or 0.0)
    if dt <= 1e-6 or dt > 0.1:
        dt = 1.0 / 60.0

    if cmd_active:
        st["still"] = 0.0
        if st["engaged"]:
            _wb_set_wheel_stiffness(st, 0.0)           # 브레이크 해제 → 원본 속도 제어로 주행
            st["engaged"] = False
    else:
        st["still"] += dt
        if not st["engaged"] and st["still"] >= float(db.inputs.holdTime):
            _wb_set_wheel_stiffness(st, float(db.inputs.brakeStiffness), hold_positions=True)
            st["engaged"] = True

    db.outputs.brakeEngaged = st["engaged"]
    return True
