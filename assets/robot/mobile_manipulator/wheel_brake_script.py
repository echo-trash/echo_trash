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
"""
import numpy as np
from isaacsim.core.simulation_manager import SimulationManager

_WHEELS = ("fl_wheel", "rl_wheel", "rr_wheel", "fr_wheel")
_state = {}


def setup(db):
    _state.clear()


def cleanup(db):
    _state.clear()


def _init(db, sim_view):
    # 노드 경로 = <로봇>/steering_wheel_controller/wheel_brake → 로봇 루트에서 Articulation Root(base_link) 찾기
    robot_root = str(db.node.get_prim_path()).rsplit("/", 2)[0]
    view = sim_view.create_articulation_view(robot_root + "/base_link")
    names = list(view.shared_metatype.dof_names)
    _state.clear()
    _state.update(sim_view=sim_view, view=view, idx=np.array([names.index(w) for w in _WHEELS]),
                  rows=np.arange(view.count, dtype=np.int32), still=0.0, engaged=False)


def _set_wheel_stiffness(value, hold_positions=False):
    v, idx, rows = _state["view"], _state["idx"], _state["rows"]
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
    sim_view = SimulationManager.get_physics_sim_view()
    if sim_view is None or not sim_view.is_valid:
        _state.clear()          # Stop 상태: 다음 Play 때 다시 초기화
        db.outputs.brakeEngaged = False
        return True
    if _state.get("sim_view") is not sim_view or not _state["view"].check():
        _init(db, sim_view)

    eps = float(db.inputs.cmdEps or 1e-3)
    cmd_active = (abs(db.inputs.Desired_Linear_Velocity_X) > eps or abs(db.inputs.Desired_Linear_Velocity_Y) > eps
                  or abs(db.inputs.Desired_Angular_Velocity) > eps)
    dt = float(db.inputs.deltaSeconds or 0.0)
    if dt <= 1e-6 or dt > 0.1:
        dt = 1.0 / 60.0

    if cmd_active:
        _state["still"] = 0.0
        if _state["engaged"]:
            _set_wheel_stiffness(0.0)           # 브레이크 해제 → 원본 속도 제어로 주행
            _state["engaged"] = False
    else:
        _state["still"] += dt
        if not _state["engaged"] and _state["still"] >= float(db.inputs.holdTime):
            _set_wheel_stiffness(float(db.inputs.brakeStiffness), hold_positions=True)
            _state["engaged"] = True

    db.outputs.brakeEngaged = _state["engaged"]
    return True
