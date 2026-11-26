"""cmd_vel 타임아웃 (OmniGraph ScriptNode 본문) — build_robot.py 가 이 파일 내용을 USD 안에 그대로 넣는다.

왜 필요한가: Isaac 의 cmd_vel 수신 노드(ROS2SubscribeTwist)는 마지막 메시지를 계속 유지한다.
발행 쪽(Nav2, teleop)이 0 을 보내지 않고 끊기면 로봇이 마지막 속도로 계속 달린다 (WORKLOG 10번).

동작:
- 수신 노드가 메시지를 받을 때마다 Counter 노드가 1씩 올라간다 → 이 값이 바뀌면 '새 메시지 도착'
- 마지막 메시지 후 timeout 초가 지나면 출력 속도를 0 으로 → 원본 4륜 조향 컨트롤러가 정지, 이어서 정지 브레이크가 걸림
- 메시지가 다시 오면 즉시 원래 값을 통과

입력: Linear_X/Y, Angular_Z (수신 값), msgCount (Counter 출력), deltaSeconds, timeout(s)
출력: Linear_X/Y, Angular_Z (안전 처리된 값), timedOut
"""

_state = {}


def setup(db):
    _state.clear()


def cleanup(db):
    _state.clear()


def compute(db):
    dt = float(db.inputs.deltaSeconds or 0.0)
    if dt <= 1e-6 or dt > 0.1:
        dt = 1.0 / 60.0
    count = int(db.inputs.msgCount)
    if _state.get("count") != count:
        # 새 메시지 도착 (Play 직후 첫 프레임도 여기로 → 아래에서 timeout 미만이면 통과)
        _state["count"] = count
        _state["age"] = 0.0 if "count_seen" in _state else float(db.inputs.timeout)  # Play 전에 남은 값은 믿지 않음
        _state["count_seen"] = True
    else:
        _state["age"] = _state.get("age", 0.0) + dt

    timed_out = _state["age"] >= float(db.inputs.timeout)
    db.outputs.Linear_X = 0.0 if timed_out else db.inputs.Linear_X
    db.outputs.Linear_Y = 0.0 if timed_out else db.inputs.Linear_Y
    db.outputs.Angular_Z = 0.0 if timed_out else db.inputs.Angular_Z
    db.outputs.timedOut = timed_out
    return True
