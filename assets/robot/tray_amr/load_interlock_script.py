"""적재 한도 인터록 (OmniGraph ScriptNode 본문) — build_tray_amr.py 가 이 파일 내용을 USD 안에 그대로 넣는다.

왜 필요한가: 만재(무게 센서 full = True, 기본 14 kg 이상)인데 Nav2·teleop 이 계속 cmd_vel 을 보내면
무거운 채로 복도를 돌아다니게 된다. 1차 정책은 '한도 넘으면 정지' (나중에 '시작 위치로 복귀'로 바꿀 예정).

동작:
- 같은 로봇의 무게 센서 노드(<로봇>/ROS_Sensors/WeightSensor) 출력 full 을 매 tick 읽는다
- full = True 이면 cmd_vel(vx, vy, wz) 을 0 으로 바꿔 원본 조향 컨트롤러·브레이크로 넘김 → 멈추고 브레이크 걸림
- full 이 풀리면(하차, 13.5 kg 미만) 다시 그대로 통과
- 무게 센서가 아직 값을 안 냈거나 못 찾으면 '막지 않음' (센서 고장으로 로봇이 영영 못 움직이는 것 방지, 경고 1회)

입력: Linear_X/Y, Angular_Z (cmd_vel 타임아웃 노드 출력), weightNode (로봇 루트 기준 무게 센서 노드 경로), enabled
출력: Linear_X/Y, Angular_Z, blocked

⚠ ScriptNode 이름 규칙 (Arm WORKLOG 14번): 전역 이름은 `_li_` 접두어, 상태는 노드 경로별
"""
import omni.graph.core as og

_li_states = globals().get("_li_states", {})


def setup(db):
    _li_states.pop(str(db.node.get_prim_path()), None)


def cleanup(db):
    _li_states.pop(str(db.node.get_prim_path()), None)


def compute(db):
    key = str(db.node.get_prim_path())
    st = _li_states.setdefault(key, {})
    blocked = False
    if db.inputs.enabled:
        if "attr" not in st:
            robot_root = key.rsplit("/", 2)[0]          # <로봇>/steering_wheel_controller/load_interlock
            path = f"{robot_root}/{db.inputs.weightNode}.outputs:full"
            try:
                st["attr"] = og.Controller.attribute(path)
            except Exception:
                st["attr"] = None
                print(f"[load_interlock] 무게 센서 출력 {path} 을 찾지 못함 → 인터록 없이 통과", flush=True)
        if st["attr"] is not None:
            try:
                blocked = bool(st["attr"].get())
            except Exception:
                blocked = False
    if blocked != st.get("last"):
        if blocked:
            print("[load_interlock] 적재 한도 초과 (bin_full) → 주행 명령 차단", flush=True)
        elif "last" in st:
            print("[load_interlock] 한도 해제 → 주행 명령 통과", flush=True)
        st["last"] = blocked
    db.outputs.Linear_X = 0.0 if blocked else db.inputs.Linear_X
    db.outputs.Linear_Y = 0.0 if blocked else db.inputs.Linear_Y
    db.outputs.Angular_Z = 0.0 if blocked else db.inputs.Angular_Z
    db.outputs.blocked = blocked
    return True
