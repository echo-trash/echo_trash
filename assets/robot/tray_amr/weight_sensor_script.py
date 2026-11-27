"""무게 센서 (OmniGraph ScriptNode 본문) — build_tray_amr.py 가 이 파일 내용을 USD 안에 그대로 넣는다.

원리 (실제 물리 하중 측정, 질량 속성 합산 아님):
- 측정판(sensor_platter)은 하부 본체(sensor_body)와 Fixed Joint(load_cell_joint)로만 연결된 Articulation 링크다.
- 바구니와 그 안의 쓰레기가 누르는 힘은 전부 측정판 → load_cell_joint 를 거쳐 본체로 전달된다.
- PhysX 가 매 스텝 계산하는 이 관절의 반력(link incoming joint force, 측정판 링크 기준 6축 힘)을 읽어
  월드 수직 성분 F_z(N) 을 구한다 → 순수 쓰레기 질량 = F_z / g - 영점 질량(바구니 + 측정판).

영점(Tare): 측정값으로 자동 영점을 잡지 않는다 (쓰레기가 든 채 Play 해도 0 으로 바뀌면 안 되므로).
           tareMassKg 입력값(빌드 시 USD 질량으로 계산)을 쓰고, 테스트에서 빈 상태 측정값과 일치하는지 검증한다.

출력 토픽 (ROS 2):
- <ns>/bin_weight (std_msgs/Float32) : 순수 쓰레기 무게 kg (필터 적용)
- <ns>/bin_full   (std_msgs/Bool)    : 만재 여부 (히스테리시스, 안정 상태에서만 상태 변경)
- itemAddedTopic  (std_msgs/Bool)    : 안정 측정값이 itemAddedMinKg 이상 늘면 true 1회 (ICD /echo_trash/tray_item_added)

⚠ ScriptNode 이름 규칙 (Arm WORKLOG 14번): 모든 ScriptNode 가 전역 이름 공간 하나를 같이 쓴다
  → 전역 이름은 `_ws_` 접두어, 상태는 노드 경로별 dict (Tray 가 여러 대여도 섞이지 않게)
"""
import collections

import numpy as np
from isaacsim.core.simulation_manager import SimulationManager

_ws_phys = globals().get("_ws_phys", {})   # 노드 경로 → 물리 뷰·필터 상태 (Stop 하면 초기화)
_ws_ros = globals().get("_ws_ros", {})     # 노드 경로 → rclpy 노드 (한 번 만들고 유지)
_ws_own = globals().get("_ws_own", {})     # 공유 뷰 무효 시 직접 만든 물리 뷰 (공용)


def _ws_key(db):
    return str(db.node.get_prim_path())


def setup(db):
    _ws_phys.pop(_ws_key(db), None)


def cleanup(db):
    _ws_phys.pop(_ws_key(db), None)
    _ros = _ws_ros.pop(_ws_key(db), None) or {}
    node = _ros.get("node")
    if node is not None:
        try:
            node.destroy_node()
            _ros["context"].shutdown()
        except Exception:
            pass


def _ws_init_ros(db, _ros):
    # Isaac 내부 rclpy 사용, 다른 코드의 기본 context 와 섞이지 않게 전용 context
    import rclpy  # noqa: F401
    from rclpy.context import Context
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, Float32

    ctx = Context()
    ctx.init()
    ns = str(db.inputs.nodeNamespace or "")
    node = rclpy.create_node("weight_sensor", namespace=ns, context=ctx)
    # bin_full 은 상태값 → 늦게 켠 구독자도 마지막 값을 받도록 TRANSIENT_LOCAL
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    _ros.update(context=ctx, node=node, Bool=Bool, Float32=Float32,
                pub_w=node.create_publisher(Float32, str(db.inputs.weightTopic), 10),
                pub_full=node.create_publisher(Bool, str(db.inputs.fullTopic), latched),
                pub_add=node.create_publisher(Bool, str(db.inputs.itemAddedTopic), 10))


def _ws_init_view(sim_view, db, _st):
    # 노드 경로 = <로봇 루트>/ROS_Sensors/WeightSensor → 로봇 루트 기준 상대경로로 찾는다
    #  (절대경로를 넣으면 /World/tray_amr 처럼 다른 위치에 참조했을 때 못 찾음)
    robot_root = _ws_key(db).rsplit("/", 2)[0]
    view = sim_view.create_articulation_view(f"{robot_root}/{db.inputs.articulationLink}")
    if view is None or getattr(view, "_backend", None) is None:
        raise RuntimeError(f"[weight_sensor] Articulation 을 찾지 못함: {robot_root}/{db.inputs.articulationLink}")
    names = list(view.shared_metatype.link_names)
    link = str(db.inputs.platterLink)
    if link not in names:
        raise RuntimeError(f"[weight_sensor] 링크 '{link}' 가 Articulation 에 없음: {names}")
    # 물리 뷰만 교체. 필터·만재·기준선은 유지 (봉투 디스폰으로 뷰가 다시 만들어져도 측정이 이어지게)
    _st.update(sim_view=sim_view, view=view, idx=names.index(link))
    for k, v in (("t", 0.0), ("filt", None), ("hist", collections.deque()), ("full", False),
                 ("baseline", None), ("last_pub", -1e9), ("published_full", None)):
        _st.setdefault(k, v)


def _ws_get_sim_view():
    """물리 텐서 뷰. 재생 중 prim 삭제(봉투 디스폰 등)로 Isaac 공유 뷰가 무효화되면 직접 새로 만든다.
    (공유 뷰는 다음 Play 전까지 다시 만들어지지 않아, 그대로 쓰면 측정값이 마지막 값에서 굳는다 — WORKLOG 참조)"""
    sv = SimulationManager.get_physics_sim_view()
    if sv is not None and sv.is_valid:
        return sv
    import omni.timeline
    if not omni.timeline.get_timeline_interface().is_playing():
        return None
    own = _ws_own.get("view")
    if own is None or not own.is_valid:
        import omni.physics.tensors as pt
        import omni.usd
        own = pt.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id())
        own.set_subspace_roots("/")
        print(f"[ws] 공유 물리 뷰 무효 → 직접 생성 (shared={sv}, valid={getattr(sv, 'is_valid', None)})", flush=True)
        _ws_own["view"] = own
    return own


def _ws_quat_rotate(q_xyzw, v):
    x, y, z, w = q_xyzw
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _ws_read_vertical_force(db, _st):
    """측정판 링크로 들어오는 관절 반력 → 월드 수직 성분 (N, 위 방향 +)"""
    v, i = _st["view"], _st["idx"]
    f = v.get_link_incoming_joint_force().reshape(v.count, v.max_links, 6)[0, i, :3]
    # 힘은 측정판 링크(=관절 child 프레임) 좌표 → 링크 자세로 월드 좌표 변환 (차체가 기울어도 수직 하중만 사용)
    q = v.get_link_transforms().reshape(v.count, v.max_links, 7)[0, i, 3:7]
    f_world = _ws_quat_rotate(q, np.asarray(f, dtype=float))
    return float(db.inputs.forceSign) * float(f_world[2])


def compute(db):
    key = _ws_key(db)
    _ros = _ws_ros.setdefault(key, {})
    if "node" not in _ros:
        _ws_init_ros(db, _ros)
    sim_view = _ws_get_sim_view()
    if sim_view is None:
        _ws_phys.pop(key, None)   # Stop 상태 → 다음 Play 때 다시 초기화
        return True
    _st = _ws_phys.setdefault(key, {})
    if _st.get("sim_view") is not sim_view or not _st["view"].check():
        _ws_init_view(sim_view, db, _st)

    dt = float(db.inputs.deltaSeconds or 0.0)
    if dt <= 1e-6 or dt > 0.1:
        dt = 1.0 / 60.0
    _st["t"] += dt
    t = _st["t"]
    g = float(db.inputs.gravity)

    load_n = _ws_read_vertical_force(db, _st)
    total_kg = load_n / g                               # 측정판 위 전체 질량 (바구니 + 측정판 + 쓰레기)
    raw_kg = total_kg - float(db.inputs.tareMassKg)     # 영점 보정 → 순수 쓰레기
    over_range = total_kg > float(db.inputs.rangeMaxKg)
    raw_kg = min(raw_kg, float(db.inputs.rangeMaxKg) - float(db.inputs.tareMassKg))   # 측정 범위 포화

    # 저역통과 필터 (주행 중 진동·접촉 튐 완화)
    tau = float(db.inputs.filterTau)
    a = dt / (tau + dt) if tau > 0 else 1.0
    _st["filt"] = raw_kg if _st["filt"] is None else _st["filt"] + a * (raw_kg - _st["filt"])
    w = _st["filt"]

    # 안정 판정: 최근 stableWindow 초 동안 변동폭이 stableBand 이내
    hist = _st["hist"]
    hist.append((t, w))
    while hist and hist[0][0] < t - float(db.inputs.stableWindow):
        hist.popleft()
    vals = [h[1] for h in hist]
    stable = (hist[-1][0] - hist[0][0] >= 0.9 * float(db.inputs.stableWindow)) and (max(vals) - min(vals) <= float(db.inputs.stableBand))

    # 만재 판단 (히스테리시스 + 안정 상태에서만 변경 → 노이즈로 깜빡이지 않음)
    th, hy = float(db.inputs.fullThresholdKg), float(db.inputs.fullHysteresisKg)
    if stable:
        if not _st["full"] and w >= th:
            _st["full"] = True
        elif _st["full"] and w < th - hy:
            _st["full"] = False
        # 적재 감지: 안정값이 기준선보다 itemAddedMinKg 이상 증가 → true 1회
        if _st["baseline"] is None:
            _st["baseline"] = w            # 첫 안정값 (재시작 시 이미 든 쓰레기는 '새 적재'로 세지 않음)
        elif w >= _st["baseline"] + float(db.inputs.itemAddedMinKg):
            m = _ros["Bool"](); m.data = True
            _ros["pub_add"].publish(m)
            _st["baseline"] = w
        elif w < _st["baseline"] - float(db.inputs.itemAddedMinKg):
            _st["baseline"] = w            # 하차·제거 → 기준선 낮춤

    # 발행 (publishRateHz), bin_full 은 값이 바뀔 때도 즉시 발행
    if t - _st["last_pub"] >= 1.0 / float(db.inputs.publishRateHz) or _st["published_full"] != _st["full"]:
        m = _ros["Float32"](); m.data = float(w)
        _ros["pub_w"].publish(m)
        m = _ros["Bool"](); m.data = bool(_st["full"])
        _ros["pub_full"].publish(m)
        _st["last_pub"], _st["published_full"] = t, _st["full"]

    db.outputs.weightKg = float(w)
    db.outputs.rawLoadN = float(load_n)
    db.outputs.full = bool(_st["full"])
    db.outputs.stable = bool(stable)
    db.outputs.overRange = bool(over_range)
    return True
