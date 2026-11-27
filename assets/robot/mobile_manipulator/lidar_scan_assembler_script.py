"""LiDAR 스캔 조립기 (OmniGraph ScriptNode 본문) — build_robot.py 가 이 파일 내용을 USD 안에 그대로 넣는다.

왜 필요한가: Isaac Sim 5.1 의 RTX LiDAR → LaserScan 변환(FlatScan)이 RPLIDAR S2E(10 Hz, 1회전 3200빔)에서
60° 구간이 통째로 빠지거나 빗살 모양으로 빔이 빠진다 (WORKLOG 8번). 반면 같은 센서의 프레임별 점군
(point_cloud)은 매 프레임 60° 분량이 빠짐없이 나온다.
→ 프레임별 점군(/arm_robot/scan_points)을 받아 방위각 칸(bin)에 채워 1회전마다 LaserScan(/arm_robot/scan)을 직접 만든다.

동작:
- 점군의 각 점 (x, y) → 거리 r, 방위각 θ → θ 칸에 r 기록 (같은 칸에 여러 점이면 가까운 값)
- 1회전 주기(1/scanRateHz)마다 최근 1.5 회전 안에 갱신된 칸만 담아 발행, 나머지는 inf (반사 없음)
- 시간은 점군 메시지의 시뮬레이션 시간 스탬프를 그대로 사용 (/clock 과 일치)
- Stop → Play 로 시간이 되돌아가면 칸을 비우고 새로 시작

⚠ ScriptNode 이름 규칙 (WORKLOG 14번): 모든 ScriptNode 가 전역 이름 공간 하나를 같이 쓴다
  → 전역 이름은 `_ls_` 접두어, 상태는 노드 경로별 dict (Arm·Tray 처럼 LiDAR 가 여러 대여도 섞이지 않게)
"""
import numpy as np

_ls_states = globals().get("_ls_states", {})


def setup(db):
    pass


def cleanup(db):
    _st = _ls_states.pop(str(db.node.get_prim_path()), None) or {}
    node = _st.get("node")
    if node is not None:
        try:
            _st["executor"].remove_node(node)
            node.destroy_node()
            _st["context"].shutdown()
        except Exception:
            pass


def _ls_xy_from_cloud(msg):
    """PointCloud2 → (N, 2) float32 x, y (필드 오프셋을 읽어 numpy 로 바로 변환)"""
    off = {f.name: f.offset for f in msg.fields}
    if "x" not in off or "y" not in off or msg.point_step == 0:
        return np.zeros((0, 2), dtype=np.float32)
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(-1, msg.point_step)
    x = raw[:, off["x"]:off["x"] + 4].copy().view(np.float32).ravel()
    y = raw[:, off["y"]:off["y"] + 4].copy().view(np.float32).ravel()
    return np.stack([x, y], axis=1)


def _ls_init(db, _st):
    # Isaac 내부 rclpy 를 쓰되, 다른 코드(테스트 스크립트 등)의 기본 context 와 섞이지 않게 전용 context 사용
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan, PointCloud2

    ctx = Context()
    ctx.init()
    ns = str(db.inputs.nodeNamespace or "")
    node = rclpy.create_node("lidar_scan_assembler", namespace=ns, context=ctx)
    ex = SingleThreadedExecutor(context=ctx)
    ex.add_node(node)
    n_bins = int(db.inputs.numBins)
    _st.update(context=ctx, node=node, executor=ex, LaserScan=LaserScan, n=n_bins,
               ranges=np.full(n_bins, np.inf, dtype=np.float32), stamp=np.full(n_bins, -1e9),
               last_pub=None, last_t=None)
    # 발행은 RELIABLE: rviz(기본 RELIABLE 구독)와 Nav2(BEST_EFFORT 구독) 모두 연결됨.
    # BEST_EFFORT 로 발행하면 RELIABLE 구독자(rviz 기본값)와 QoS 불일치로 연결되지 않는다.
    _st["pub"] = node.create_publisher(LaserScan, str(db.inputs.outputTopic), 10)
    node.create_subscription(PointCloud2, str(db.inputs.inputTopic), lambda m, _st=_st: _ls_on_cloud(db, _st, m), qos_profile_sensor_data)


def _ls_on_cloud(db, _st, msg):
    t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    if _st["last_t"] is not None and t + 1e-6 < _st["last_t"]:
        # Stop → Play: 시뮬레이션 시간이 되돌아감 → 이전 스캔 버리기
        _st["ranges"][:] = np.inf
        _st["stamp"][:] = -1e9
        _st["last_pub"] = None
    _st["last_t"] = t

    xy = _ls_xy_from_cloud(msg)
    if len(xy):
        r = np.hypot(xy[:, 0], xy[:, 1])
        ok = np.isfinite(r) & (r >= float(db.inputs.rangeMin)) & (r <= float(db.inputs.rangeMax))
        r, xy = r[ok], xy[ok]
        n = _st["n"]
        # S2E 빔 방위각은 정확히 칸 경계(−π + i·0.1125°)에 놓인다 → 내림(floor)이면 부동소수 오차로
        # 옆 칸으로 밀려 빗살 모양 빈 칸이 생김. 반올림으로 빔 하나 = 칸 하나 (칸 i 각도 = angle_min + i·inc)
        idx = np.rint((np.arctan2(xy[:, 1], xy[:, 0]) + np.pi) / (2 * np.pi) * n).astype(int) % n
        # 이번 메시지에서 새로 채우는 칸은 이전 값 대신 이번 값 중 최솟값
        fresh = np.full(n, np.inf, dtype=np.float32)
        np.minimum.at(fresh, idx, r.astype(np.float32))
        hit = np.isfinite(fresh)
        _st["ranges"][hit] = fresh[hit]
        _st["stamp"][hit] = t

    period = 1.0 / float(db.inputs.scanRateHz)
    if _st["last_pub"] is None:
        _st["last_pub"] = t
        return
    if t - _st["last_pub"] >= period - 1e-6:
        _ls_publish(db, _st, msg.header.stamp, t, period)
        _st["last_pub"] = t


def _ls_publish(db, _st, stamp, t, period):
    n = _st["n"]
    m = _st["LaserScan"]()
    m.header.stamp = stamp
    m.header.frame_id = str(db.inputs.frameId)
    m.angle_min = float(-np.pi)
    m.angle_increment = float(2 * np.pi / n)
    m.angle_max = float(-np.pi + (n - 1) * m.angle_increment)
    m.time_increment = float(period / n)
    m.scan_time = float(period)
    m.range_min = float(db.inputs.rangeMin)
    m.range_max = float(db.inputs.rangeMax)
    fresh = _st["stamp"] > t - 1.5 * period      # 최근 1.5 회전 안에 갱신된 칸만 유효
    out = np.where(fresh, _st["ranges"], np.inf).astype(np.float32)
    m.ranges = out.tolist()
    _st["pub"].publish(m)


def compute(db):
    _st = _ls_states.setdefault(str(db.node.get_prim_path()), {})
    if "node" not in _st:
        _ls_init(db, _st)
    # 매 tick 마다 도착한 점군 메시지를 처리 (블로킹 없음)
    for _ in range(8):
        _st["executor"].spin_once(timeout_sec=0.0)
    return True
