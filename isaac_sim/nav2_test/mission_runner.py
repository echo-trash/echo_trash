"""전체 수거 미션 (Part 2 코디네이터 역할을 흉내 내는 검증용, 11-30 jhk).

  0 대기(엘리베이터 앞) → 호출(/echo_trash/call_room) → 1 출동(Arm 앞장 Nav2, Tray 따라옴)
  → 2 문 앞 일렬 정차 → 4 옆 파지·적재 → 5 무게 확인 → (14 kg 미만 + 남은 호출) 2 로 반복
  → 6 복귀: 만차 또는 호출 끝 → Tray 앞장(지나온 길 되짚기), Arm 이 따라옴 → 7 시작 위치

방문 순서 = 문 번호 내림차순 (3 → 2 → 1 = 엘리베이터에서 가까운 순). 새 호출이 오면 남은 큐를 다시 정렬하고,
이동 중인 문보다 번호가 큰 문이 호출되면 Nav2 목표를 바꿔 그 문부터 감 (정차해서 집는 중이면 끝까지 마침).

필요한 것 (모두 같은 ROS_DOMAIN_ID):
  Isaac(8227): setup_scene.py → nav_spawn_bag.py (봉투 3개) → Play
  nav2_test.launch.py map:=maps/corridor.yaml nav2_params:=nav2_params_omni.yaml
  tray_follower.py
실행:
  python3 isaac_sim/nav2_test/mission_runner.py            # 호출 대기
  ros2 topic pub --once /echo_trash/call_room std_msgs/msg/Int32 "{data: 1}"   # 1 / 101 → 문1
  python3 isaac_sim/nav2_test/mission_runner.py --doors 1 3 2   # 시작하자마자 호출 3개 (순서는 자동 정렬)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import rclpy
import rclpy.parameter
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, Int32, String

sys.path.insert(0, str(Path(__file__).resolve().parent))
from go_to_bag import (DOCK_GAP_M, DOCK_GAP_TOL_M, DOCK_STILL_S, DOCK_STILL_V, ISAAC_HOST, ISAAC_PORT, MAP_FRAME,  # noqa: E402
                       NAV_ACTION, PICK_SCRIPT, TARGET_JSON, _spawn, world_to_map)
import socket  # noqa: E402

# ---------------------------------------------------------------------------
# 설정 상수 (m, s, kg) — 토픽 이름은 ICD 기준
# ---------------------------------------------------------------------------
TOPIC_CALL_ROOM = "/echo_trash/call_room"          # ICD: std_msgs/Int32 (호수). 1~3 또는 101~103 → 문 번호
TOPIC_FOLLOW_MODE = "/echo_trash/follow_mode"      # 검증용 내부 토픽 (tray_follower 역할 전환)
TOPIC_BIN_WEIGHT = "/tray_robot/bin_weight"        # ⚠ ICD 미기재 (tray_config 임시 이름)
TOPIC_BIN_FULL = "/tray_robot/bin_full"            # ⚠ ICD 미기재
DOOR_NAMES = {1: "Door_1_North", 2: "Door_2_South", 3: "Door_3_West"}
FULL_KG = 14.0                 # tray_config.FULL_THRESHOLD_KG 와 같음 (bin_full 토픽이 없을 때 대비)
LOAD_OK_DELTA_KG = 2.0         # 파지 전보다 이만큼 늘면 적재 성공으로 판단
QUEUE_IDLE_S = 5.0             # 큐가 비면 이만큼 새 호출을 기다렸다가 복귀 (시뮬 시간)
PICK_POLL_S = 2.0              # 파지 진행 확인 주기
PICK_TIMEOUT_S = 240.0         # 파지 한 번 최대 시간 (시뮬)
DOCK_TIMEOUT_S = 120.0
# 복귀 (Tray 앞장, 지나온 길 되짚기)
RET_V = 0.30                   # Tray 복귀 속도
RET_LOOKAHEAD_M = 0.40
RET_END_TOL_M = 0.10
RET_FRONT_STOP_M = 0.35
PATH_STEP_M = 0.05
# 재배치 (11-30 사용자 승인): 못 잡거나 문·벽에 닿으면 파지 스크립트가 팔을 풀고 접은 뒤 '옮길 자리'를 줌
#   → Arm 을 회전 없이 옮김 (Tray 따라가기 켬 → 다시 일렬) → Tray 붙은 것 확인 → 같은 문 재파지
MAX_REPOS = 3                  # 문 하나당 재배치 최대 횟수 (넘으면 관리자 알림 → 다음 문)
REPOS_V = 0.10                 # 재배치 이동 속도 (m/s)
REPOS_TOL_M = 0.02
REPOS_TIMEOUT_S = 40.0
REPOS_FRONT_STOP_M = 0.25      # Arm 라이다: 진행 방향 이 거리 안 장애물이면 정지
INTERLOCK_ATTR = "/World/tray_amr/steering_wheel_controller/load_interlock.inputs:enabled"
CTRL_HZ = 10.0


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def send_code(code: str, host: str, port: int, timeout: float = 120.0) -> str:
    """Isaac 코드 소켓으로 파이썬 코드 실행 → 출력 문자열."""
    with socket.create_connection((host, port), timeout=timeout) as sk:
        # 주의 (11-30): 보낸 뒤 shutdown(SHUT_WR) 하면 Isaac 이 코드는 실행하면서 답장을 안 줌 → send_isaac.py 와 똑같이 닫지 않음
        sk.sendall(code.encode("utf-8"))
        buf = b""
        while True:
            ch = sk.recv(65536)
            if not ch:
                break
            buf += ch
    try:
        r = json.loads(buf.decode("utf-8"))
        return f"{r.get('status')}\n{r.get('output', '')}"
    except Exception:
        return buf.decode("utf-8", "replace")


class Mission(Node):
    def __init__(self, initial_doors):
        super().__init__("mission_runner", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
        self.host = self.declare_parameter("isaac_host", ISAAC_HOST).value
        self.port = int(self.declare_parameter("isaac_port", ISAAC_PORT).value)
        self.arm_sp = _spawn("assets/robot/mobile_manipulator/mm_config.py")
        self.tray_sp = _spawn("assets/robot/tray_amr/tray_config.py")
        self.targets = {}
        self._load_targets()

        self.nav = ActionClient(self, NavigateToPose, NAV_ACTION)
        self.pub_mode = self.create_publisher(String, TOPIC_FOLLOW_MODE, 10)
        self.pub_tray = self.create_publisher(Twist, "/tray_robot/cmd_vel", 10)
        self.create_subscription(Int32, TOPIC_CALL_ROOM, self._on_call, 10)
        self.create_subscription(Odometry, "/arm_robot/odom", lambda m: self._on_odom("arm", m), qos_profile_sensor_data)
        self.create_subscription(Odometry, "/tray_robot/odom", lambda m: self._on_odom("tray", m), qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/tray_robot/scan", lambda m: setattr(self, "tray_scan", m), qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/arm_robot/scan", lambda m: setattr(self, "arm_scan", m), qos_profile_sensor_data)
        self.pub_arm = self.create_publisher(Twist, "/arm_robot/cmd_vel", 10)
        self.create_subscription(Float32, TOPIC_BIN_WEIGHT, lambda m: setattr(self, "weight", float(m.data)), 10)
        self.create_subscription(Bool, TOPIC_BIN_FULL, lambda m: setattr(self, "full", bool(m.data)), 10)

        self.pose = {"arm": None, "tray": None}     # (x, y, yaw, v)
        self.weight, self.full, self.tray_scan, self.arm_scan = 0.0, False, None, None
        self.repos_n, self.repos_goal = 0, None
        self.arm_path = []                          # 출발부터 Arm 이 지나간 길 (복귀 때 Tray 가 되짚음)
        self.queue: list[int] = []                  # 남은 문 번호 (항상 내림차순)
        self.cur = None                             # 지금 처리 중인 문 번호
        self.state, self.t_state = "IDLE", 0.0
        self.goal_handle = self.goal_fut = self.res_fut = None
        self.loaded = 0                             # 적재 성공 수 (= 다음 투입 자리 번호)
        self.w_before = 0.0
        self.history = []
        self.idle_since = None
        self.ret_i = None
        self.still_since = None
        self._last_log = 0.0
        self.pending = list(initial_doors)
        self.create_timer(1.0 / CTRL_HZ, self._tick)
        self.get_logger().info(f"미션 대기: 호출 {TOPIC_CALL_ROOM} (봉투 있는 문: {sorted(self.targets)})")

    # --- 입력 ----------------------------------------------------------------
    def _load_targets(self):
        if TARGET_JSON.is_file():
            t = json.loads(TARGET_JSON.read_text(encoding="utf-8"))
            for name, v in t.get("doors", {t["door"]: t}).items():
                self.targets[int(v.get("door_num", name.split("_")[1]))] = v

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, who, m):
        sp = self.arm_sp if who == "arm" else self.tray_sp
        c, s = math.cos(math.radians(sp[2])), math.sin(math.radians(sp[2]))
        px, py = m.pose.pose.position.x, m.pose.pose.position.y
        x, y = sp[0] + c * px - s * py, sp[1] + s * px + c * py
        self.pose[who] = (x, y, _wrap(math.radians(sp[2]) + _yaw(m.pose.pose.orientation)),
                          math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y))
        if who == "arm" and self.state not in ("RETURN", "DONE"):
            if not self.arm_path or math.hypot(x - self.arm_path[-1][0], y - self.arm_path[-1][1]) >= PATH_STEP_M:
                self.arm_path.append((x, y))

    def _on_call(self, msg: Int32):
        self._add_call(int(msg.data))

    def _add_call(self, raw: int):
        door = raw % 100 if raw >= 100 else raw
        if door not in DOOR_NAMES:
            self.get_logger().warn(f"호출 {raw}: 모르는 문"); return
        self._load_targets()
        if door not in self.targets:
            self.get_logger().warn(f"호출 문{door}: 봉투 없음 (nav_spawn_bag 로 놓은 문 {sorted(self.targets)})"); return
        if door == self.cur or door in self.queue:
            return
        if self.state in ("RETURN", "DONE"):
            self.get_logger().warn(f"호출 문{door}: 복귀 중이라 다음 출동 때 처리"); return
        self.queue = sorted(set(self.queue + [door]), reverse=True)     # 내림차순 = 엘리베이터에서 가까운 순
        self.get_logger().info(f"호출 문{door} → 큐 {self.queue} (지금 {self.cur})")
        # 이동 중인데 더 큰 번호(= 먼저 가야 할 문)가 들어오면 목표 변경
        if self.state == "DRIVING" and self.cur is not None and door > self.cur:
            self.get_logger().info(f"  문{door} 이 먼저 → 문{self.cur} 목표 취소, 문{door} 로 변경")
            self.queue = sorted(set(self.queue + [self.cur]), reverse=True)
            self._cancel_nav()
            self._start_next()

    # --- 상태 ----------------------------------------------------------------
    def _set(self, st):
        self.state, self.t_state = st, self._now()
        self.get_logger().info(f"[{st}] 문 {self.cur} / 큐 {self.queue} / 적재 {self.weight:.2f} kg")

    def _mode(self, m):
        self.pub_mode.publish(String(data=m))

    def _cancel_nav(self):
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
        self.goal_handle = self.goal_fut = self.res_fut = None

    def _start_next(self):
        if not self.queue:
            return False
        self.cur = self.queue.pop(0)
        self.repos_n = 0
        g = self.targets[self.cur]["arm_goal_world"]
        mx, my, myaw = world_to_map(g["x"], g["y"], g["yaw_deg"], self.arm_sp)
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = MAP_FRAME
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = mx, my
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
        self._mode("tray_follows_arm")
        self.goal_fut = self.nav.send_goal_async(goal)
        self._set("DRIVING")
        return True

    def _tick(self):
        now = self._now()
        for d in self.pending:
            self._add_call(d)
        self.pending = []
        st = self.state

        if st == "IDLE":
            if self.queue and self.nav.server_is_ready():
                self._start_next()

        elif st == "DRIVING":
            if self.goal_fut is not None and self.goal_fut.done() and self.goal_handle is None:
                self.goal_handle = self.goal_fut.result()
                if not self.goal_handle.accepted:
                    self.get_logger().error("Nav2 목표 거절"); self._after_door(False, "nav_rejected"); return
                self.res_fut = self.goal_handle.get_result_async()
            if self.res_fut is not None and self.res_fut.done():
                status = self.res_fut.result().status
                self.goal_handle = self.res_fut = self.goal_fut = None
                if status == 4:
                    self.still_since = None
                    self._set("DOCKING")
                elif status == 5:      # 취소됨 (더 급한 문으로 바뀜) — 새 목표가 이미 나감
                    pass
                else:
                    self._after_door(False, f"nav_status_{status}")

        elif st == "DOCKING":
            a, t = self.pose["arm"], self.pose["tray"]
            if a and t:
                gap = math.hypot(a[0] - t[0], a[1] - t[1])
                ok = abs(gap - DOCK_GAP_M) < DOCK_GAP_TOL_M and t[3] < DOCK_STILL_V
                self.still_since = (self.still_since or now) if ok else None
                if self.still_since is not None and now - self.still_since >= DOCK_STILL_S:
                    self._start_pick(gap); return
            if now - self.t_state > DOCK_TIMEOUT_S:
                self.get_logger().error("Tray 정렬 시간 초과 → 그대로 파지 시도")
                self._start_pick(-1.0)

        elif st == "PICKING":
            if now - getattr(self, "_last_poll", 0.0) < PICK_POLL_S:
                return
            self._last_poll = now
            try:
                out = send_code("import builtins, json\nS = getattr(builtins, '_m13_state', None) or {}\n"
                                "print('@@' + json.dumps({'done': bool(S.get('done')), 'phase': S.get('phase'), "
                                "'result': S.get('result')}, default=str))\n", self.host, self.port, timeout=10)
                info = json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f"파지 상태 확인 실패 ({e})"); return
            if info["done"]:
                res = info.get("result") or {}
                if res.get("arm_not_stowed"):
                    # 팔을 못 접은 채 멈춤 → 주행하면 팔이 부딪힘. 미션 정지, 사람 확인 필요
                    self.get_logger().error(f"[ADMIN_ALERT] 문{self.cur}: 팔이 접히지 않은 채 정지 ({res.get('message')}) → 미션 정지, 확인 필요")
                    self._set("HALT"); return
                sp = res.get("suggested_base_pose")
                if res.get("need_reposition") and sp and self.repos_n < MAX_REPOS:
                    self.repos_n += 1
                    self.repos_goal = (float(sp["x"]), float(sp["y"]))
                    a = self.pose["arm"]
                    self.get_logger().warn(f"문{self.cur} 재배치 {self.repos_n}/{MAX_REPOS} ({res.get('reposition_reason')}): "
                                           f"Arm ({a[0]:.3f}, {a[1]:.3f}) → ({sp['x']:.3f}, {sp['y']:.3f}), 회전 없이 이동")
                    self._mode("tray_follows_arm")      # 옮기는 동안 Tray 도 따라와 다시 일렬
                    self._set("REPOSITION"); return
                if res.get("need_reposition"):
                    self.get_logger().error(f"문{self.cur} 재배치 {MAX_REPOS}회 넘음")
                gained = self.weight - self.w_before
                ok = gained > LOAD_OK_DELTA_KG
                msg = (info.get("result") or {}).get("message", "")
                self.get_logger().info(f"문{self.cur} 파지 끝: 무게 {self.w_before:.2f} → {self.weight:.2f} kg ({'성공' if ok else '실패'}) {msg}")
                self._after_door(ok, msg)
            elif now - self.t_state > PICK_TIMEOUT_S:
                self._stop_pick()   # 팔이 움직이는 중에 로봇을 출발시키지 않게 먼저 파지 정지
                self._after_door(False, f"pick_timeout (phase {info.get('phase')})")
            else:
                self._log(f"문{self.cur} 파지 중: {info.get('phase')}")

        elif st == "REPOSITION":
            self._drive_reposition(now)

        elif st == "WAIT_CALL":
            if self.queue:
                self._start_next()
            elif now - self.t_state > QUEUE_IDLE_S:
                self._start_return("호출 끝")

        elif st == "RETURN":
            self._drive_return()

    def _drive_reposition(self, now):
        a = self.pose["arm"]
        if a is None:
            return
        ex, ey = self.repos_goal[0] - a[0], self.repos_goal[1] - a[1]
        dist = math.hypot(ex, ey)
        if dist < REPOS_TOL_M or now - self.t_state > REPOS_TIMEOUT_S:
            self.pub_arm.publish(Twist())
            if dist >= REPOS_TOL_M:
                self.get_logger().warn(f"재배치 이동 시간 초과 (남은 {dist:.3f} m) → 이 자리에서 재파지")
            self.get_logger().info(f"재배치 도착 (오차 {dist * 100:.1f} cm) → Tray 다시 붙기 대기")
            self.still_since = None
            self._set("DOCKING"); return
        c, s = math.cos(a[2]), math.sin(a[2])
        bx, by = c * ex + s * ey, -s * ex + c * ey        # 몸 기준 (차 방향은 안 바꿈)
        dir_body = math.atan2(by, bx)
        if self._clear(dir_body, self.arm_scan) < REPOS_FRONT_STOP_M:
            self.pub_arm.publish(Twist()); self._log("재배치: 진행 방향 장애물 → 정지"); return
        sp = max(0.03, min(REPOS_V, 0.8 * dist))
        cmd = Twist()
        cmd.linear.x, cmd.linear.y = sp * bx / dist, sp * by / dist
        self.pub_arm.publish(cmd)

    def _start_pick(self, gap):
        self._mode("off")      # 파지·운반·투입 동안 Tray 고정 (바구니가 움직이면 봉투가 떨어짐)
        self.w_before = self.weight
        door = DOOR_NAMES[self.cur]
        self.get_logger().info(f"문{self.cur} 싣기 시작 (Tray 간격 {gap:.3f} m, 투입 자리 {self.loaded})")
        fp = str(PICK_SCRIPT.resolve())
        code = (f"import builtins\nbuiltins._nav_pick_door = {door!r}\nbuiltins._nav_drop_slot = {self.loaded}\n"
                f"__file__ = {fp!r}\nexec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n")
        try:
            out = send_code(code, self.host, self.port)
        except OSError as e:
            self.get_logger().error(f"Isaac 연결 실패 ({e})"); self._after_door(False, "isaac_socket"); return
        # 에러가 분명할 때만 실패. 답장이 비어도 Isaac 이 실행했을 수 있으므로 파지 상태를 확인하며 기다림 (로봇 출발 금지)
        if "Traceback" in out or out.startswith("error"):
            self.get_logger().error("싣기 시작 실패:\n" + out[-800:]); self._after_door(False, "pick_start_failed"); return
        if "[nav_pick] 접수됨" not in out:
            self.get_logger().warn(f"Isaac 답장 확인 안 됨 → 파지 상태를 보며 대기 (답장: {out[-200:]!r})")
        self._last_poll = self._now()
        self._set("PICKING")

    def _stop_pick(self):
        try:
            send_code("import builtins\nfor k in ('_pick_sub', '_nav_reset_sub', '_nav_reset_upd', '_look_sub'):\n"
                      "    s = getattr(builtins, k, None)\n    if s is not None: s.unsubscribe(); setattr(builtins, k, None)\n"
                      "print('@@stopped')\n", self.host, self.port, timeout=10)
            self.get_logger().warn("파지 시간 초과 → Isaac 파지 정지")
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"파지 정지 실패 ({e})")

    def _after_door(self, ok, why):
        self.history.append({"door": self.cur, "ok": ok, "why": why, "kg": round(self.weight, 2)})
        if ok:
            self.loaded += 1
        else:
            # 재배치 루프는 아직 이 흐름에 안 붙임 → 관리자 알림 문구만 (ICD 합의 후 토픽)
            self.get_logger().error(f"[ADMIN_ALERT] 문{self.cur} 수거 실패 ({why}) → 다음 문으로")
        self.cur = None
        if self.full or self.weight >= FULL_KG:
            self._start_return(f"만재 {self.weight:.2f} kg"); return
        if self.queue:
            self._start_next()
        else:
            self._set("WAIT_CALL")

    # --- 복귀: Tray 앞장 (지나온 길 되짚기), Arm 은 tray_follower 가 Tray 뒤로 붙임 ---------------
    def _start_return(self, why):
        self._cancel_nav()
        self.get_logger().info(f"복귀 시작 ({why}) — Tray 앞장, Arm 따라옴. 기록: {self.history}")
        try:   # 만재 인터록이 Tray cmd_vel 을 막고 있으므로 복귀 동안 끔 (로봇 모델 재빌드 없이 스위치만)
            out = send_code("import omni.graph.core as og\n"
                            f"og.Controller.attribute({INTERLOCK_ATTR!r}).set(False)\n"
                            f"print('@@interlock', og.Controller.attribute({INTERLOCK_ATTR!r}).get())\n", self.host, self.port, timeout=10)
            self.get_logger().info("적재 인터록 끔: " + next((l for l in out.splitlines() if l.startswith("@@")), out[-200:]))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"인터록 끄기 실패 ({e}) → 만재면 Tray 가 안 움직일 수 있음")
        self._mode("arm_follows_tray")
        t = self.pose["tray"]
        # 길 끝(인덱스 0) = Arm 출발점 → 그 너머 Tray 출발점까지 한 칸 더 (도착하면 Arm 이 뒤에 붙어 둘 다 원래 자리 근처)
        self.arm_path.insert(0, (self.tray_sp[0], self.tray_sp[1]))
        # 지나온 길에서 Tray 와 가장 가까운 점부터 출발점(인덱스 0) 쪽으로
        self.ret_i = min(range(len(self.arm_path)), key=lambda i: math.hypot(self.arm_path[i][0] - t[0], self.arm_path[i][1] - t[1])) if self.arm_path and t else 0
        self._set("RETURN")

    def _drive_return(self):
        t, a = self.pose["tray"], self.pose["arm"]
        if t is None or not self.arm_path:
            return
        path = self.arm_path
        # 지나간 점 버리기 + 앞쪽(출발점 방향) lookahead 점 찾기
        while self.ret_i > 0 and math.hypot(path[self.ret_i][0] - t[0], path[self.ret_i][1] - t[1]) < RET_LOOKAHEAD_M:
            self.ret_i -= 1
        end = path[0]
        if math.hypot(end[0] - t[0], end[1] - t[1]) < RET_END_TOL_M:
            self.pub_tray.publish(Twist())
            self.get_logger().info(f"시작 위치 도착 → 미션 끝. 적재 {self.weight:.2f} kg, 기록 {self.history}")
            self._set("DONE"); return
        p = path[self.ret_i]
        dir_body = _wrap(math.atan2(p[1] - t[1], p[0] - t[0]) - t[2])
        if self._clear(dir_body) < RET_FRONT_STOP_M:
            self.pub_tray.publish(Twist()); self._log("복귀: 진행 방향 장애물 → 정지"); return
        sp = min(RET_V, max(0.05, 0.8 * math.hypot(end[0] - t[0], end[1] - t[1])))
        # 차 방향은 그대로 두고 그 방향으로 후진·옆 이동 (4륜 조향, 11-30 사용자 결정: 굳이 돌려서 빼지 않음)
        cmd = Twist()
        cmd.linear.x, cmd.linear.y = sp * math.cos(dir_body), sp * math.sin(dir_body)
        self.pub_tray.publish(cmd)
        self._log(f"복귀 중: 남은 점 {self.ret_i}, Tray ({t[0]:.2f}, {t[1]:.2f})")

    def _clear(self, dir_body, scan=None):
        m, msg = math.inf, (scan if scan is not None else self.tray_scan)
        if msg is None:
            return m
        for i, r in enumerate(msg.ranges):
            if abs(_wrap(msg.angle_min + i * msg.angle_increment - dir_body)) <= math.radians(25) and msg.range_min < r < msg.range_max:
                m = min(m, r)
        return m

    def _log(self, s):
        if self._now() - self._last_log > 3.0:
            self._last_log = self._now()
            self.get_logger().info(s)


def main():
    doors = []
    if "--doors" in sys.argv:
        doors = [int(x) for x in sys.argv[sys.argv.index("--doors") + 1:] if x.isdigit()]
    rclpy.init()
    n = Mission(doors)
    try:
        while rclpy.ok() and n.state != "DONE":
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        n.pub_tray.publish(Twist())
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
