"""전체 수거 미션 (Part 2 코디네이터 역할을 흉내 내는 검증용, 11-30 jhk).

  0 대기(엘리베이터 앞) → 호출(/echo_trash/call_room) → 1 출동(Arm·Tray 둘 다 Nav2, 동시 출발)
  → 2 문 앞 일렬 정차 → 4 파지·적재 → 5 무게 확인 → (14 kg 미만 + 남은 호출) 2 로 반복
  → 6 복귀: 만차 또는 호출 끝 → 둘 다 Nav2 로 각자 시작 자리 (엘리베이터에 가까운 쪽이 앞장) → 7 끝

12-01 변경 (사용자 결정): Tray 따라가기·복귀를 cmd_vel 직접 주행 → Nav2 로.
  - Tray 목표 = Arm 목표 자세 옆 일렬 자리(0.85 m). Arm 과 '동시 출발'하되 간격이 FOLLOW_START_GAP_M 넘을 때 목표 전송,
    Arm 이 아직 가는 중인데 FOLLOW_MIN_GAP_M 보다 가까워지면 Tray 목표 취소(정지) → 벌어지면 다시 전송.
  - 재배치(수 cm 이동)만 예전처럼 Arm cmd_vel 직접 (Nav2 는 목표 허용 오차 8 cm 안이면 안 움직임).

방문 순서 = 문 번호 내림차순 (3 → 2 → 1 = 엘리베이터에서 가까운 순). 새 호출이 오면 남은 큐를 다시 정렬하고,
이동 중인 문보다 번호가 큰 문이 호출되면 Nav2 목표를 바꿔 그 문부터 감 (정차해서 집는 중이면 끝까지 마침).

필요한 것 (모두 같은 ROS_DOMAIN_ID):
  Isaac(8227): setup_scene.py → nav_spawn_bag.py (봉투 3개) → Play
  ros2 launch isaac_sim/nav2_test/nav2_dual.launch.py map:=maps/corridor.yaml   (Nav2 두 벌: /arm_robot, /tray_robot)
  ⚠ tray_follower.py 는 켜지 않음 (Tray 를 Nav2 가 몲)
  복귀 후 엘리베이터 → B1 쓰레기실 배출 → 2층 시작 자리 (12-01, 끄려면 --no-elevator, 이것만 시험: --elevator-only):
    Isaac 에 맵 changro_map(엘리베이터 포함, add_elevator.py) + 팀원 second_floor/ 필요. 엘리베이터는 elevator_robot.py(로봇 전용 운행)
실행:
  python3 isaac_sim/nav2_test/mission_runner.py            # 호출 대기
  ros2 topic pub --once /echo_trash/call_room std_msgs/msg/Int32 "{data: 1}"   # 1 / 101 → 문1
  python3 isaac_sim/nav2_test/mission_runner.py --doors 1 3 2   # 시작하자마자 호출 3개 (순서는 자동 정렬)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import rclpy
import rclpy.parameter
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, Int32, String

sys.path.insert(0, str(Path(__file__).resolve().parent))
from go_to_bag import (DOCK_GAP_M, DOCK_GAP_TOL_M, DOCK_STILL_S, DOCK_STILL_V, ISAAC_HOST, ISAAC_PORT, MAP_FRAME,  # noqa: E402
                       PICK_SCRIPT, TARGET_JSON, _spawn, world_to_map)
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
# Nav2 두 벌 (nav2_dual.launch.py, 로봇별 네임스페이스)
NAV_ACTION = {"arm": "/arm_robot/navigate_to_pose", "tray": "/tray_robot/navigate_to_pose"}
MAP_YAML = Path(__file__).resolve().parent / "maps/corridor.yaml"   # 일렬 자리가 벽 안인지 확인용 (Nav2 와 같은 지도)
# 동시 출발 간격 유지 (12-01 사용자 결정 2-B). 중심-중심 직선 거리
FOLLOW_START_GAP_M = 1.30      # 앞장과 이보다 멀어지면 따라오는 로봇 목표 전송 (출발)
FOLLOW_MIN_GAP_M = 1.00        # 앞장이 아직 가는 중인데 이보다 가까우면 따라오는 로봇 목표 취소 (정지)
FOLLOW_RESEND_M = 0.05         # 일렬 자리가 이만큼 바뀌면 목표 다시 전송 (Arm 실제 정차 위치 반영)
NAV_RETRY_MAX = 2              # Nav2 실패 시 같은 목표 재시도 횟수
NAV_RETRY_WAIT_S = 2.0
# Nav2 + cmd_vel 섞어 쓰기 (12-01 사용자 제안): 먼 길은 Nav2, Arm 옆 마지막 정렬만 cmd_vel 직접
#   Nav2 는 장애물(Arm) 바로 옆으로 붙을 때 팽창 구역 때문에 머뭇거림 (순수 Nav2 시험: 정렬 20~38 s, 오차 최대 6.5 cm)
STAGE_BACK_M = 0.40            # Tray Nav2 목표 = 일렬 자리에서 Arm 반대쪽으로 이만큼 뒤 (대기점)
DIRECT_DOCK_M = 0.60           # Arm 이 섰을 때 Tray 가 일렬 자리에서 이 안이면 Nav2 없이 바로 cmd_vel 정렬 (재배치 후 등)
FINE_FALLBACK_M = 1.20         # 대기점 Nav2 가 실패해도 이 안이면 cmd_vel 정렬 시도
FINE_POS_TOL_M = 0.02
FINE_YAW_TOL_RAD = math.radians(2.0)
FINE_V_MAX = 0.20              # 명령 속도 (Tray 실제 속도는 명령의 ~절반, 11-27 미해결)
FINE_V_MIN = 0.05              # 조향 스크립트가 0.03 m/s 미만 반전은 무시 → 최소 속도
FINE_W_MAX = 0.40
FINE_MIN_GAP_M = 0.78          # Arm 과 중심 거리 이보다 가까우면 물러남 (차체 길이 0.80 기준)
FINE_TIMEOUT_S = 40.0
# 엘리베이터 → B1 배출 (12-01 사용자): 탑승·하차·B1 이동은 cmd_vel (문 폭 0.9 m vs 차체 0.54 m, 지도에 엘리베이터 없음, 경로 고정)
ELEV_SCRIPT = Path(__file__).resolve().parents[2] / "assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py"
ELEV_X = -5.967                # 엘리베이터 문·카 가운데 x (팀원 second_floor 와 같음)
ARM_IN_CAR_Y, TRAY_IN_CAR_Y = 4.56, 5.30   # 카 안 자리 (yaw 180, 팀원 nov_30 과 같음). Tray 가 안쪽 → 먼저 타고 나중에 내림
CAR_EXIT_Y = 3.40              # B1: 카에서 나와 이만큼까지 직진 후 쓰레기통 쪽으로
ARM_B1_FINAL = (-3.785, 1.850, 90.0)       # B1 초록 쓰레기통 앞 (팀원 nov_30 ARM_FINAL / TRAY_FINAL)
TRAY_B1_FINAL = (-3.855, 2.780, 90.0)
# 12-01 C안 (덤프트럭식 배출, 기본): 팔이 바구니 봉투에 안 닿음 (0.85~1.14 m) → Tray 가 쓰레기통 서쪽 벽에 뒤를 붙이고 바구니를 기울여 쏟음
#   Tray 뒤 끝 = 중심 + 0.394 m (방향 180° 라 뒤가 +x). 쓰레기통 서쪽 벽 바깥 x -3.375 → 3 cm 띄움
#   Arm 은 할 일 없음 → Tray 지나가는 길(엘리베이터 → 쓰레기통 대각선)에서 비켜 북쪽에 대기 (방향 180 그대로 = 제자리 회전 없음)
TRAY_B1_DUMP = (-3.800, 1.850, 180.0)
ARM_B1_PARK = (-3.800, 3.050, 180.0)
ARM_DUMP = "--arm-dump" in sys.argv      # 예전 방식(팀원 팔 투입)으로 시험할 때만
GOTO_V_MAX = 0.25              # cmd_vel 이동 명령 최대 (Tray 실제는 ~절반)
GOTO_W_MAX = 0.40
GOTO_WP_TOL_M = 0.04           # 중간 점
GOTO_END_TOL_M = 0.02          # 마지막 점 (문 양옆 여유 5 cm)
GOTO_END_YAW_TOL = math.radians(2.0)
# 12-01 시험: Tray 가 문 통과 중 18° 틀어져 문짝에 끼임 (틀어지면 차 폭이 0.93 m > 문 0.88 m)
#   → 점마다 멈춰 2 cm / 2° 로 맞추고, 방향이 3° 넘게 틀어지면 이동 멈추고 회전부터
# 12-01 시험 6: Tray 가 10° 근처에서 '이동+회전 동시' 명령 → 오히려 멀어짐 (2.23 → 2.32 m, 방향 -9.8° 그대로).
#   4륜 조향(Ranger)은 옆걸음과 회전을 한 명령에 섞으면 원하는 대로 안 감 → 회전과 이동을 '따로' (히스테리시스):
#   방향 오차 > GOTO_ROT_ENTER 면 제자리 회전만, < GOTO_ROT_EXIT 까지 돌면 다시 이동만 (이동 중 회전 명령 0)
GOTO_ROT_ENTER = math.radians(4.0)
GOTO_ROT_EXIT = math.radians(1.5)
GOTO_YAW_GATE = GOTO_ROT_ENTER    # (예전 이름, 다른 곳에서 안 씀)
# 12-01 시험 4: 버튼 누른 뒤 차체가 3° 틀어짐 → 이동 막힘(3° 문턱) + 회전 명령 1.0 x 0.05 rad = 0.05 rad/s 는 Ranger 가 못 따라 안 돎
#   → 230 s 제자리 (남은 0.74 m, 3° 그대로) → 시간 초과. 회전 최소 속도 0.15 rad/s (제자리 회전일 때만)
# 12-01 시험 5: B1 에서 Arm 이 5° 문턱에 걸려 '조금 가다(옆걸음 중 방향이 밀림) → 멈춰 회전 → 다시' 반복, 40 s 에 2 cm.
#   → 문턱 10° (그 안에서는 이동하면서 비례 회전으로 계속 보정), 비례 게인 1.5. 10° 틀어진 차 폭 0.88 m (문 0.90 m, 문 통과는 중간 점마다 2° 로 맞춘 뒤라 실제론 작음)
GOTO_W_MIN = 0.15
GOTO_K_YAW = 1.5
GOTO_TIMEOUT_S = 90.0          # 이동 한 단계 최대 (시뮬)
ELEV_TIMEOUT_S = 120.0
# 버튼은 Arm 팔로 직접 누름 (12-01 사용자): 2층 호출 버튼 앞 자리 — 차 방향 180 그대로, Tray(시작 자리)와 x 10 cm 떨어짐
#   어깨→버튼 0.67 m (IK 시험: 접근·면·누르기 모두 풀림). 누른 뒤 ARM_HALL_X 에서 시작 y 로 물러나 Tray 탑승 길을 비움
ARM_HALL_X, ARM_HALL_Y = -6.60, 3.06
PRESS_TIMEOUT_S = 40.0
# 카 안 버튼 (12-01 사용자): 문 앞 자리(x -5.967)에서 누르면 팔이 문틀에 걸림 → 탄 뒤 차체를 앞(차체 카메라 쪽 = 카 서쪽 벽)으로
#   18 cm 옮긴 뒤 누름. 어깨→버튼 0.69 → 0.82 m (IK 풀림, 팔꿈치·손목이 카 안쪽 y ≥ 4.33 — 문틀 y 4.155 에서 떨어짐).
#   앞 끝 x -6.52 (+카메라 -6.54) vs 카 서쪽 벽 -6.59. 내릴 때는 문 앞 x 로 먼저 돌아온 뒤 나감
ARM_PRESS_X = -6.12
ELEV_POLL_S = 1.0
DUMP_WAIT_S = 3.0
DUMP_TIMEOUT_S = 420.0         # 팔 투입 전체 (봉투 3개 x 재시도 포함, 시뮬 시간)
TELEPORT_DUMP = "--teleport-dump" in sys.argv   # 예비: 예전 임시 배출(순간이동)
DUMP_CONTINUE = "--dump-continue" in sys.argv   # 못 넣은 봉투가 있어도 2층으로 (기본: 쓰레기통 앞에서 정지)
RESUME_DUMP = "--resume-dump" in sys.argv       # B1 쓰레기통 앞에서 멈춘 뒤 이어서 (투입 → 재탑승 → 2층)
# --elev-from N : 엘리베이터 순서 N 번(로그의 [엘리베이터 N/20])부터 이어서 (멈춘 단계 다시 하기). 엘리베이터 제어기가 붙어 있어야 함
ELEV_FROM = int(sys.argv[sys.argv.index("--elev-from") + 1]) if "--elev-from" in sys.argv else 0
FOOT_HALF_L, FOOT_HALF_W = 0.40, 0.27   # 차체 발자국 반길이/반폭 (nav2_params footprint 와 같음)
FOOT_MARGIN_M = 0.03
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


class NavGoal:
    """로봇 한 대의 Nav2 NavigateToPose 목표 관리 (보냄/취소/상태). 좌표는 월드 (x, y, yaw rad) → map 으로 변환해 보냄.
    status: None | pending | active | succeeded | failed | canceled"""

    def __init__(self, node: Node, action: str, name: str, map_spawn):
        self.node, self.name, self.map_spawn = node, name, map_spawn
        self.cli = ActionClient(node, NavigateToPose, action)
        self.handle = self.goal_fut = self.res_fut = None
        self.status, self.why, self.target, self.t_status = None, "", None, 0.0

    def ready(self) -> bool:
        return self.cli.server_is_ready()

    def busy(self) -> bool:
        return self.status in ("pending", "active")

    def _set(self, st, why=""):
        self.status, self.why = st, why
        self.t_status = self.node.get_clock().now().nanoseconds * 1e-9

    def send(self, x, y, yaw):
        # 진행 중 목표는 Nav2 가 새 목표로 바꿔 받음 (preempt) → 따로 취소 안 함
        mx, my, myaw = world_to_map(x, y, math.degrees(yaw), self.map_spawn)
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = MAP_FRAME
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = mx, my
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
        self.target = (x, y, yaw)
        self.handle, self.res_fut = None, None
        self.goal_fut = self.cli.send_goal_async(goal)
        self._set("pending")

    def cancel(self):
        if self.handle is not None:
            self.handle.cancel_goal_async()
        elif self.goal_fut is not None:      # 아직 접수 전 → 접수되는 즉시 취소 (안 그러면 버린 목표로 계속 감)
            self.goal_fut.add_done_callback(lambda f: f.result().accepted and f.result().cancel_goal_async())
        if self.busy():
            self._set("canceled")
        self.handle = self.goal_fut = self.res_fut = None

    def poll(self):
        if self.goal_fut is not None and self.goal_fut.done() and self.handle is None:
            h = self.goal_fut.result()
            self.goal_fut = None
            if not h.accepted:
                self._set("failed", "rejected"); return self.status
            self.handle, self.res_fut = h, h.get_result_async()
            self._set("active")
        if self.res_fut is not None and self.res_fut.done():
            code = self.res_fut.result().status
            self.handle = self.res_fut = None
            if code == 4:
                self._set("succeeded")
            elif code == 5:
                self._set("canceled")
            else:
                self._set("failed", f"status_{code}")
        return self.status


def _load_map(yaml_path: Path):
    """Nav2 지도(yaml + P5 pgm) → 일렬 자리가 벽 안인지 확인용. 실패하면 None (확인 생략)."""
    try:
        meta = {}
        for line in yaml_path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        raw = (yaml_path.parent / meta["image"]).read_bytes()
        tok, i = [], 0
        while len(tok) < 4:                       # P5, 폭, 높이, 최대값 (주석 # 건너뜀)
            while raw[i:i + 1].isspace():
                i += 1
            if raw[i:i + 1] == b"#":
                i = raw.index(b"\n", i) + 1; continue
            j = i
            while not raw[j:j + 1].isspace():
                j += 1
            tok.append(raw[i:j]); i = j
        w, h = int(tok[1]), int(tok[2])
        img = list(raw[i + 1:i + 1 + w * h])
        org = [float(x) for x in meta["origin"].strip("[]").split(",")[:2]]
        return {"w": w, "h": h, "img": img, "res": float(meta["resolution"]), "ox": org[0], "oy": org[1]}
    except Exception:  # noqa: BLE001
        return None


def _footprint_free(grid, mx, my, myaw) -> bool:
    """map 좌표 자세에서 차체(+여유)가 지도상 빈 칸(흰색)에만 있는지. 지도가 없으면 True."""
    if grid is None:
        return True
    c, s = math.cos(myaw), math.sin(myaw)
    hl, hw, st = FOOT_HALF_L + FOOT_MARGIN_M, FOOT_HALF_W + FOOT_MARGIN_M, 0.05
    nx, ny = int(2 * hl / st) + 1, int(2 * hw / st) + 1
    for ix in range(nx):
        for iy in range(ny):
            bx, by = -hl + ix * st, -hw + iy * st
            px, py = mx + c * bx - s * by, my + s * bx + c * by
            u, v = int((px - grid["ox"]) / grid["res"]), int((py - grid["oy"]) / grid["res"])
            if not (0 <= u < grid["w"] and 0 <= v < grid["h"]):
                return False
            if grid["img"][(grid["h"] - 1 - v) * grid["w"] + u] < 230:   # 254 = 빈 칸, 205 = 미확인, 0 = 벽
                return False
    return True


class Mission(Node):
    def __init__(self, initial_doors, use_elevator=True, elevator_only=False, use_vision=False, vision_model="v6", vp_mode="pitch_fallback"):
        super().__init__("mission_runner", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
        self.use_vision = bool(use_vision)
        self.vision_model = str(vision_model)
        self.vp_mode = str(vp_mode)
        self.vp_run_dir = None
        if self.use_vision:
            from datetime import datetime as _dt
            _repo_root = Path(__file__).resolve().parents[2]
            if str(_repo_root) not in sys.path:
                sys.path.insert(0, str(_repo_root))
            from src.part3_perception.vision_pick.report_viz import get_git_run_info, make_run_dir_name
            _sha, _ = get_git_run_info(_repo_root)
            _ts = _dt.now().strftime("%Y%m%d_%H%M%S")
            self.vp_run_dir = str(_repo_root / "captures" / "vision_pick" / "scenario_runs" / make_run_dir_name(_ts, _sha, self.vp_mode))
        self.host = self.declare_parameter("isaac_host", ISAAC_HOST).value
        self.port = int(self.declare_parameter("isaac_port", int(os.environ.get("ECHO_ISAAC_PORT", str(ISAAC_PORT)))).value)
        self.arm_sp = _spawn("assets/robot/mobile_manipulator/mm_config.py")
        self.tray_sp = _spawn("assets/robot/tray_amr/tray_config.py")
        self.targets = {}
        self._load_targets()

        self.navs = {k: NavGoal(self, NAV_ACTION[k], k, self.arm_sp) for k in ("arm", "tray")}
        self.grid = _load_map(MAP_YAML)
        self.pub_mode = self.create_publisher(String, TOPIC_FOLLOW_MODE, 10)
        self.pub_tray = self.create_publisher(Twist, "/tray_robot/cmd_vel", 10)
        self.create_subscription(Int32, TOPIC_CALL_ROOM, self._on_call, 10)
        self.create_subscription(Odometry, "/arm_robot/odom", lambda m: self._on_odom("arm", m), qos_profile_sensor_data)
        self.create_subscription(Odometry, "/tray_robot/odom", lambda m: self._on_odom("tray", m), qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/arm_robot/scan", lambda m: setattr(self, "arm_scan", m), qos_profile_sensor_data)
        self.pub_arm = self.create_publisher(Twist, "/arm_robot/cmd_vel", 10)
        self.create_subscription(Float32, TOPIC_BIN_WEIGHT, lambda m: setattr(self, "weight", float(m.data)), 10)
        self.create_subscription(Bool, TOPIC_BIN_FULL, lambda m: setattr(self, "full", bool(m.data)), 10)

        self.pose = {"arm": None, "tray": None}     # (x, y, yaw, v)
        self.weight, self.full, self.arm_scan = 0.0, False, None
        self.repos_n, self.repos_goal = 0, None
        # 따라가기: leader 가 가는 동안 follower 는 간격 유지하며 goal 로 (Nav2). goal=None 이면 follower 는 가만히
        self.follow = {"leader": "arm", "goal": None, "leader_done": False}
        self.nav_retry = {"arm": 0, "tray": 0}
        self.queue: list[int] = []                  # 남은 문 번호 (항상 내림차순)
        self.cur = None                             # 지금 처리 중인 문 번호
        self.state, self.t_state = "IDLE", 0.0
        self.ret_leader = "tray"
        self.loaded = 0                             # 적재 성공 수 (= 다음 투입 자리 번호)
        self.w_before = 0.0
        self.history = []
        self.idle_since = None
        self.still_since = None
        self._last_log = 0.0
        self.pending = list(initial_doors)
        self.use_elevator = use_elevator
        self.elevator_only = elevator_only     # 수거 없이 엘리베이터 → B1 → 2층만 시험 (로봇이 2층 시작 자리에 있을 때)
        self.eseq, self.ei, self.e_t0, self.e_wp, self._e_poll = [], 0, 0.0, 0, 0.0
        self._goto_rot = {}
        self.pub_init = {k: self.create_publisher(PoseWithCovarianceStamped, f"/{k}_robot/initialpose", 10) for k in ("arm", "tray")}
        self.create_timer(1.0 / CTRL_HZ, self._tick)
        self.pub_mode.publish(String(data="off"))     # 혹시 켜져 있는 tray_follower 가 cmd_vel 을 못 보내게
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
        if self.state in ("RETURN", "ELEVATOR", "DONE"):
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
        self.navs["arm"].cancel()

    def _start_next(self):
        if not self.queue:
            return False
        self.cur = self.queue.pop(0)
        self.repos_n = 0
        g = self.targets[self.cur]["arm_goal_world"]
        self.nav_retry["arm"] = 0
        self.navs["arm"].send(g["x"], g["y"], math.radians(g["yaw_deg"]))
        # Tray 목표 = Arm '목표' 자세 옆 일렬 자리. 동시 출발, 간격 유지는 _follow_tick
        self._follow_set("arm", self._dock_pose((g["x"], g["y"], math.radians(g["yaw_deg"]))))
        self._set("DRIVING")
        return True

    # --- 따라가기 (Nav2) -------------------------------------------------------
    def _follow_set(self, leader, goal, fine=None):
        # fine: Arm 옆 일렬 정렬처럼 마지막을 cmd_vel 로 맞출지 (goal = (일렬 x, y, yaw, 대기점 x, y)). 복귀는 Nav2 만
        fine = (leader == "arm") if fine is None else fine
        self.follow = {"leader": leader, "goal": goal, "leader_done": False, "fine": fine and goal is not None and len(goal) == 5,
                       "phase": "nav", "t_fine": 0.0}
        self.nav_retry["tray" if leader == "arm" else "arm"] = 0
        if goal is not None:
            self.get_logger().info(f"  따라가기: {leader} 앞장 → {'tray' if leader == 'arm' else 'arm'} 목표 "
                                   f"({goal[0]:.3f}, {goal[1]:.3f}, {math.degrees(goal[2]):.0f}°)")

    def _follow_tick(self, now):
        f = self.follow
        if f["goal"] is None:
            return
        fol = "tray" if f["leader"] == "arm" else "arm"
        nav, a, t = self.navs[fol], self.pose["arm"], self.pose["tray"]
        if a is None or t is None:
            return
        gap = math.hypot(a[0] - t[0], a[1] - t[1])
        moving = not f["leader_done"]
        st = nav.poll()
        if f["fine"]:
            # 일렬 정렬: Arm 가는 동안·멀 때는 Nav2 로 대기점까지 → Arm 이 서고 가까우면 cmd_vel 로 마지막 정렬
            dock, g_nav = f["goal"][:3], (f["goal"][3], f["goal"][4], f["goal"][2])
            if f["phase"] == "done":
                return
            d_dock = math.hypot(dock[0] - t[0], dock[1] - t[1])
            at_stage = st == "succeeded" and nav.target is not None and math.hypot(nav.target[0] - g_nav[0], nav.target[1] - g_nav[1]) <= FOLLOW_RESEND_M
            if f["phase"] == "fine" or (not moving and (d_dock < DIRECT_DOCK_M or at_stage
                                                         or (st == "failed" and d_dock < FINE_FALLBACK_M))):
                if f["phase"] != "fine":
                    nav.cancel()                      # Nav2 와 cmd_vel 이 동시에 바퀴를 몰지 않게
                    f["phase"], f["t_fine"] = "fine", now
                    self.get_logger().info(f"  tray: cmd_vel 정렬 시작 (일렬 자리까지 {d_dock:.2f} m)")
                self._fine_dock(dock, now)
                return
            f = dict(f, goal=g_nav)                   # 아래 Nav2 따라가기 로직은 대기점을 목표로
        if nav.busy():
            if moving and gap < FOLLOW_MIN_GAP_M:
                nav.cancel(); self.get_logger().info(f"  {fol}: 앞장과 {gap:.2f} m (< {FOLLOW_MIN_GAP_M}) → 정지 대기")
            elif nav.target is not None and math.hypot(nav.target[0] - f["goal"][0], nav.target[1] - f["goal"][1]) > FOLLOW_RESEND_M:
                nav.send(*f["goal"])          # 목표 자리 바뀜 (Arm 실제 정차 위치 반영)
            return
        reached = st == "succeeded" and nav.target is not None and \
            math.hypot(nav.target[0] - f["goal"][0], nav.target[1] - f["goal"][1]) <= FOLLOW_RESEND_M
        if reached:
            return
        if st == "failed":
            if self.nav_retry[fol] >= NAV_RETRY_MAX:
                self._log(f"{fol}: Nav2 목표 실패 {NAV_RETRY_MAX}회 → 대기 (확인 필요)"); return
            if now - nav.t_status < NAV_RETRY_WAIT_S:
                return
            self.nav_retry[fol] += 1
            self.get_logger().warn(f"  {fol}: Nav2 실패 → 재시도 {self.nav_retry[fol]}/{NAV_RETRY_MAX}")
        if not moving or gap > FOLLOW_START_GAP_M:
            nav.send(*f["goal"])
        else:
            self._log(f"{fol}: 앞장과 {gap:.2f} m → {FOLLOW_START_GAP_M} m 벌어지면 출발")

    def _fine_dock(self, dock, now):
        """Arm 옆 일렬 자리로 cmd_vel 홀로노믹 이동 (4륜 조향: 옆으로도 감) → 방향 맞춤 (예전 tray_follower._dock 방식)."""
        t, a = self.pose["tray"], self.pose["arm"]
        ex, ey = dock[0] - t[0], dock[1] - t[1]
        dist, yerr = math.hypot(ex, ey), _wrap(dock[2] - t[2])
        cmd = Twist()
        if (dist < FINE_POS_TOL_M and abs(yerr) < FINE_YAW_TOL_RAD) or now - self.follow["t_fine"] > FINE_TIMEOUT_S:
            self.pub_tray.publish(cmd)
            self.follow["phase"] = "done"
            gap = math.hypot(a[0] - t[0], a[1] - t[1])
            msg = "시간 초과 → 이 자리 사용" if dist >= FINE_POS_TOL_M or abs(yerr) >= FINE_YAW_TOL_RAD else "완료"
            self.get_logger().info(f"  tray: cmd_vel 정렬 {msg} ({now - self.follow['t_fine']:.1f} s, 오차 {dist * 100:.1f} cm / "
                                   f"{math.degrees(yerr):.1f}°, Arm 간격 {gap:.3f} m)")
            return
        c, s = math.cos(t[2]), math.sin(t[2])
        gap = math.hypot(a[0] - t[0], a[1] - t[1])
        if gap < FINE_MIN_GAP_M and dist > FINE_POS_TOL_M:     # Arm 에 너무 붙음 → Arm 반대쪽으로 물러나 간격부터
            ux, uy = (t[0] - a[0]) / max(gap, 1e-6), (t[1] - a[1]) / max(gap, 1e-6)
            cmd.linear.x, cmd.linear.y = 0.08 * (c * ux + s * uy), 0.08 * (-s * ux + c * uy)
            self.pub_tray.publish(cmd); self._log("tray: Arm 너무 가까움 → 물러남"); return
        if dist >= FINE_POS_TOL_M:
            bx, by = c * ex + s * ey, -s * ex + c * ey          # 몸 기준 오차
            sp = max(FINE_V_MIN, min(FINE_V_MAX, 0.8 * dist))
            cmd.linear.x, cmd.linear.y = sp * bx / dist, sp * by / dist
            cmd.angular.z = max(-FINE_W_MAX, min(FINE_W_MAX, 0.8 * yerr))
        else:
            cmd.angular.z = max(-FINE_W_MAX, min(FINE_W_MAX, 1.2 * yerr))
        self.pub_tray.publish(cmd)
        self._log(f"tray: cmd_vel 정렬 중 (남은 {dist * 100:.1f} cm, {math.degrees(yerr):.1f}°)")

    def _dock_pose(self, arm_pose):
        """Arm 자세 (x, y, yaw) 옆 일렬 자리 (월드). Arm 앞·뒤·왼·오른쪽 중
        봉투 쪽·그 반대쪽(벽)은 빼고, 지도에서 차체가 들어가는 곳 중 지금 Tray 가 있는 쪽. Tray 방향은 회전 최소."""
        ax, ay, ayaw = arm_pose
        t = self.pose["tray"] or (*self.tray_sp[:2], math.radians(self.tray_sp[2]), 0.0)
        bag = self.targets.get(self.cur, {}).get("bag", {}).get("center") if self.cur is not None else None
        q = math.pi / 2
        bag_dir = math.atan2(bag[1] - ay, bag[0] - ax) if bag is not None else None
        tray_dir = math.atan2(t[1] - ay, t[0] - ax)
        cands = []
        for k in range(4):
            d = _wrap(ayaw + k * q)
            if bag_dir is not None and min(abs(_wrap(d - bag_dir)), abs(_wrap(d - bag_dir - math.pi))) < math.radians(45):
                continue
            gx, gy = ax + math.cos(d) * DOCK_GAP_M, ay + math.sin(d) * DOCK_GAP_M
            # Tray 방향 = Arm 쪽을 보거나 등진 '일렬' (재배치 데모·어제 미션에서 검증한 배치). 지금 방향에 가까운 쪽, 같으면 Arm 쪽 보기
            tyaw = min((_wrap(d + math.pi), _wrap(d)), key=lambda y_: abs(_wrap(y_ - t[2])) + (0.01 if y_ == _wrap(d) else 0.0))
            free = _footprint_free(self.grid, *world_to_map(gx, gy, math.degrees(tyaw), self.arm_sp))
            cands.append((not free, abs(_wrap(d - tray_dir)), gx, gy, tyaw))
        if not cands:
            return None
        cands.sort()
        if cands[0][0]:
            self.get_logger().warn("  일렬 자리 후보가 모두 지도상 벽/미확인 → 가장 가까운 쪽 사용")
        gx, gy, tyaw = cands[0][2], cands[0][3], cands[0][4]
        ux, uy = (gx - ax) / DOCK_GAP_M, (gy - ay) / DOCK_GAP_M
        sx, sy = gx + ux * STAGE_BACK_M, gy + uy * STAGE_BACK_M      # 대기점 (Arm 반대쪽으로 더 뒤)
        if not _footprint_free(self.grid, *world_to_map(sx, sy, math.degrees(tyaw), self.arm_sp)):
            sx, sy = gx, gy                                           # 대기점이 벽이면 일렬 자리 그대로
        return (gx, gy, tyaw, sx, sy)

    def _tick(self):
        now = self._now()
        for d in self.pending:
            self._add_call(d)
        self.pending = []
        st = self.state
        if st not in ("PICKING", "HALT", "DONE"):
            self._follow_tick(now)

        if st == "IDLE" and self.elevator_only:
            if self.pose["arm"] and self.pose["tray"]:
                self.get_logger().info("엘리베이터만 시험 (--elevator-only)")
                self._start_elevator()
            return

        if st == "IDLE":
            if self.queue and all(n.ready() for n in self.navs.values()):
                self._start_next()
            elif self.queue:
                self._log("Nav2 액션 서버 대기 중 (/arm_robot, /tray_robot navigate_to_pose) — nav2_dual.launch.py 켜졌는지 확인")

        elif st == "DRIVING":
            nav = self.navs["arm"]
            s_ = nav.poll()
            if s_ == "succeeded":
                self.still_since = None
                self._dock_follow_from_actual()
                self._set("DOCKING")
            elif s_ == "failed":
                if self.nav_retry["arm"] < NAV_RETRY_MAX:
                    if now - nav.t_status >= NAV_RETRY_WAIT_S:
                        self.nav_retry["arm"] += 1
                        self.get_logger().warn(f"Arm Nav2 실패 ({nav.why}) → 재시도 {self.nav_retry['arm']}/{NAV_RETRY_MAX}")
                        nav.send(*nav.target)
                else:
                    self._after_door(False, f"nav_{nav.why}")

        elif st == "DOCKING":
            a, t = self.pose["arm"], self.pose["tray"]
            if a and t:
                gap = math.hypot(a[0] - t[0], a[1] - t[1])
                if self.follow.get("fine"):
                    ok = self.follow["phase"] == "done" and t[3] < DOCK_STILL_V
                else:
                    ok = abs(gap - DOCK_GAP_M) < DOCK_GAP_TOL_M and t[3] < DOCK_STILL_V and not self.navs["tray"].busy()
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
                    self._follow_set("arm", None)       # 옮기는 동안 Tray 는 그대로, 도착 후 새 일렬 자리로 (Nav2)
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
            self._drive_return(now)

        elif st == "ELEVATOR":
            self._elev_tick(now)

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
            self._dock_follow_from_actual()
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

    def _dock_follow_from_actual(self):
        """Arm 이 실제로 선 자세 기준으로 Tray 일렬 자리 다시 계산 (Nav2 오차·재배치 반영) → 앞장 도착 처리."""
        if self.pose["arm"] is not None:
            a = self.pose["arm"]
            self._follow_set("arm", self._dock_pose(a[:3]))
            self.follow["leader_done"] = True

    def _start_pick(self, gap):
        # 파지·운반·투입 동안 Tray 고정 (바구니가 움직이면 봉투가 떨어짐)
        self.navs["tray"].cancel()
        self.follow["goal"] = None
        self.pub_tray.publish(Twist())
        self.w_before = self.weight
        door = DOOR_NAMES[self.cur]
        if self.use_vision:
            self.get_logger().info(f"문{self.cur} [VISION_PICK 풀 알고리즘] mode={self.vp_mode}, YOLO({self.vision_model})+Lock+촉각하강+Tray적재 시작...")
            _repo_root = str(Path(__file__).resolve().parents[2])
            if _repo_root not in sys.path:
                sys.path.insert(0, _repo_root)
            from src.part3_perception.vision_pick.nav_vision_bridge import run_full_vision_pick_and_load
            vres = run_full_vision_pick_and_load(
                self.host, self.port, door,
                slot_idx=self.loaded, model_name=self.vision_model,
                vp_mode=self.vp_mode, run_dir=self.vp_run_dir,
            )
            for _tl in vres.get("trace", []):
                self.get_logger().info(f"  [VP] {_tl}")
            if not vres.get("ok"):
                _brief = {k: v for k, v in vres.items() if k != "trace"}
                self.get_logger().error(f"문{self.cur} [VISION_PICK] 실패: {_brief}")
                self._after_door(False, f"vp_{vres.get('reason', 'failed')}"); return
            self.get_logger().info(
                f"문{self.cur} [VISION_PICK] 파지·적재 성공! (mode={self.vp_mode}, strat={vres.get('used_strategy')}, "
                f"pitch={vres.get('used_pitch_deg')}°, grip={vres['grip_why']}, clr={vres['min_clr_cm']}cm, log={vres.get('run_dir')})"
            )
            self._after_door(True, "vision_pick_ok"); return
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

    # --- 복귀: 둘 다 Nav2 로 각자 시작 자리. 엘리베이터에 가까운 쪽이 앞장, 다른 쪽은 간격 유지하며 따라옴 ----
    def _start_return(self, why):
        self._cancel_nav()
        self.navs["tray"].cancel()
        try:   # 만재 인터록이 Tray cmd_vel 을 막고 있으므로 복귀 동안 끔 (로봇 모델 재빌드 없이 스위치만)
            out = send_code("import omni.graph.core as og\n"
                            f"og.Controller.attribute({INTERLOCK_ATTR!r}).set(False)\n"
                            f"print('@@interlock', og.Controller.attribute({INTERLOCK_ATTR!r}).get())\n", self.host, self.port, timeout=10)
            self.get_logger().info("적재 인터록 끔: " + next((l for l in out.splitlines() if l.startswith("@@")), out[-200:]))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"인터록 끄기 실패 ({e}) → 만재면 Tray 가 안 움직일 수 있음")
        a, t = self.pose["arm"], self.pose["tray"]
        home = {"arm": (self.arm_sp[0], self.arm_sp[1], math.radians(self.arm_sp[2])),
                "tray": (self.tray_sp[0], self.tray_sp[1], math.radians(self.tray_sp[2]))}
        lobby = ((self.arm_sp[0] + self.tray_sp[0]) / 2, (self.arm_sp[1] + self.tray_sp[1]) / 2)
        # 기본 Tray 앞장 (Tray 자리가 엘리베이터 안쪽). Arm 이 확실히 더 가까우면 Arm 앞장 (복도에서 추월 불가)
        leader = "tray"
        if a and t and math.hypot(a[0] - lobby[0], a[1] - lobby[1]) + 0.3 < math.hypot(t[0] - lobby[0], t[1] - lobby[1]):
            leader = "arm"
            self.get_logger().warn("복귀: Arm 이 엘리베이터에 더 가까움 → Arm 앞장 (Tray 는 Arm 이 도착한 뒤 안쪽 자리로)")
        fol = "tray" if leader == "arm" else "arm"
        self.ret_leader = leader
        self.nav_retry = {"arm": 0, "tray": 0}
        self.navs[leader].send(*home[leader])
        self._follow_set(leader, home[fol])
        self.get_logger().info(f"복귀 시작 ({why}) — {leader} 앞장, {fol} 따라옴 (둘 다 Nav2). 기록: {self.history}")
        self._set("RETURN")

    def _drive_return(self, now):
        ld = self.ret_leader
        nav = self.navs[ld]
        s_ = nav.poll()
        if s_ == "succeeded" and not self.follow["leader_done"]:
            self.follow["leader_done"] = True
            self.get_logger().info(f"복귀: {ld} 시작 자리 도착 → 따라오는 쪽 자유 주행")
        elif s_ == "failed" and not self.follow["leader_done"]:
            if self.nav_retry[ld] >= NAV_RETRY_MAX:
                self.get_logger().error(f"[ADMIN_ALERT] 복귀: {ld} Nav2 실패 {NAV_RETRY_MAX}회 → 정지, 확인 필요")
                self._set("HALT"); return
            if now - nav.t_status >= NAV_RETRY_WAIT_S:
                self.nav_retry[ld] += 1
                nav.send(*nav.target)
        fol = self.navs["tray" if ld == "arm" else "arm"]
        if self.follow["leader_done"] and fol.poll() == "succeeded" and not fol.busy():
            if self.use_elevator:
                self.get_logger().info(f"시작 위치 도착 (둘 다) → 엘리베이터로 B1 배출. 적재 {self.weight:.2f} kg, 기록 {self.history}")
                self._start_elevator()
            else:
                self.get_logger().info(f"시작 위치 도착 (둘 다) → 미션 끝. 적재 {self.weight:.2f} kg, 기록 {self.history}")
                self._set("DONE")
        else:
            self._log(f"복귀 중: 앞장 {ld} {nav.status}, 따라옴 {fol.name} {fol.status}")

    # --- 엘리베이터 → B1 배출 → 2층 (12-01) ------------------------------------------
    def _start_elevator(self):
        """순서표: ('isaac', 코드) / ('elev', 층) 문 열림 대기 / ('drive', 로봇, [(x, y, yaw_deg) ...]) / ('wait', s) / ('amcl',)"""
        self.follow = {"leader": "arm", "goal": None, "leader_done": True, "fine": False, "phase": "nav", "t_fine": 0.0}
        for nv in self.navs.values():
            nv.cancel()
        a2, t2 = self.arm_sp, self.tray_sp                       # 2층 시작 자리 (엘리베이터 앞, yaw 180)
        fp = str(ELEV_SCRIPT.resolve())
        self.eseq = [
            ("isaac", f"__file__ = {fp!r}\nexec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n"),
            # Arm 이 2층 호출 버튼 앞으로 → 팔로 누름 → 물러남 (엘리베이터는 버튼 눌림을 보고 로봇 전용으로 올라옴)
            ("drive", "arm", [(ARM_HALL_X, a2[1], 180.0), (ARM_HALL_X, ARM_HALL_Y, 180.0)]),
            ("press", "hall_upper"),
            ("drive", "arm", [(ARM_HALL_X, a2[1], 180.0)]),
            ("elev", "upper"),
            # 탑승: Tray(안쪽 자리) 먼저 → Arm. 차 방향 180 그대로 옆으로 들어감 (4륜 조향, 차체 0.80 m 가 문 0.90 m 폭 방향)
            ("drive", "tray", [(ELEV_X, t2[1], 180.0), (ELEV_X, TRAY_IN_CAR_Y, 180.0)]),
            ("drive", "arm", [(ELEV_X, a2[1], 180.0), (ELEV_X, ARM_IN_CAR_Y, 180.0), (ARM_PRESS_X, ARM_IN_CAR_Y, 180.0)]),
            ("press", "car"),                                  # 카 안 '내려가는' 버튼 → 문 닫히고 B1 로
            ("elev", "lower"),
            # 하차: 문 쪽(Arm) 먼저 → 쓰레기통 앞, 그다음 Tray 가 Arm 북쪽에
            ("drive", "arm", [(ELEV_X, ARM_IN_CAR_Y, 180.0), (ELEV_X, CAR_EXIT_Y, 180.0), ARM_B1_FINAL if ARM_DUMP else ARM_B1_PARK]),
            ("drive", "tray", [(ELEV_X, CAR_EXIT_Y, 180.0), TRAY_B1_FINAL if ARM_DUMP else TRAY_B1_DUMP]),
            # 배출: Arm 팔로 바구니 봉투를 하나씩 쓰레기통에 (팀원 nov_30 ArmPickPlace). 봉투가 멀면 Tray 180° 회전 요청이 옴
            *([("isaac", "import builtins\nbuiltins._elev_robot.dump_basket_to_bin()\n"), ("wait", DUMP_WAIT_S)]
              if TELEPORT_DUMP else [("armdump",)] if ARM_DUMP else [("traydump",)]),
            # 다시 탑승: Tray(안쪽) 먼저 → Arm
            ("drive", "tray", [(ELEV_X, CAR_EXIT_Y, 180.0), (ELEV_X, TRAY_IN_CAR_Y, 180.0)]),
            ("drive", "arm", [(ELEV_X, CAR_EXIT_Y, 180.0), (ELEV_X, ARM_IN_CAR_Y, 180.0), (ARM_PRESS_X, ARM_IN_CAR_Y, 180.0)]),
            ("press", "car"),                                  # 카 안 버튼 → 문 닫히고 2층으로
            ("elev", "upper"),
            # 2층 하차: 문 쪽(Arm) 먼저 → 시작 자리, 그다음 Tray
            ("drive", "arm", [(ELEV_X, ARM_IN_CAR_Y, 180.0), (ELEV_X, a2[1], 180.0), (a2[0], a2[1], a2[2])]),
            ("drive", "tray", [(ELEV_X, t2[1], 180.0), (t2[0], t2[1], t2[2])]),
            ("isaac", "import builtins\nbuiltins._elev_robot.release()\n"),
            ("amcl",),
        ]
        self.ei, self.e_t0, self.e_wp = 0, self._now(), 0
        if RESUME_DUMP:      # 이미 B1 쓰레기통 앞에 있음 (엘리베이터 제어기도 붙어 있음) → 팔 투입부터 이어서
            self.ei = next(i for i, st in enumerate(self.eseq) if st[0] in ("armdump", "traydump", "wait"))
            if TELEPORT_DUMP:
                self.ei -= 1
            self.get_logger().info(f"--resume-dump: 엘리베이터 순서 {self.ei + 1}/{len(self.eseq)} (B1 배출) 부터 이어서")
        elif ELEV_FROM > 1:
            self.ei = min(ELEV_FROM, len(self.eseq)) - 1
            self.get_logger().info(f"--elev-from: 엘리베이터 순서 {self.ei + 1}/{len(self.eseq)} 부터 이어서")
        self._set("ELEVATOR")
        self._elev_announce()

    def _elev_announce(self):
        if self.ei < len(self.eseq):
            st = self.eseq[self.ei]
            # 12-01 버그: dict 안 f-string 은 전부 미리 계산됨 → 인자 없는 ("armdump",) 에서 st[1] IndexError 로 미션이 죽음
            arg = st[1] if len(st) > 1 else ""
            desc = {"isaac": "Isaac 명령", "elev": f"엘리베이터 {arg} 문 열림 대기", "wait": "대기", "amcl": "AMCL 위치 다시 잡기",
                    "press": f"Arm 팔로 버튼 누르기 ({arg})",
                    "armdump": "Arm 팔로 바구니 봉투 → 쓰레기통 투입",
                    "traydump": "Tray 바구니 기울여 쓰레기통에 쏟기 (덤프)"}.get(st[0], st[0])
            if st[0] == "drive":
                desc = f"{st[1]} cmd_vel → " + " → ".join(f"({x:.2f}, {y:.2f}, {yw:.0f}°)" for x, y, yw in st[2])
            elif st[0] == "isaac":
                desc += ": " + st[1].strip().splitlines()[-1][:60]
            self.get_logger().info(f"  [엘리베이터 {self.ei + 1}/{len(self.eseq)}] {desc}")

    def _elev_next(self):
        self.ei += 1
        self.e_t0, self.e_wp = self._now(), 0
        if self.ei >= len(self.eseq):
            self.get_logger().info(f"엘리베이터 → B1 배출 → 2층 시작 자리 완료 → 미션 끝. 기록 {self.history}")
            self._set("DONE"); return
        self._elev_announce()

    def _elev_tick(self, now):
        step = self.eseq[self.ei]
        kind = step[0]
        if kind == "isaac":
            try:
                out = send_code(step[1] + "\nprint('@@ok')\n", self.host, self.port, timeout=30)
            except OSError as e:
                self.get_logger().error(f"Isaac 연결 실패 ({e})"); self._set("HALT"); return
            if "Traceback" in out or "@@ok" not in out:
                self.get_logger().error("엘리베이터 Isaac 명령 실패:\n" + out[-800:]); self._set("HALT"); return
            for line in out.splitlines():
                if line.startswith("[ElevRobot]"):
                    self.get_logger().info("    " + line)
            self._elev_next()
        elif kind == "elev":
            if now - self._e_poll < ELEV_POLL_S:
                return
            self._e_poll = now
            try:
                out = send_code("import builtins, json\nprint('@@' + json.dumps(getattr(builtins, '_elev_state', {})))\n", self.host, self.port, timeout=10)
                es = json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])
            except Exception as e:  # noqa: BLE001
                self._log(f"엘리베이터 상태 확인 실패 ({e})"); return
            if es.get("phase") == "open" and es.get("floor") == step[1]:
                self.get_logger().info(f"    엘리베이터 {step[1]} 문 열림 (카 상대 높이 {es.get('car_z_rel')} m, 바닥 평면 {'켬' if es.get('plane_on') else '끔'})")
                self._elev_next()
            elif now - self.e_t0 > ELEV_TIMEOUT_S:
                self.get_logger().error(f"[ADMIN_ALERT] 엘리베이터 {step[1]} 도착 시간 초과 ({es}) → 정지"); self._set("HALT")
            else:
                self._log(f"엘리베이터: {es}")
        elif kind == "wait":
            if now - self.e_t0 >= step[1]:
                self._elev_next()
        elif kind in ("armdump", "traydump"):
            self._armdump_tick(now, "tray_dump" if kind == "traydump" else "arm_dump")
        elif kind == "press":
            if self.e_wp == 0:                       # 처음: 누르기 시작 명령
                try:
                    out = send_code(f"import builtins\nbuiltins._elev_robot.press({step[1]!r})\n"
                                    "import json\nprint('@@' + json.dumps(getattr(builtins, '_elev_press', {})))\n", self.host, self.port, timeout=30)
                except OSError as e:
                    self.get_logger().error(f"Isaac 연결 실패 ({e})"); self._set("HALT"); return
                for line in out.splitlines():
                    if line.startswith("[ElevRobot]"):
                        self.get_logger().info("    " + line)
                if "Traceback" in out:
                    self.get_logger().error("버튼 누르기 시작 실패:\n" + out[-800:]); self._set("HALT"); return
                self.e_wp = 1
                return
            if now - self._e_poll < ELEV_POLL_S:
                return
            self._e_poll = now
            try:
                out = send_code("import builtins, json\nprint('@@' + json.dumps(getattr(builtins, '_elev_press', {})))\n", self.host, self.port, timeout=10)
                pr = json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])
            except Exception as e:  # noqa: BLE001
                self._log(f"버튼 상태 확인 실패 ({e})"); return
            if pr.get("phase") == "done":
                self.get_logger().info(f"    버튼 {step[1]} 누르기 끝 ({now - self.e_t0:.1f} s)")
                self._elev_next()
            elif pr.get("phase") == "failed":
                self.get_logger().error(f"[ADMIN_ALERT] 버튼 {step[1]} 누르기 실패: {pr.get('msg')} → 정지"); self._set("HALT")
            elif now - self.e_t0 > PRESS_TIMEOUT_S:
                self.get_logger().error(f"[ADMIN_ALERT] 버튼 {step[1]} 누르기 시간 초과 ({pr}) → 정지"); self._set("HALT")
        elif kind == "amcl":
            self._reset_amcl()
            self._elev_next()
        elif kind == "drive":
            who, wps = step[1], step[2]
            if now - self.e_t0 > GOTO_TIMEOUT_S:
                self._stop(who)
                self.get_logger().error(f"[ADMIN_ALERT] {who} cmd_vel 이동 시간 초과 (점 {self.e_wp + 1}/{len(wps)}) → 정지"); self._set("HALT"); return
            last = self.e_wp == len(wps) - 1
            x, y, yw = wps[self.e_wp]
            if self._goto(who, x, y, math.radians(yw), True):   # 모든 점에서 멈춰 정렬 (문 앞 x 오차 4 cm 허용하면 여유 5 cm 를 다 씀)
                if last:
                    p = self.pose[who]
                    self.get_logger().info(f"    {who} 도착 ({p[0]:.3f}, {p[1]:.3f}, {math.degrees(p[2]):.1f}°), {now - self.e_t0:.1f} s")
                    self._elev_next()
                else:
                    self.e_wp += 1

    def _armdump_tick(self, now, fn="arm_dump"):
        """e_wp: 0 = 시작 명령, 1 = 진행 감시, 2 = Tray 180° 회전 중"""
        if self.e_wp == 0:
            try:
                out = send_code(f"import builtins\nprint('@@n', builtins._elev_robot.{fn}())\n", self.host, self.port, timeout=60)
            except OSError as e:
                self.get_logger().error(f"Isaac 연결 실패 ({e})"); self._set("HALT"); return
            for line in out.splitlines():
                if "[ElevRobot]" in line or "[Nov30]" in line:
                    self.get_logger().info("    " + line.strip())
            if "Traceback" in out:
                self.get_logger().error("배출 시작 실패:\n" + out[-1200:]); self._set("HALT"); return
            self.e_wp, self._dump_log = 1, []
            return
        if self.e_wp == 2:                                   # Tray 제자리 180° 회전 (cmd_vel)
            gx, gy, gyaw = self._turn_goal
            if self._goto("tray", gx, gy, gyaw, True):
                self.get_logger().info(f"    Tray 180° 회전 완료 (방향 {math.degrees(self.pose['tray'][2]):.1f}°) → 팔 투입 이어서")
                send_code("import builtins\nbuiltins._elev_robot.dump_turn_done()\n", self.host, self.port, timeout=10)
                self.e_wp = 1
            return
        if now - self._e_poll < ELEV_POLL_S:
            return
        self._e_poll = now
        try:
            out = send_code("import builtins, json\nprint('@@' + json.dumps(getattr(builtins, '_elev_dump', {}), ensure_ascii=False))\n",
                            self.host, self.port, timeout=10)
            d = json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])
        except Exception as e:  # noqa: BLE001
            self._log(f"투입 상태 확인 실패 ({e})"); return
        for line in d.get("log", []):                         # 팀원 코드 진행 로그 (새 줄만)
            if line not in self._dump_log:
                self.get_logger().info("    [투입] " + line.strip())
        self._dump_log = d.get("log", [])
        ph = d.get("phase")
        if ph == "done":
            res = d.get("results", {})
            ok = sum(1 for v in res.values() if v == "투입 성공")
            self.get_logger().info(f"    배출 끝: {ok}/{d.get('n', 0)} 성공 {res} ({now - self.e_t0:.0f} s)")
            if ok < d.get("n", 0) and not DUMP_CONTINUE:
                # 12-01 사용자: 못 넣었는데 엘리베이터로 돌아가면 안 됨 → 쓰레기통 앞에서 멈춤 (고친 뒤 --resume-dump 로 이어서)
                self.get_logger().error(f"[ADMIN_ALERT] 못 넣은 봉투 {d.get('n', 0) - ok}개 → 쓰레기통 앞에서 정지 "
                                        "(확인 후 --resume-dump, 그냥 진행은 --dump-continue)")
                self._set("HALT"); return
            if ok < d.get("n", 0):
                self.get_logger().warn("[ADMIN_ALERT] 못 넣은 봉투 있음 → --dump-continue 라 계속")
            self._elev_next()
        elif ph == "failed":
            self.get_logger().error("[ADMIN_ALERT] 배출 시작 못 함 (위 [투입] 로그 확인) → 쓰레기통 앞에서 정지"); self._set("HALT")
        elif ph == "turn":
            p = self.pose["tray"]
            self._turn_goal = (p[0], p[1], _wrap(p[2] + math.pi))
            self.get_logger().info(f"    봉투가 팔에서 멀음 → Tray 제자리 180° 회전 ({math.degrees(p[2]):.0f}° → {math.degrees(self._turn_goal[2]):.0f}°)")
            self.e_wp = 2
        elif now - self.e_t0 > DUMP_TIMEOUT_S:
            self.get_logger().error(f"[ADMIN_ALERT] 배출 시간 초과 ({d.get('results')}) → 정지"); self._set("HALT")

    def _stop(self, who):
        (self.pub_arm if who == "arm" else self.pub_tray).publish(Twist())

    def _goto(self, who, gx, gy, gyaw, final) -> bool:
        """월드 목표로 cmd_vel 홀로노믹 이동 (가면서 방향도 맞춤). 도착하면 True (마지막 점이면 정지)"""
        p = self.pose[who]
        if p is None:
            return False
        ex, ey = gx - p[0], gy - p[1]
        dist, yerr = math.hypot(ex, ey), _wrap(gyaw - p[2])
        tol = GOTO_END_TOL_M if final else GOTO_WP_TOL_M
        if dist < tol and (not final or abs(yerr) < GOTO_END_YAW_TOL):
            if final:
                self._stop(who)
            return True
        c, s = math.cos(p[2]), math.sin(p[2])
        cmd = Twist()
        rot = self._goto_rot.get(who, False)
        if abs(yerr) > GOTO_ROT_ENTER or (dist < tol and abs(yerr) >= GOTO_END_YAW_TOL):
            rot = True
        elif abs(yerr) < GOTO_ROT_EXIT:
            rot = False
        self._goto_rot[who] = rot
        if rot:                                      # 제자리 회전만 (최소 속도: Ranger 는 0.05 rad/s 를 못 따라감)
            w = max(GOTO_W_MIN, min(GOTO_W_MAX, GOTO_K_YAW * abs(yerr)))
            cmd.angular.z = math.copysign(w, yerr)
            (self.pub_arm if who == "arm" else self.pub_tray).publish(cmd)
            self._log(f"{who} cmd_vel: 제자리 회전 {math.degrees(yerr):.1f}° (남은 {dist:.2f} m)")
            return False
        if dist >= tol:
            bx, by = c * ex + s * ey, -s * ex + c * ey
            sp = max(FINE_V_MIN, min(GOTO_V_MAX, 0.8 * dist if final else GOTO_V_MAX))
            cmd.linear.x, cmd.linear.y = sp * bx / dist, sp * by / dist
        (self.pub_arm if who == "arm" else self.pub_tray).publish(cmd)
        self._log(f"{who} cmd_vel: 남은 {dist:.2f} m, {math.degrees(yerr):.1f}°")
        return False

    def _reset_amcl(self):
        """B1 에 다녀오면 AMCL 이 2층 지도 위치를 잃음 → 지금 위치(odom 기준 월드)를 map 좌표로 다시 알려줌"""
        for who in ("arm", "tray"):
            p = self.pose[who]
            if p is None:
                continue
            mx, my, myaw = world_to_map(p[0], p[1], math.degrees(p[2]), self.arm_sp)
            m = PoseWithCovarianceStamped()
            m.header.frame_id = MAP_FRAME
            m.header.stamp = self.get_clock().now().to_msg()
            m.pose.pose.position.x, m.pose.pose.position.y = mx, my
            m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
            m.pose.covariance[0] = m.pose.covariance[7] = 0.02
            m.pose.covariance[35] = 0.01
            self.pub_init[who].publish(m)
            self.get_logger().info(f"    {who} AMCL 위치 재설정 (map {mx:.3f}, {my:.3f}, {math.degrees(myaw):.1f}°)")

    def _clear(self, dir_body, scan):
        m, msg = math.inf, scan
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
    use_vision = "--vision" in sys.argv
    vision_model = "v6"
    if "--vision-model" in sys.argv:
        vm_i = sys.argv.index("--vision-model") + 1
        if vm_i < len(sys.argv):
            vision_model = sys.argv[vm_i]
    vp_mode = "pitch_fallback"
    if "--vp-mode" in sys.argv:
        vpm_i = sys.argv.index("--vp-mode") + 1
        if vpm_i < len(sys.argv):
            vp_mode = sys.argv[vpm_i]
    rclpy.init()
    n = Mission(
        doors,
        use_elevator="--no-elevator" not in sys.argv,
        elevator_only="--elevator-only" in sys.argv or RESUME_DUMP or ELEV_FROM > 1,
        use_vision=use_vision,
        vision_model=vision_model,
        vp_mode=vp_mode,
    )
    try:
        while rclpy.ok() and n.state != "DONE":
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        for nv in n.navs.values():
            nv.cancel()
        n.pub_tray.publish(Twist())
        n.pub_arm.publish(Twist())
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
