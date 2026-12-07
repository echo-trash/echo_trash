#!/usr/bin/env python3
"""Echo Trash — Isaac Sim 어댑터: ICD 서비스/액션을 받아 Isaac 에 전달 (12-01 jhk, Part 1/4)

왜 필요?
  - 파트끼리는 ROS 2 (ICD 이름) 로만 이야기해야 다른 PC 에서도 돌아감 (현장: Isaac = MSI, 미션 = 개인 노트북).
  - 그런데 Isaac 안의 rclpy 는 Python 3.11 전용 → 시스템 ROS(3.12)로 빌드한 common_interfaces 를 Isaac 안에서 못 읽음.
  → 이 노드를 'Isaac 이 도는 PC' 에서 시스템 ROS 로 띄움. 바깥쪽은 ROS (ICD), 안쪽은 같은 PC 의 Isaac 코드 소켓.
    실제 로봇이라면 이 자리에 팔 드라이버(Part 4)·인식(Part 3) 노드가 옴.

제공 (전부 ICD / common_interfaces 이름):
  /echo_trash/detect_trash   Service  common_interfaces/DetectTrash  (Part 3 대역)
      ECHO_DETECT=yolo (기본, 12-02): 손목 D455 로 점선 구역을 보고 YOLO v9 마스크 + depth → 봉투 월드 위치,
        이어서 그 점군으로 '지금 자리에서 잡히는지' 계획만 세워 봄 → 안 되면 갈 자리 제안 (message JSON 의 suggested_base_pose)
      ECHO_DETECT=truth: 예전처럼 봉투 위치를 Isaac 장면에서 직접 읽음 (정답 인식)
  /echo_trash/pick_and_load  Service  common_interfaces/PickTrash    (Part 4: 팔로 봉투 집어 Tray 바구니에 투입)
  /echo_trash/press_button   Action   common_interfaces/PressButton  (Part 4: 엘리베이터 버튼을 팔로 누름)
  (/echo_trash/unload_tray 는 표준 타입이라 Isaac 안 elevator_robot.RosServices 가 직접 제공)

실행 (Isaac 이 도는 PC, 저장소 루트, 시스템 ROS):
  source /opt/ros/jazzy/setup.bash && source install/setup.bash && export ROS_DOMAIN_ID=87
  python3 isaac_sim/nav2_test/isaac_sim_adapter.py          (run_full_scenario 가 자동으로 띄움)
단독 시험:
  ros2 service call /echo_trash/detect_trash common_interfaces/srv/DetectTrash "{room_number: 3, target_frame: map}"
  ros2 action send_goal --feedback /echo_trash/press_button common_interfaces/action/PressButton "{button: hall_upper}"
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from common_interfaces.action import PressButton
from common_interfaces.srv import DetectTrash, InferPerception, PickTrash
from std_srvs.srv import Trigger
from rclpy.action import ActionServer, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

REPO_ROOT = Path(__file__).resolve().parents[3]
# 12-07: src 의 echo_trash_manipulation 을 install 복사본보다 먼저 쓰게 함.
#   colcon 이 파이썬 파일을 install/ 에 '복사'로 설치한 PC 에서는 vision_pick 의 REPO_ROOT(파일 위치 기준 계산)가
#   install/... 를 가리켜 scripts/isaac_exec.py 를 못 찾고 파지가 멈췄음 (다른 PC 에서 ZIP 받아 실행 시 재현)
for _p in (
    str(REPO_ROOT / "src" / "echo_trash_manipulation"),
    str(REPO_ROOT / "navigation"),
    str(REPO_ROOT / "src" / "echo_trash_mission"),
    str(REPO_ROOT / "isaac_sim" / "nav2_test"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from go_to_bag import ISAAC_HOST, ISAAC_PORT, PICK_SCRIPT, TARGET_JSON, _arm_spawn, world_to_map  # noqa: E402
from echo_trash_mission.mission_runner import DOOR_NAMES, send_code  # noqa: E402

SRV_DETECT = "/echo_trash/detect_trash"
SRV_PERCEPTION_INFER = "/echo_trash/perception/infer"
SRV_PICK = "/echo_trash/pick_and_load"
SRV_STOW = "/echo_trash/stow_arm"
ACT_PRESS = "/echo_trash/press_button"
BUTTONS = ("hall_upper", "hall_lower", "car")
POLL_S = 0.5                    # Isaac 진행 상태 확인 주기
PICK_TIMEOUT_S = 600.0          # 파지 한 번 최대 (벽시계 — 시뮬이 실시간보다 느려도 넉넉하게)
PC_PICK_TIMEOUT_S = 1200.0      # 점군 파지 (관측·스캔·IK 후보 3개까지라 김)
# 파지 방식 (ECHO_PICK, run_full_scenario --pick): pointcloud = changro 점군 표면 분석 파지 (changro_world_dec_01 브랜치에서 전 코스 정상,
#   changro_integration/pc_pick.py 를 그대로 실행) / classic = 예전 jhk nav_pick_bag (봉투 정답 모양)
PC_PICK_SCRIPT = REPO_ROOT / "changro_integration/pc_pick.py"
PRESS_TIMEOUT_S = 90.0
BAG_MATCH_M = 0.5               # 요청 좌표 ↔ 봉투 위치가 이 안이면 같은 봉투
BAG_ON_FLOOR_Z = 0.6            # 봉투 중심이 이보다 높으면 '바닥에 없음' (이미 바구니 안)
BAG_MOVED_M = 0.5               # 놓은 자리에서 이보다 멀어졌으면 '없음'
# 파지 안전 감시 (12-01, WORKLOG 56): 점군 파지 중 팔이 벽·문을 누르거나 차체가 끌리면 Isaac 안 pick_guard 가 팔을 즉시 멈춤
#   → 어댑터가 pc_pick 을 끝내고 팔을 빼서 접은 뒤 need_reposition 으로 응답 → 미션이 Arm 을 옮겨(재배치) 처음부터 다시 파지
#   (다시 파지 = pc_pick 새로 실행 → 차체 위치·벽·봉투를 새로 읽음. 틀어진 위치로 2·3차 시도를 계속하던 문제 해결)
GUARD_SCRIPT = REPO_ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/pick_guard.py"
# camera 방식 (12-01, WORKLOG 59): 팀원 점군 파지에서 '손목 카메라 촬영' 만 떼어 온 pc_scan.py → 점군을 Isaac 에 넘김
#   → 우리 nav_pick_bag/pick_place_bags 가 카메라 점군 자리(PointCloudGeometryProvider)로 잡을 곳 계산부터 운반·재배치까지
PC_SCAN_SCRIPT = REPO_ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/pc_scan.py"
PC_SCAN_TIMEOUT_S = 300.0
GUARD_POLL_S = 0.3              # 트립 확인 주기 (팔 정지는 Isaac 안에서 즉시, 여기는 pc_pick 끝내기용)
REPOS_AWAY_M = 0.06             # 재배치: 처음 차체 자리에서 '닿은 곳 반대쪽' 으로 이만큼
STOW_VMAX = 0.4                 # 빼기 속도 (rad/s)
FOLD_VMAX = 0.8                 # 빈손 접기 속도 (팀원 pc_pick 과 같음)
HOME_FOLD_S = 3.0               # 12-02: 스캔 자세 → 홈 한 구간 시간 (wrist_scan 이 홈 → 스캔 자세 갈 때와 같은 3 s)
HOME_FOLD_TIMEOUT_S = 20.0
HOME_FOLD_TOL_DEG = 3.0         # 이 안이면 '접힘'
STOW_STEP_TIMEOUT_S = 30.0      # 12-01: 15 s 로는 6축 240° 회전을 못 끝내 '미접힘' → 미션 HALT
# YOLO 인식 (12-02, WORKLOG 62): yolo_detect.py 를 YOLO 가상환경 파이썬으로 실행 (torch·ultralytics 는 시스템 ROS 파이썬에 없음)
YOLO_PY = os.environ.get("ECHO_YOLO_PY", str(Path.home() / "venvs/yolo/bin/python"))
YOLO_SCRIPT = REPO_ROOT / "isaac_sim/nav2_test/yolo_detect.py"
YOLO_TIMEOUT_S = 120.0          # 스캔 자세 이동 + 모델 준비 + 추론
YOLO_MAX_RANGE_M = 1.6          # Arm 차체 중심 ~ 구역 중심이 이보다 멀면 손목 카메라로 못 봄 → 먼저 구역 앞으로
PLAN_ONLY_TIMEOUT_S = 180.0     # 자리 미리 고르기 (팔 홈 되돌리기 3 s + 계획, 안 되면 재배치 후보 15곳 계산)


def _map_to_world(mx, my, sp):
    """map (= Arm 시작 자세 기준) → 월드. world_to_map 의 역변환"""
    c, s = math.cos(math.radians(sp[2])), math.sin(math.radians(sp[2]))
    return sp[0] + c * mx - s * my, sp[1] + s * mx + c * my


FOLD_HOME_CODE = r"""
import builtins, numpy as np, omni.physx, omni.usd, math
from pxr import UsdPhysics
from isaacsim.core.simulation_manager import SimulationManager
old = getattr(builtins, "_pick_sub", None)                # 스캔 자세 유지 콜백(_scan_step)이 매 스텝 목표를 덮어씀 → 먼저 해제
if old is not None:
    old.unsubscribe(); builtins._pick_sub = None
_v = SimulationManager.get_physics_sim_view().create_articulation_view("/World/arm_amr/base_link")
_n = list(_v.shared_metatype.dof_names)
_ai = np.array([_n.index(f"joint_{i}") for i in range(1, 7)])
_st = omni.usd.get_context().get_stage(); _h = {}
for _pr in _st.Traverse():                                 # 홈 = USD 관절 목표 (pc_pick.HOME_Q_CODE 와 같은 정의)
    if str(_pr.GetPath()).startswith("/World/arm_amr") and _pr.GetName() in [f"joint_{i}" for i in range(1, 7)] and _pr.IsA(UsdPhysics.RevoluteJoint):
        _t = UsdPhysics.DriveAPI(_pr, "angular").GetTargetPositionAttr().Get()
        _h[_pr.GetName()] = math.radians(float(_t or 0.0))
_home = np.array([_h.get(f"joint_{i}", 0.0) for i in range(1, 7)])
_q0 = _v.get_dof_positions().reshape(-1)[_ai].astype(float)
for _j in (0, 5):                                          # 1·6축 ±360° → 가장 가까운 같은 각도 (한 바퀴 안 돌게)
    _home[_j] = min((_home[_j] + k * 2 * math.pi for k in (-1, 0, 1) if abs(_home[_j] + k * 2 * math.pi) <= 2 * math.pi), key=lambda a: abs(a - _q0[_j]))
_mid = _home.copy(); _mid[0] = _q0[0]                      # 1축 유지하고 접기 → 그다음 1축
_FS = {"phase": "fold_home", "done": False, "t": 0.0, "seg": 0, "wps": [_q0, _mid, _home], "err_deg": 99.0}
builtins._m13_state = _FS
def _fold_step(dt):
    if _FS["done"]:                                        # 12-02: 다 접은 뒤엔 목표를 안 씀 (계속 쓰면 버튼 누르기 팔 동작을 홈으로 덮어써
        return                                             #   팔이 안 움직임 → 버튼 0 mm → 엘리베이터 안 옴). 해제는 어댑터가 바로 함
    try:
        _FS["t"] += dt
        s_ = min(1.0, _FS["t"] / __T__); s_ = s_ * s_ * (3.0 - 2.0 * s_)
        a_, b_ = _FS["wps"][_FS["seg"]], _FS["wps"][_FS["seg"] + 1]
        tg_ = _v.get_dof_position_targets().reshape(1, -1).copy()
        tg_[0, _ai] = a_ + (b_ - a_) * s_
        _v.set_dof_position_targets(tg_, np.array([0], dtype=np.int32))
        if s_ >= 1.0 and _FS["seg"] + 2 < len(_FS["wps"]):
            _FS["seg"] += 1; _FS["t"] = 0.0; return
        err_ = float(np.degrees(np.max(np.abs(_v.get_dof_positions().reshape(-1)[_ai] - _home))))
        _FS["err_deg"] = err_
        if not _FS["done"] and s_ >= 1.0 and (err_ < 1.5 or _FS["t"] > __T__ + 5.0):
            _FS["done"] = True
            print(f"[fold] 홈 도착 (관절 오차 {err_:.1f}°)", flush=True)
    except Exception as e_:                                # 물리 뷰 사라짐 등 → 멈추고 밖으로 안 던짐
        _FS["done"] = True; _FS["error"] = repr(e_)[:200]
        s0 = getattr(builtins, "_pick_sub", None)
        if s0 is not None:
            s0.unsubscribe(); builtins._pick_sub = None
builtins._pick_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_fold_step)   # 접기 끝나면 어댑터가 해제 (_fold_home)
print("@@fold", np.round(np.degrees(_q0), 1).tolist(), "->", np.round(np.degrees(_home), 1).tolist())
"""


class IsaacSimAdapter(Node):
    def __init__(self):
        super().__init__("isaac_sim_adapter")
        self.host = self.declare_parameter("isaac_host", ISAAC_HOST).value
        self.port = int(self.declare_parameter("isaac_port", ISAAC_PORT).value)
        self.sp = _arm_spawn()
        cb = ReentrantCallbackGroup()         # 파지(수 분) 중에도 버튼·인식 요청을 받을 수 있게
        self.create_service(DetectTrash, SRV_DETECT, self._on_detect, callback_group=cb)
        self.perception_cli = self.create_client(InferPerception, SRV_PERCEPTION_INFER, callback_group=cb)
        self.create_service(PickTrash, SRV_PICK, self._on_pick, callback_group=cb)
        self.create_service(Trigger, SRV_STOW, self._on_stow_arm, callback_group=cb)
        ActionServer(self, PressButton, ACT_PRESS, execute_callback=self._on_press, goal_callback=self._press_goal, callback_group=cb)
        self.picking = False
        self.pick_mode = self.declare_parameter("pick_mode", os.environ.get("ECHO_PICK", "camera")).value
        self.detect_mode = self.declare_parameter("detect_mode", os.environ.get("ECHO_DETECT", "yolo")).value
        self.vp_mode = os.environ.get("ECHO_VP_MODE", "pitch_fallback")
        # vision_pick 파지용 YOLO: 기본 v9 (문 앞 인식과 같은 모델, 12-02 사용자). v6·v2 또는 .pt 경로로 바꿀 수 있음
        self.vp_model = os.environ.get("ECHO_VP_MODEL", "v9")
        self.vp_run_dir = None
        if self.pick_mode == "vision_pick":
            from datetime import datetime as _dt
            from echo_trash_manipulation.vision_pick.report_viz import get_git_run_info, make_run_dir_name
            _sha, _ = get_git_run_info(REPO_ROOT)
            _ts = _dt.now().strftime("%Y%m%d_%H%M%S")
            self.vp_run_dir = str(REPO_ROOT / "captures" / "vision_pick" / "scenario_runs" / make_run_dir_name(_ts, _sha, self.vp_mode))
        self.get_logger().info(f"파지 방식: {self.pick_mode}" + (f" (vp_mode={self.vp_mode}, 모델 {self.vp_model})" if self.pick_mode == "vision_pick" else "")
                               + f", 인식 방식: {self.detect_mode}")
        self.get_logger().info(f"준비: {SRV_DETECT}, {SRV_PICK} (Service), {ACT_PRESS} (Action) → Isaac {self.host}:{self.port}")

    # --- 공통 ------------------------------------------------------------------
    def _isaac(self, code, timeout=30.0):
        return send_code(code, self.host, self.port, timeout=timeout)

    def _isaac_json(self, expr, timeout=10.0):
        out = self._isaac(f"import builtins, json\nprint('@@' + json.dumps({expr}, default=str, ensure_ascii=False))\n", timeout)
        return json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])

    def _bags(self):
        """nav_spawn_bag 이 놓은 봉투 전부 → [{door_num, door, name, path, spawn_center, center(지금)}]
        12-02 (WORKLOG 65): 문(구역)마다 봉투 여러 개 ('bags' 목록). 예전 파일('bag' 하나)도 읽음"""
        if not TARGET_JSON.is_file():
            return []
        t = json.loads(TARGET_JSON.read_text(encoding="utf-8"))
        doors = t.get("doors", {t.get("door", "?"): t})
        items, seen = [], set()
        for k, v in doors.items():
            for e in (v.get("bags") or [v["bag"]]):
                if e["path"] in seen:
                    continue
                seen.add(e["path"])
                items.append({"door_num": int(v.get("door_num", k.split("_")[1])), "door": k, "name": e.get("name", e["path"].split("/")[3]),
                              "path": e["path"], "spawn_center": e["center"], "center": None})
        if not items:
            return []
        code = ("import omni.usd\nfrom pxr import Usd, UsdGeom\nst = omni.usd.get_context().get_stage()\n"
                "bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])\nout = {}\n"
                f"for p in {[b['path'] for b in items]!r}:\n"
                "    pr = st.GetPrimAtPath(p)\n"
                "    if pr:\n        r = bc.ComputeWorldBound(pr).ComputeAlignedRange(); c = (r.GetMin() + r.GetMax()) * 0.5\n"
                "        out[p] = [c[0], c[1], c[2]]\n")
        out = self._isaac(code + "import json\nprint('@@' + json.dumps(out))\n", timeout=10.0)
        live = json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])
        for b in items:
            b["center"] = live.get(b["path"])
        return items

    def _on_floor(self, b):
        c = b["center"]
        return c is not None and c[2] < BAG_ON_FLOOR_Z and math.hypot(c[0] - b["spawn_center"][0], c[1] - b["spawn_center"][1]) < BAG_MOVED_M

    # --- /echo_trash/detect_trash (Part 3 대역) --------------------------------
    def _on_detect(self, req, resp):
        door = req.room_number % 100 if req.room_number >= 100 else req.room_number
        frame = req.target_frame or "map"
        resp.target.header.frame_id = frame
        resp.target.header.stamp = self.get_clock().now().to_msg()
        if frame not in ("map", "world"):
            resp.detected, resp.message = False, f"시뮬 어댑터는 map / world 만 지원 (요청 {frame})"
            return resp
        if self.detect_mode == "yolo":
            return self._detect_yolo(door, frame, resp)
        try:
            mine = [b for b in self._bags() if b["door_num"] == door]
        except Exception as e:  # noqa: BLE001
            resp.detected, resp.message = False, f"Isaac 연결 실패 ({e})"
            return resp
        left = [b for b in mine if self._on_floor(b)]          # 12-02: 구역에 여러 개 → 아직 바닥에 있는 것 중 첫 번째
        b = left[0] if left else None
        if b is None:
            resp.detected, resp.message = False, f"문{door}: 봉투 없음" + (f" (놓은 {len(mine)}개 모두 치움)" if mine else "")
            self.get_logger().info(f"[detect] 호수 {req.room_number} → 없음")
            return resp
        x, y, z = b["center"]
        if frame == "map":
            x, y, _ = world_to_map(x, y, 0.0, self.sp)
        resp.detected = True
        resp.target.point.x, resp.target.point.y, resp.target.point.z = float(x), float(y), float(z)
        resp.message = f"{b['door']} {b['name']} (시뮬 정답 위치, 구역에 남은 봉투 {len(left)}개)"
        self.get_logger().info(f"[detect] 호수 {req.room_number} → {frame} ({x:.3f}, {y:.3f}, {z:.3f}) {resp.message}")
        return resp

    def _detect_yolo(self, door, frame, resp):
        """손목 D455 + YOLO v9 → 봉투 위치 → 그 점군으로 지금 자리에서 잡히는지 계획만 (12-02, WORKLOG 62)"""
        def fail(msg, **kw):
            resp.detected = False
            resp.message = json.dumps({"source": "yolo", "message": msg, **kw}, ensure_ascii=False, default=str)
            self.get_logger().warn(f"[detect] 문{door} YOLO: {msg}")
            return resp
        if door not in DOOR_NAMES:
            return fail("모르는 문")
        dname = DOOR_NAMES[door]
        t = json.loads(TARGET_JSON.read_text(encoding="utf-8")) if TARGET_JSON.is_file() else {}
        tdoors = t.get("doors", {})
        d = tdoors.get(dname) or {}
        zone = d.get("zone_center") or (d.get("bag", {}).get("center") or [None, None])[:2]
        if zone[0] is None:
            return fail(f"{dname} 점선 구역 정보 없음 (nav_spawn_bag 확인)")
        if self.picking:
            return fail("파지 중이라 인식 못 함")
        try:
            a = self._isaac_json("__import__('numpy').round(__import__('isaacsim.core.prims', fromlist=['SingleXFormPrim'])"
                                 ".SingleXFormPrim('/World/arm_amr/base_link').get_world_pose()[0], 3).tolist()")
        except Exception as e:  # noqa: BLE001
            return fail(f"Isaac 연결 실패 ({e})")
        far = math.hypot(a[0] - zone[0], a[1] - zone[1])
        if far > YOLO_MAX_RANGE_M:
            return fail(f"Arm 이 구역에서 {far:.2f} m (> {YOLO_MAX_RANGE_M}) → 먼저 구역 앞으로")
        self.picking = True
        scanned = False                                          # 팔을 스캔 자세로 내밀었는지 (스캔 실행 = 내밂)
        try:
            self.get_logger().info(f"[detect] 문{door} 손목 카메라로 구역 {zone} 인식 ({self.vp_model})")
            scanned = True
            Y = self._detect_via_resident_node(door, dname, zone, d)
            if Y is None:
                # 상주 인지 노드 미기동 시 기존 subprocess(yolo_detect.py)로 안전 폴백
                self.get_logger().info("[detect] 상주 인지 노드 미응답 → yolo_detect.py 폴백 실행")
                cmd = [YOLO_PY, str(YOLO_SCRIPT), "--door", str(door), "--json", "--zone", f"{zone[0]},{zone[1]}",
                       "--host", str(self.host), "--port", str(self.port)]
                try:
                    r = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=YOLO_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    return fail(f"YOLO 시간 초과 ({YOLO_TIMEOUT_S:.0f} s)")
                except FileNotFoundError:
                    return fail(f"YOLO 파이썬 없음: {YOLO_PY} (ECHO_YOLO_PY 로 지정)")
                for ln in r.stderr.splitlines()[-12:]:
                    if ln.strip():
                        self.get_logger().info(f"  [yolo] {ln}")
                line = next((ln for ln in r.stdout.splitlines() if ln.startswith("@@")), None)
                if line is None:
                    return fail(f"YOLO 결과 없음 (코드 {r.returncode}): {r.stderr[-300:]}")
                Y = json.loads(line[2:])
            info = {k: Y.get(k) for k in ("conf", "world_xy", "center_xy", "width_m", "top_z", "err_cm", "from_zone_cm", "image", "others", "infer_ms")}
            if not Y.get("found"):
                return fail(Y.get("message", "봉투 감지 없음"), **info)
            wx, wy = Y["world_xy"]
            # 시뮬 관리용: 찾은 위치의 봉투 prim (파지 스크립트가 봉투 강체를 알아야 함). 위치 판단에는 안 씀
            bags = [b for b in self._bags() if self._on_floor(b)]      # 이미 바구니에 실은 봉투는 빼고
            cand = sorted(((math.hypot(b["center"][0] - wx, b["center"][1] - wy), i) for i, b in enumerate(bags)))
            if not cand or cand[0][0] > BAG_MATCH_M:
                return fail(f"찾은 위치 ({wx:.2f}, {wy:.2f}) 근처 {BAG_MATCH_M} m 안에 봉투 없음 (오인식?)", **info)
            b = bags[cand[0][1]]
            n_b, bname = b["door_num"], b["name"]
            info["left_in_zone"] = sum(1 for x in bags if x["door_num"] == n_b)      # 기록용 (시뮬 정답, 판단에는 안 씀)
            payload = {"door": DOOR_NAMES[n_b], "bag_name": bname, "bag_path": b["path"], "views": ["yolo"],
                       "n_raw": int(Y.get("mask_px") or 0), "pts_world": Y["pts_world"], "source": "yolo",
                       "center_xy": Y.get("center_xy"), "t": time.time()}
            plan = self._plan_here(DOOR_NAMES[n_b], payload, b["path"])
            info.update(plan=plan.get("plan"), plan_message=plan.get("message"), suggested_base_pose=plan.get("suggested_base_pose"),
                        expected=plan.get("expected"), bag=bname)
            z = 0.5 * float(Y.get("top_z") or 0.36)
            x, y = (wx, wy)
            if frame == "map":
                x, y, _ = world_to_map(wx, wy, 0.0, self.sp)
            resp.detected = True
            resp.target.point.x, resp.target.point.y, resp.target.point.z = float(x), float(y), float(z)
            resp.message = json.dumps({"source": "yolo", "message": f"YOLO 봉투 신뢰도 {Y.get('conf')}", **info}, ensure_ascii=False, default=str)
            self.get_logger().info(f"[detect] 문{door} → 월드 ({wx:.3f}, {wy:.3f}) 신뢰도 {Y.get('conf')}, 구역 중심에서 {Y.get('from_zone_cm')} cm, "
                                   f"정답 대비 {Y.get('err_cm')} cm / 자리 판단: {plan.get('plan')} {plan.get('suggested_base_pose') or ''}")
            return resp
        finally:
            if scanned and not resp.detected:                    # 봉투 없음(다 집음) → 내민 팔 접고 응답
                try:
                    err = self._fold_home(f"문{door} 봉투 없음")
                except Exception as e:  # noqa: BLE001
                    self.get_logger().error(f"[fold] 문{door} 접기 실패: {e}"); err = 99.0
                if err >= HOME_FOLD_TOL_DEG:                     # 못 접음 → 미션이 주행하지 않게 (pick 의 arm_not_stowed 와 같은 뜻)
                    try:
                        m = json.loads(resp.message or "{}")
                    except ValueError:
                        m = {"message": resp.message}
                    m.update(arm_not_stowed=True, fold_err_deg=round(err, 1))
                    resp.message = json.dumps(m, ensure_ascii=False, default=str)
            self.picking = False

    def _detect_via_resident_node(self, door: int, dname: str, zone, target_entry: dict):
        """상주 인지 노드(/echo_trash/perception/infer, mode=detect_3d) 호출. 미기동 시 None 반환."""
        if not self.perception_cli.wait_for_service(timeout_sec=1.5):
            return None
        import yolo_detect as yd

        yd.ISAAC_HOST = str(self.host)
        if not yd.scan_door(dname, self.port, zone):
            return {"found": False, "message": "스캔 자세 실패"}
        try:
            M = yd.cam_world_matrix(self.port)
        except Exception as exc:  # noqa: BLE001
            return {"found": False, "message": f"카메라 자세 조회 실패: {exc}"}

        req = InferPerception.Request()
        req.mode = "detect_3d"
        req.request_json = json.dumps(
            {
                "door": int(door),
                "zone_xy": [float(zone[0]), float(zone[1])] if zone else None,
                "cam_world_matrix": M.tolist(),
                "require_fresh": True,
                "grab_timeout_s": 5.0,
            },
            ensure_ascii=False,
        )
        fut = self.perception_cli.call_async(req)
        t0 = time.time()
        while not fut.done() and (time.time() - t0) < 20.0:
            time.sleep(0.05)
        if not fut.done():
            return {"found": False, "message": "상주 인지 서비스 응답 시간 초과 (20 s)"}
        resp = fut.result()
        if not resp.success:
            return {"found": False, "message": resp.message or "상주 인지 오류"}
        Y = json.loads(resp.result_json)
        if Y.get("found") and target_entry:
            gts = [e["center"] for e in (target_entry.get("bags") or ([target_entry["bag"]] if target_entry.get("bag") else []))]
            if gts:
                wx, wy = Y["world_xy"]
                gt = min(gts, key=lambda c: math.hypot(wx - c[0], wy - c[1]))
                Y["err_cm"] = round(100.0 * math.hypot(wx - gt[0], wy - gt[1]), 1)
        self.get_logger().info(
            f"  [perception_node] 추론 {Y.get('infer_ms')} ms | found={Y.get('found')} | "
            f"conf={Y.get('conf')} | others={Y.get('others')}"
        )
        return Y

    def _plan_here(self, door_name, payload, bag_path=None):
        """YOLO 점군으로 우리 파지 계획만 세워 봄 (nav_pick_bag + builtins._plan_only). 팔은 홈으로 접기만"""
        fp = str(PICK_SCRIPT.resolve())
        try:
            self._isaac("import builtins, numpy as np\nbuiltins._pc_scan = " + repr(payload)
                        + "\nbuiltins._pc_scan['pts_world'] = np.array(builtins._pc_scan['pts_world'], dtype=float)"
                        + "\nbuiltins._plan_only = True\nprint('ok')\n")
            out = self._isaac(f"import builtins\nbuiltins._nav_pick_door = {door_name!r}\nbuiltins._nav_drop_slot = 0\n"
                              f"builtins._nav_pick_bag_path = {bag_path!r}\n"
                              f"__file__ = {fp!r}\nexec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n", timeout=60.0)
            if "Traceback" in out or out.startswith("error"):
                return {"plan": "error", "message": out[-300:]}
            t0 = time.time()
            while time.time() - t0 < PLAN_ONLY_TIMEOUT_S:
                time.sleep(POLL_S)
                S = self._isaac_json("{'done': bool((getattr(builtins, '_m13_state', None) or {}).get('done')), "
                                     "'result': (getattr(builtins, '_m13_state', None) or {}).get('result')}")
                if S.get("done"):
                    res = S.get("result") or {}
                    if res.get("plan_only") and res.get("success"):
                        return {"plan": "ok_here", "message": res.get("message")}
                    if res.get("need_reposition") and res.get("suggested_base_pose"):
                        return {"plan": "reposition", "message": res.get("reposition_reason") or res.get("message"),
                                "suggested_base_pose": res["suggested_base_pose"], "expected": res.get("expected")}
                    return {"plan": "no_pose", "message": res.get("message")}
            return {"plan": "timeout", "message": f"계획 {PLAN_ONLY_TIMEOUT_S:.0f} s 초과"}
        except Exception as e:  # noqa: BLE001
            return {"plan": "error", "message": str(e)}
        finally:
            try:   # 다음 진짜 파지는 평소대로 (camera 면 pc_scan 이 새 점군을 넣음, classic 이면 USD 메시)
                self._isaac("import builtins\nbuiltins._plan_only = False\nbuiltins._pc_scan = None\n"
                            "for k in ('_pick_sub', '_nav_reset_sub', '_nav_reset_upd'):\n"
                            "    s_ = getattr(builtins, k, None)\n    if s_ is not None: s_.unsubscribe(); setattr(builtins, k, None)\n")
            except Exception:  # noqa: BLE001
                pass

    # --- /echo_trash/pick_and_load (Part 4) ------------------------------------
    def _on_pick(self, req, resp):
        if self.picking:
            resp.success, resp.message = False, json.dumps({"success": False, "message": "이미 파지 중"}, ensure_ascii=False)
            return resp
        p, frame = req.target.point, req.target.header.frame_id or "map"
        wx, wy = (p.x, p.y) if frame == "world" else _map_to_world(p.x, p.y, self.sp)
        try:
            bags = self._bags()
        except Exception as e:  # noqa: BLE001
            resp.success, resp.message = False, json.dumps({"success": False, "message": f"Isaac 연결 실패 ({e})"}, ensure_ascii=False)
            return resp
        floor = [b for b in bags if self._on_floor(b)] or [b for b in bags if b["center"] is not None]
        cand = sorted(((math.hypot(b["center"][0] - wx, b["center"][1] - wy), i) for i, b in enumerate(floor)))
        if not cand or cand[0][0] > BAG_MATCH_M:
            resp.success = False
            resp.message = json.dumps({"success": False, "need_reposition": False,
                                       "message": f"요청 좌표 월드 ({wx:.2f}, {wy:.2f}) 근처 {BAG_MATCH_M} m 안에 봉투 없음"}, ensure_ascii=False)
            return resp
        b = floor[cand[0][1]]
        door, slot = DOOR_NAMES[b["door_num"]], max(0, int(req.current_load_count))
        self.get_logger().info(f"[pick] 월드 ({wx:.2f}, {wy:.2f}) → {door} {b['name']} ({cand[0][0] * 100:.0f} cm), 바구니 {slot}번째 칸")
        fp = str(PICK_SCRIPT.resolve())
        code = (f"import builtins\nbuiltins._nav_pick_door = {door!r}\nbuiltins._nav_drop_slot = {slot}\n"
                f"builtins._nav_pick_bag_path = {b['path']!r}\n"
                f"__file__ = {fp!r}\nexec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n")
        self.picking = True
        proc, timeout = None, PICK_TIMEOUT_S
        try:
            if self.pick_mode == "vision_pick":
                return self._vision_pick(door, slot, wx, wy, b["path"], resp)
            if self.pick_mode == "camera":
                r = self._camera_scan(door, resp, b["path"])     # 실패·감시 정지면 응답 dict 를 담은 resp, 성공이면 None → 아래 우리 파지로
                if r is not None:
                    return r
            elif self.pick_mode == "classic":
                self._isaac("import builtins\nbuiltins._pc_scan = None\n")   # 예전 카메라 점군이 남아 있으면 안 씀
            if self.pick_mode == "pointcloud":
                # changro 점군 파지: 진행 상태를 jhk 와 같은 builtins._m13_state 에 씀 → 아래 감시 그대로
                # 손목 카메라 연결 캐시(_clg)가 지금 장면에 없는 렌더 출력을 가리키면 지움 (장면을 새로 연 뒤 재사용 → 영상 못 받음, 12-01)
                self._isaac("import builtins, omni.usd\nc = getattr(builtins, '_clg', None)\n"
                            "p = getattr((c or {}).get('rp_w'), 'path', None) if isinstance(c, dict) else None\n"
                            "if c is not None and (not p or not omni.usd.get_context().get_stage().GetPrimAtPath(p)):\n"
                            "    print('[adapter] 예전 장면의 손목 카메라 연결(_clg) 지움', p)\n    builtins._clg = None\n")
                self._isaac("import builtins\nbuiltins._m13_state = {'phase': 'pc_start', 'done': False}\n")
                gp = str(GUARD_SCRIPT.resolve())
                out_g = self._isaac(f"__file__ = {gp!r}\nexec(compile(open({gp!r}, encoding='utf-8').read(), {gp!r}, 'exec'), globals())\n"
                                    "import builtins\nbuiltins._pg_arm()\n")
                if "Traceback" in out_g:
                    self.get_logger().warn("[guard] 감시 시작 실패 (감시 없이 진행): " + out_g[-300:])
                proc = subprocess.Popen([sys.executable, str(PC_PICK_SCRIPT), "--door", door, "--host", self.host, "--port", str(self.port),
                                         "--remote-repo", str(REPO_ROOT)], cwd=str(REPO_ROOT))
                self.get_logger().info(f"[pick] 점군 파지 시작 (pc_pick.py pid {proc.pid})")
                out, timeout = "", PC_PICK_TIMEOUT_S
            else:
                out = self._isaac(code, timeout=120.0)
            if "Traceback" in out or out.startswith("error"):
                resp.success = False
                resp.message = json.dumps({"success": False, "need_reposition": False, "message": "파지 시작 실패: " + out[-400:]}, ensure_ascii=False)
                return resp
            t0, phase = time.time(), None
            while time.time() - t0 < timeout:
                if proc is not None:
                    G = self._guard_status()
                    if G.get("tripped") and not G.get("pc_done"):
                        return self._guard_recover(proc, G, door, resp)
                if proc is not None and proc.poll() is not None and proc.returncode not in (0, 1):
                    resp.success = False     # pc_pick 이 결과를 못 쓰고 죽음 (0 = 성공, 1 = 실패 결과 씀)
                    resp.message = json.dumps({"success": False, "need_reposition": False, "message": f"pc_pick 비정상 종료 (코드 {proc.returncode})"}, ensure_ascii=False)
                    return resp
                time.sleep(GUARD_POLL_S if proc is not None else POLL_S * 4)
                try:
                    S = self._isaac_json("{'done': bool((getattr(builtins, '_m13_state', None) or {}).get('done')), "
                                         "'phase': (getattr(builtins, '_m13_state', None) or {}).get('phase'), "
                                         "'result': (getattr(builtins, '_m13_state', None) or {}).get('result')}")
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn(f"[pick] 상태 확인 실패 ({e})"); continue
                if S.get("phase") != phase:
                    phase = S.get("phase"); self.get_logger().info(f"[pick] {door}: {phase}")
                if S.get("done"):
                    if proc is not None:
                        G = self._guard_status(disarm=True)
                        self.get_logger().info(f"[guard] 파지 중 최대 접촉 {G.get('f_max', 0):.0f} N {G.get('f_max_pair')}, 차체 끌림 {G.get('drift')}, "
                                               f"팔 접촉 쌍 {G.get('n_arm_pairs', 0)}개(봉투 포함)")
                    res = S.get("result") or {}
                    resp.success = bool(res.get("success"))
                    resp.message = json.dumps(res, ensure_ascii=False, default=str)
                    self.get_logger().info(f"[pick] 끝: success={resp.success} {res.get('message', '')} ({time.time() - t0:.0f} s)")
                    return resp
            # 시간 초과 → 팔이 움직이는 채로 로봇이 출발하지 않게 파지부터 멈춤
            if proc is not None and proc.poll() is None:
                proc.terminate()
            self._isaac("import builtins\nfor k in ('_pick_sub', '_nav_reset_sub', '_nav_reset_upd', '_look_sub'):\n"
                        "    s = getattr(builtins, k, None)\n    if s is not None: s.unsubscribe(); setattr(builtins, k, None)\n", 10.0)
            resp.success = False
            resp.message = json.dumps({"success": False, "need_reposition": False, "message": f"pick_timeout (phase {phase})"}, ensure_ascii=False)
            return resp
        finally:
            self.picking = False
            if self.pick_mode == "pointcloud":
                try:
                    self._isaac("import builtins\nf = getattr(builtins, '_pg_disarm', None)\nif f: f()\n", 10.0)
                except Exception:  # noqa: BLE001
                    pass

    def _segment_frames_via_resident_node(self, frames_file: str, target_xy_world=None, bag_class: str = "trash_bag") -> str:
        """상주 인지 노드(/echo_trash/perception/infer, mode=segment_frames) 직접 호출 (subprocess 0회)."""
        req = InferPerception.Request()
        req.mode = "segment_frames"
        req.request_json = json.dumps(
            {
                "frames_file": str(frames_file),
                "target_xy_world": [float(target_xy_world[0]), float(target_xy_world[1])] if target_xy_world else None,
                "bag_class": bag_class,
            },
            ensure_ascii=False,
        )
        fut = self.perception_cli.call_async(req)
        t0 = time.time()
        while not fut.done() and (time.time() - t0) < 30.0:
            time.sleep(0.03)
        if not fut.done():
            raise RuntimeError("상주 인지 노드 segment_frames 응답 시간 초과 (30 s)")
        resp = fut.result()
        if not resp.success:
            raise RuntimeError(f"상주 인지 노드 segment_frames 오류: {resp.message}")
        return str(json.loads(resp.result_json)["segs_file"])

    # --- vision_pick 방식 (Part 3/4 Look-then-Move, 12-02 통합) ---------------------
    def _vision_pick(self, door, slot, wx, wy, bag_path, resp):
        """Part 3 vision_pick 한 번 → 우리 미션 흐름에 맞춰 응답.
        - 상주 인지 노드가 떠 있으면 subprocess 없이 인프로세스 직접 호출(모델 중복 로드 0회)
        - 봉투 고르기: 미션이 요청한 좌표 근처 봉투를 우선 (한 구역 여러 개)
        - 실패 + 갈 자리 제안(M4)이 있으면 need_reposition → 미션 REPOSITION (최대 3회, 방향까지 맞춤 use_yaw)
        - 접기 실패면 arm_not_stowed → 미션 정지"""
        import yolo_detect
        model = str(yolo_detect.weights_path(self.vp_model))
        self.get_logger().info(f"[pick] vision_pick 시작 ({door}, 목표 월드 ({wx:.2f}, {wy:.2f}), 칸 {slot}, "
                               f"vp_mode={self.vp_mode}, 모델 {self.vp_model})")
        t0 = time.time()
        vres = {"ok": False, "reason": "vp_no_result"}
        if self.perception_cli.wait_for_service(timeout_sec=1.5):
            # 상주 인지 노드 직결 → subprocess 없이 인프로세스 실행
            self.get_logger().info("[pick] 상주 인지 노드 직결 (subprocess 0회)")
            try:
                # import 도 try 안에서 (실패하면 예외가 콜백 밖으로 새어 미션이 응답을 영영 못 받음 → 실패로 대답)
                from echo_trash_manipulation.vision_pick.nav_vision_bridge import run_full_vision_pick_and_load
                vres = run_full_vision_pick_and_load(
                    host=self.host,
                    port=self.port,
                    door_name=door,
                    slot_idx=slot,
                    model_name=model,
                    vp_mode=self.vp_mode,
                    run_dir=self.vp_run_dir,
                    on_live_line=lambda ln: self.get_logger().info("  [VP-LIVE] " + ln),
                    target_xy_world=(wx, wy),
                    gt_bag_path=bag_path,
                    resident_infer_fn=self._segment_frames_via_resident_node,
                )
            except Exception as e:  # noqa: BLE001
                vres = {"ok": False, "reason": f"vp_inproc_error: {e}"}
        else:
            # 폴백: 상주 인지 노드 미기동 시 기존 subprocess 실행
            cmd = [YOLO_PY, "-m", "echo_trash_manipulation.vision_pick.nav_vision_bridge", "--door", door, f"--target={wx},{wy}",
                   "--slot", str(slot), "--model", model, "--vp-mode", self.vp_mode, "--gt-bag-path", bag_path,
                   "--host", self.host, "--port", str(self.port)] + (["--run-dir", self.vp_run_dir] if self.vp_run_dir else [])
            tail = []
            if not Path(YOLO_PY).is_file():
                vres = {"ok": False, "reason": f"vp_no_yolo_python ({YOLO_PY}, ECHO_YOLO_PY 로 지정)"}
            else:
                try:
                    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    for line in proc.stdout:
                        line = line.rstrip()
                        tail = (tail + [line])[-8:]
                        if line.startswith("VP_RESULT:"):
                            vres = json.loads(line[len("VP_RESULT:"):])
                        elif line.startswith("[VP-LIVE]"):
                            self.get_logger().info("  " + line)
                        elif line and ("error" in line.lower() or "Traceback" in line):
                            self.get_logger().warn("  [VP] " + line[-300:])
                        if time.time() - t0 > PICK_TIMEOUT_S:
                            proc.kill()
                            vres = {"ok": False, "reason": "vp_timeout"}
                            break
                    rc = proc.wait(timeout=10)
                    if vres.get("reason") == "vp_no_result":
                        vres["detail"] = f"브리지 종료 코드 {rc}, 마지막 출력: " + " | ".join(tail)
                except Exception as e:  # noqa: BLE001
                    vres = {"ok": False, "reason": f"vp_bridge_error: {e}"}
        if not vres.get("ok") and vres.get("detail"):
            self.get_logger().error(f"  [VP] {vres.get('reason')}: {str(vres['detail'])[-600:]}")
        ok = bool(vres.get("ok"))       # 단계별 줄은 위 [VP-LIVE] 로 이미 찍힘
        # 파지 성공 시에는 직후 mission_runner가 같은 구역을 재스캔(DETECTING)하므로
        # 불필요한 중간 홈 복귀 왕복을 생략한다 (재스캔 후 빈 구역이면 _on_detect가 1회 접고,
        # 미션이 바로 출발할 때는 /echo_trash/stow_arm으로 접음). 실패/재배치 시에는 즉시 안전 접기.
        if ok:
            err, stowed = 0.0, True
        else:
            try:
                err = self._fold_home("vision_pick 실패/재배치 전 접기")
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f"[fold] 접기 실패: {e}")
                err = 99.0
            stowed = err < HOME_FOLD_TOL_DEG
        sp = vres.get("suggested_base_pose")
        msg = (f"vision_pick_ok ({vres.get('used_strategy')}@{vres.get('used_pitch_deg')}°, clr={vres.get('min_clr_cm')}cm, "
               f"힘 유지 {vres.get('force_hold_steps', 0)}회)" if ok else f"vp_{vres.get('reason', 'failed')}")
        res = {"success": ok, "need_reposition": bool(not ok and sp and stowed), "message": msg,
               "run_dir": vres.get("run_dir", "")}
        if not ok:
            res["reposition_reason"] = f"vp_{str(vres.get('reason', 'failed')).split(':')[0]}"
            if sp:
                res.update(suggested_base_pose=sp, use_yaw=True)
        if not stowed:
            res.update(arm_not_stowed=True, fold_err_deg=round(err, 1))
        self.get_logger().info(f"[pick] vision_pick 끝: success={ok} {msg} ({time.time() - t0:.0f} s)"
                               + (f", 갈 자리 제안 {sp}" if sp and not ok else ""))
        resp.success = ok
        resp.message = json.dumps(res, ensure_ascii=False, default=str)
        return resp

    def _on_stow_arm(self, _req, resp):
        """미션 출발 직전 안전 홈 복귀 서비스 (/echo_trash/stow_arm)."""
        try:
            err = self._fold_home("미션 출발 전 접기")
            resp.success = bool(err < HOME_FOLD_TOL_DEG)
            resp.message = f"stowed (err={err:.1f} deg)" if resp.success else f"fold_err={err:.1f} deg"
        except Exception as e:  # noqa: BLE001
            resp.success = False
            resp.message = f"stow_error: {e}"
        return resp

    # --- camera 방식: 손목 카메라 촬영 (pc_scan.py) -------------------------------
    def _camera_scan(self, door, resp, bag_path=None):
        """촬영만 실행 → builtins._pc_scan 에 점군. 촬영 이동 중에도 pick_guard 감시 (팔이 팀원 제어기 _clg 로 움직임)."""
        self._isaac("import builtins, omni.usd\nbuiltins._pc_scan = None\nc = getattr(builtins, '_clg', None)\n"
                    "p = getattr((c or {}).get('rp_w'), 'path', None) if isinstance(c, dict) else None\n"
                    "if c is not None and (not p or not omni.usd.get_context().get_stage().GetPrimAtPath(p)):\n"
                    "    builtins._clg = None\n"
                    "builtins._m13_state = {'phase': 'scan_start', 'done': False}\n")
        gp = str(GUARD_SCRIPT.resolve())
        out_g = self._isaac(f"__file__ = {gp!r}\nexec(compile(open({gp!r}, encoding='utf-8').read(), {gp!r}, 'exec'), globals())\n"
                            "import builtins\nbuiltins._pg_arm()\n")
        if "Traceback" in out_g:
            self.get_logger().warn("[guard] 감시 시작 실패 (감시 없이 촬영): " + out_g[-300:])
        proc = subprocess.Popen([sys.executable, str(PC_SCAN_SCRIPT), "--door", door, "--host", self.host, "--port", str(self.port)]
                                + (["--bag-path", bag_path] if bag_path else []), cwd=str(REPO_ROOT))
        self.get_logger().info(f"[pick] 손목 카메라 촬영 시작 (pc_scan.py pid {proc.pid})")
        t0 = time.time()
        while proc.poll() is None:
            if time.time() - t0 > PC_SCAN_TIMEOUT_S:
                proc.terminate()
                resp.success = False
                resp.message = json.dumps({"success": False, "need_reposition": False, "message": "촬영 시간 초과"}, ensure_ascii=False)
                return resp
            G = self._guard_status()
            if G.get("tripped") and not G.get("pc_done"):
                return self._guard_recover(proc, G, door, resp)
            time.sleep(GUARD_POLL_S)
        self._guard_status(disarm=True)
        info = {}
        try:
            info = json.loads((REPO_ROOT / "logs/pc_scan" / door / "scan.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
        if proc.returncode != 0:
            resp.success = False
            resp.message = json.dumps({"success": False, "need_reposition": False,
                                       "message": "촬영 실패: " + str(info.get("message", f"코드 {proc.returncode}"))}, ensure_ascii=False)
            return resp
        self.get_logger().info(f"[pick] 촬영 끝 ({time.time() - t0:.0f} s): 시점 {info.get('views')}, 점 {info.get('n_raw')} → {info.get('n_sent')} "
                               f"→ 우리 파지(nav_pick_bag)로")
        return None

    # --- 파지 안전 감시 (pick_guard) --------------------------------------------
    def _fold_home(self, why):
        """12-02: 팔을 홈(USD 관절 목표 = 접은 자세)으로. YOLO 가 구역에서 봉투를 못 찾으면 스캔 자세(앞으로 0.4 m 내밂)로
        남아 그대로 주행 → 엘리베이터 버튼 앞에서 그리퍼가 Tray 에 걸림 (WORKLOG 67). 다 집었다고 판단한 뒤 꼭 접고 떠남.
        순서: 1축(몸통 방향) 유지하고 나머지 접기 → 1축 홈 (스캔 자세로 갈 때 거꾸로, 바구니·벽 안 쓸게). 남은 최대 오차(°)"""
        code = FOLD_HOME_CODE.replace("__T__", str(HOME_FOLD_S))
        out = self._isaac(code, 10.0)
        if "@@fold" not in out:
            raise RuntimeError(f"접기 시작 실패: {out[-300:]}")
        t0 = time.time()
        while time.time() - t0 < HOME_FOLD_TIMEOUT_S:
            time.sleep(POLL_S)
            S = self._isaac_json("dict((getattr(builtins, '_m13_state', None) or {}), wps=None)")
            if S.get("phase") == "fold_home" and S.get("done"):
                break
        err = float(S.get("err_deg", 99.0))
        # 접기 콜백 해제 (안 하면 매 물리 스텝 남아 있음 → 다른 팔 동작과 겹칠 위험). 팔 목표는 홈에 그대로 남음
        self._isaac("import builtins\ns_ = getattr(builtins, '_pick_sub', None)\n"
                    "if s_ is not None and (getattr(builtins, '_m13_state', None) or {}).get('phase') == 'fold_home':\n"
                    "    s_.unsubscribe(); builtins._pick_sub = None\n", 10.0)
        self.get_logger().info(f"[fold] {why} → 팔 홈으로 접기 {'완료' if err < HOME_FOLD_TOL_DEG else '미완'} (남은 오차 {err:.1f}°, {time.time() - t0:.1f} s)")
        return err

    def _guard_status(self, disarm=False):
        try:
            G = self._isaac_json("dict(getattr(builtins, '_pick_guard', None) or {}, q_hist=None, "
                                 "pc_done=bool((getattr(builtins, '_m13_state', None) or {}).get('done')))")
            if disarm:
                self._isaac("import builtins\nf = getattr(builtins, '_pg_disarm', None)\nif f: f()\n", 10.0)
            return G
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"[guard] 상태 확인 실패 ({e})")
            return {}

    def _arm_goto(self, q, vmax=STOW_VMAX, timeout=STOW_STEP_TIMEOUT_S):
        """팀원 팔 제어 캐시(_clg)로 관절 목표 → 도달까지 대기. 남은 최대 오차(rad)."""
        self._isaac(f"import builtins, numpy as np\nc = builtins._clg\nc['arm_vmax'] = {vmax}\nc['q_target'] = np.array({[float(x) for x in q]})\n", 10.0)
        t0, err = time.time(), 9.0
        while time.time() - t0 < timeout:
            time.sleep(0.2)
            cur = self._isaac_json("builtins._clg['v'].get_dof_positions().reshape(-1)[builtins._clg['ai']].astype(float).tolist()")
            err = max(abs(a - b) for a, b in zip(cur, q))
            if err < 0.03:
                break
        return err

    def _guard_recover(self, proc, G, door, resp):
        """트립 → pc_pick 끝냄 → 그리퍼 연 채로 들어온 쪽(트립 0.8 s 전 자세)으로 빼고 → 접기 → 제어 해제 → 재배치 요청."""
        why = (f"팔 접촉: {str(G.get('link', '')).split('/')[-1]} ↔ {G.get('other')} {G.get('force_n')} N" if G.get("reason") == "arm_contact"
               else f"차체 끌림 {G.get('drift_m', 0) * 100:.1f} cm / {G.get('drift_deg', 0):.1f}°")
        self.get_logger().warn(f"[guard] {door}: 정지 — {why} → pc_pick 중단, 팔 빼서 접고 재배치 요청")
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        stowed = False
        try:
            sys.path.insert(0, str(REPO_ROOT / "changro_integration"))
            import pc_pick as _pc  # noqa: E402  (접기·해제 코드를 팀원 것 그대로 사용)
            self._isaac("import builtins\nbuiltins._pg_release()\nbuiltins._clg['grip_slide_target'] = 0.0\n", 10.0)
            time.sleep(1.0)                                            # 그리퍼 열림
            if G.get("q_safe"):
                e0 = self._arm_goto(G["q_safe"])                      # 들어온 경로로 빼기
                self.get_logger().info(f"[guard] 빼기 오차 {math.degrees(e0):.1f}°")
            hq = json.loads(next(l for l in self._isaac(_pc.HOME_Q_CODE, 10.0).splitlines() if l.startswith("@@"))[2:])
            if all(v is not None for v in hq):
                q = self._isaac_json("builtins._clg['v'].get_dof_positions().reshape(-1)[builtins._clg['ai']].astype(float).tolist()")
                for j in (0, 5):                                       # 1축·6축은 ±360° → 지금 각도에서 가장 가까운 같은 자세 (불필요한 한 바퀴 방지)
                    cands = [hq[j] + k * 2 * math.pi for k in (-1, 0, 1) if abs(hq[j] + k * 2 * math.pi) <= 2 * math.pi]
                    hq[j] = min(cands, key=lambda a1, j=j: abs(a1 - q[j]))
                self._arm_goto([q[0]] + list(hq[1:]), FOLD_VMAX)     # 1축 유지하고 접기 (바구니·벽 안 쓸게, 팀원 순서)
                err = self._arm_goto(hq, FOLD_VMAX)
                stowed = err < 0.05
                self.get_logger().info(f"[guard] 접기 오차 {math.degrees(err):.1f}°")
            self._isaac(_pc.RELEASE_CODE, 10.0)                       # 팀원 팔 제어·바퀴 브레이크 해제
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"[guard] 빼기·접기 실패: {e}")
        G2 = self._guard_status(disarm=True)
        self.get_logger().info(f"[guard] 접기 {'완료' if stowed else '미완'}, 지금 차체 끌림 {G2.get('drift')}, 팔 접촉 쌍 {G2.get('n_arm_pairs', 0)}개")
        b0 = G.get("base0") or [0.0, 0.0, 0.0]
        x, y = b0[0], b0[1]
        p = G.get("point")
        if p:                                                          # 닿은 곳 반대쪽으로 조금 (자리·방향은 처음 차체 기준으로 되돌림)
            dx, dy = b0[0] - p[0], b0[1] - p[1]
            n = math.hypot(dx, dy)
            if n > 1e-3:
                x, y = b0[0] + REPOS_AWAY_M * dx / n, b0[1] + REPOS_AWAY_M * dy / n
        res = {"success": False, "need_reposition": stowed, "arm_not_stowed": not stowed,
               "reposition_reason": G.get("reason"), "message": f"pick_guard: {why}",
               "suggested_base_pose": {"frame": "world", "x": round(x, 3), "y": round(y, 3), "yaw_deg": round(math.degrees(b0[2]), 1)},
               "guard": {k: G.get(k) for k in ("reason", "link", "other", "force_n", "point", "drift", "base0")}}
        try:
            self._isaac("import builtins\nbuiltins._m13_state = " + repr({"phase": "pc_guard_stop", "done": True, "result": res}) + "\n", 10.0)
        except Exception:  # noqa: BLE001
            pass
        resp.success = False
        resp.message = json.dumps(res, ensure_ascii=False, default=str)
        return resp

    # --- /echo_trash/press_button (Part 4) -------------------------------------
    def _press_goal(self, goal):
        return GoalResponse.ACCEPT if goal.button in BUTTONS else GoalResponse.REJECT

    def _on_press(self, gh):
        which = gh.request.button
        res, fb = PressButton.Result(), PressButton.Feedback()
        self.get_logger().info(f"[press] {which}")
        try:
            out = self._isaac(f"import builtins\nbuiltins._elev_robot.press({which!r})\n")
            if "Traceback" in out:
                gh.abort(); res.success, res.message = False, "시작 실패 (엘리베이터 제어기 elevator_robot 이 붙어 있는지): " + out[-300:]
                return res
            t0, last = time.time(), None
            while time.time() - t0 < PRESS_TIMEOUT_S:
                time.sleep(POLL_S)
                try:
                    pr = self._isaac_json("getattr(builtins, '_elev_press', {})")
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn(f"[press] 상태 확인 실패 ({e})"); continue
                ph = pr.get("phase") or ""
                if pr.get("msg") and pr.get("msg") != last:
                    last = pr.get("msg"); fb.phase = f"{ph}: {last}"; gh.publish_feedback(fb)
                if ph == "done":
                    gh.succeed(); res.success, res.message = True, f"{which} 누르기 끝 ({time.time() - t0:.1f} s)"
                    self.get_logger().info(f"[press] {res.message}")
                    return res
                if ph == "failed":
                    gh.abort(); res.success, res.message = False, f"{which} 실패: {pr.get('msg')}"
                    return res
            gh.abort(); res.success, res.message = False, f"{which} 시간 초과 ({PRESS_TIMEOUT_S:.0f} s)"
            return res
        except OSError as e:
            gh.abort(); res.success, res.message = False, f"Isaac 연결 실패 ({e})"
            return res


def main():
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # Ctrl+C 를 직접 받아 정리 (launch 종료 때 에러 없이)
    node = IsaacSimAdapter()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        while rclpy.ok():
            ex.spin_once(timeout_sec=0.2)    # 무한 대기 spin() 이면 rclpy 신호 처리를 끈 상태에서 Ctrl+C 를 못 받음
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
