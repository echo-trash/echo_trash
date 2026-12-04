"""엘리베이터 '로봇 전용 운행' + B1 배출 — Isaac 안에서 실행 (12-01 jhk, mission_runner 가 코드 소켓으로 보냄).

왜 팀원 자동 제어기(second_floor/elevator_controller.py 의 FSM)를 그대로 안 쓰나?
  - 그 FSM 은 문 열고 3.5 s 뒤 자동으로 닫음 → 로봇 두 대가 cmd_vel 로 타는 데 수십 초 걸려 문에 끼임
  - 사용자 설정: 로봇이 탈 때는 아무도 못 탐 → 로봇 전용(reserved) 동안 호출 버튼 무시, 문은 미션이 닫으라고 할 때까지 열어 둠
  → 카·문·버튼 LED 를 움직이는 부분(ElevatorRuntimeTask)만 팀원 파일에서 가져와 쓰고, 순서는 여기서 미션 명령대로.

바닥 처리 (A안, add_elevator.py 참고): 2층 바닥은 무한 평면(z 0.01) → 로봇이 타고 내려가기 직전에 평면 충돌을 끄고,
  2층에 다시 올라와 카 바닥이 평면 높이에 맞으면 켬. 평면을 끈 동안 2층에 남은 봉투(파지 실패)는 떨어지지 않게 잠깐 고정(kinematic).

버튼 (12-01 사용자): Arm AMR 이 팔로 직접 눌러야 움직임
  - 층 호출 버튼(물리 버튼, 4 mm 눌림) → 로봇 전용 시작 + 그 층으로 카 호출 → 문 열고 계속 열어 둠
  - 카 안 버튼(CloseBtnCap, 충돌체 없음 → 손가락이 닿으면 눌림) → 문 닫고 다른 층으로 (2층 → B1 = '내려가는 버튼')
  - 로봇 전용 중 층 호출 버튼은 무시 (다른 사람 못 탐)
미션이 부르는 것 (builtins._elev_robot):
  press(which)           Arm 팔로 버튼 누르기 (which = "hall_upper" | "hall_lower" | "car"). 진행: builtins._elev_press
  set_arm_travel_pose(upright) 승하차 전 팔을 세우거나 승강장에 내린 뒤 접음
  release()              문 닫고 로봇 전용 끝
  arm_dump()             (12-01) Arm 팔로 바구니 봉투를 하나씩 집어 초록 쓰레기통에 넣음 — 팀원 nov_30 ArmPickPlace 그대로.
                         진행: builtins._elev_dump {"phase": running|turn|done|failed, "results", "log"}
                         phase "turn" = 남은 봉투가 팔에서 멀어 Tray 를 180° 돌려 달라는 요청 → 미션이 돌린 뒤 dump_turn_done()
  dump_basket_to_bin()   (임시 배출, 예비) 바구니 봉투를 쓰레기통 위로 순간이동해 떨어뜨림
  call(floor) / go(floor) 버튼 없이 직접 (시험용)
상태: builtins._elev_state = {"phase", "floor", "reserved", "car_z_rel", "door_open", "plane_on"}
  phase: idle | moving | opening | open | closing
"""
import builtins
import importlib.util
import json
import math
import runpy
from pathlib import Path

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[4]                 # 저장소 루트 (절대경로 하드코딩 없이)
ELEV_SRC = ROOT / "second_floor" / "elevator_controller.py"  # 팀원 원본 (수정 안 함)
ARM_SRC = ROOT / "second_floor" / "nov_30_B1_pick.py"         # 팀원 팔 IK(ArmKinematics) 가져다 씀 (수정 안 함)
ELEV_ROOT = "/World/Corridor_All/ElevatorSystem"
# 버튼: (버튼 머리 경로, 누르는 방향(벽 안쪽), 손가락 여닫는 축) — 2층·B1 호출 버튼은 북쪽 벽(+y), 카 안 버튼은 카 동쪽 벽(+x)
BUTTONS = {
    "hall_upper": (f"{ELEV_ROOT}/Button_upper_call/ButtonCap", (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    "hall_lower": (f"{ELEV_ROOT}/Button_lower_call/ButtonCap", (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    "car": (f"{ELEV_ROOT}/Car/CloseBtnCap", (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
}
PRESS_APPROACH_M = 0.06       # 버튼 면 앞 이만큼에서 직선으로 들어감
PRESS_DEPTH_M = 0.012         # 버튼 면에서 이만큼 더 밀기 (호출 버튼 눌림 판정 4 mm, 최대 18 mm)
PRESS_STEP_M = 0.01           # 직선 구간 IK 간격
PRESS_SPEED_MPS = 0.05        # 직선 구간 속도
PRESS_HOLD_S = 0.6
JOINT_MOVE_S = 3.0            # 홈 ↔ 접근 자세 관절 보간 시간
BOARDING_JOINTS_DEG = (0.0, 0.0, 0.0, 0.0, 0.0, 180.0)
TRAVEL_JOINT_MOVE_S = 4.0
TRAVEL_JOINT_TOL_RAD = math.radians(2.0)
ARM_CONFIG = ROOT / "assets/robot/mobile_manipulator/mm_config.py"
FINGER_PRESS_GAP_M = 0.09     # 손가락 최소 간격 (2FG-P20) → 한쪽 손끝으로 누르려고 TCP 를 반 간격 옆으로
CAR_BTN_TOUCH_M = 0.005       # 손가락이 카 안 버튼 상자에 이만큼 안으로 닿으면 눌림
PLANE_PATH = "/World/FloorPlane/CollisionPlane"
LOOSE_BAG_ROOT = "/World/test_bags"                         # nav_spawn_bag 이 놓은 봉투
BASKET_PATH = "/World/tray_amr/trash_basket"
BIN_PATH = "/World/Corridor_All/TrashCollectionFloor/Bin_General"   # 초록 쓰레기통 (팀원 nov_30 과 같은 목표)
CAR_SPEED_MPS = 0.45          # 로봇 태울 때 카 속도 (팀원 기본 1.15 m/s 는 로봇이 튐)
DOOR_SPEED_MPS = 0.40         # 문 속도 (팀원 nov_30 과 같음)
ARRIVE_TOL_M = 0.02
DOOR_OK_M = 0.03
BTN_LOG_S = 3.0               # 로봇 전용 중 버튼 눌림 로그 간격
# 트레이 덤프 (12-01 C안): setup_scene 이 만든 경첩 관절(basket_tilt_joint)을 돌려 앞을 들고, 뒤 벽(뒷문)을 열어 쏟음
TILT_JOINT = "/World/tray_amr/joints/basket_tilt_joint"
TAILGATE = "/World/tray_amr/trash_basket/geometry/wall_back"
TILT_DUMP_DEG = -65.0         # 음수 = 앞이 들림 (바구니 바닥 마찰 0.6 → 31° 넘어야 미끄러짐)
TILT_SPEED_DEG_S = 15.0
TILT_HOLD_S = 4.0             # 다 기운 채로 기다림 (봉투가 미끄러져 떨어질 시간)
TILT_SETTLE_S = 2.0           # 원위치 후 봉투가 쓰레기통 안에서 멈출 시간
# ROS 2 (12-01): 소켓 대신 ICD 서비스로 배출 요청을 받음 (다른 PC 의 Part 2 상태머신도 부를 수 있게)
SRV_UNLOAD_TRAY = "/echo_trash/unload_tray"     # ICD: std_srvs/Trigger, Part 2 → Part 1/4
ROS_NODE_NAME = "tray_unload_server"
DUMP_DROP_Z_M = 0.35          # 쓰레기통 윗면에서 이만큼 위에서 떨어뜨림
DUMP_SPREAD_M = 0.15          # 봉투 여러 개면 옆으로 벌림


def _load_elev_module():
    """팀원 엘리베이터 파일을 '모듈'로 읽음 (__file__ 이 있으면 자동 FSM 을 안 붙임)"""
    spec = importlib.util.spec_from_file_location("echo_elev_runtime", ELEV_SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RobotElevator:
    def __init__(self, stage):
        self.m = _load_elev_module()
        self.stage = stage
        self.task = self.m.ElevatorRuntimeTask(stage)
        self.H = float(self.m.FLOOR_HEIGHT)          # 3.31 m (카 상대 높이: B1 = 0, 2층 = H)
        self.OPEN = float(self.m.ELEV_OPEN_SLIDE)    # 0.435 m
        obs = self.task.get_observations()
        z = obs.get("car_z_rel", 0.0)
        self.floor = "upper" if z > self.H / 2 else "lower"
        self.car_cmd = self.H if self.floor == "upper" else 0.0
        self.door_cmd = {"upper": obs.get("door_upper_open", 0.0), "lower": obs.get("door_lower_open", 0.0)}
        self.phase, self.target, self.reserved, self.after = "idle", self.floor, False, None
        self.frozen = []
        self.presser = None
        self.dumper = None
        self._last_btn_log = -1e9
        self.t = 0.0
        self._pub()

    # --- 미션 명령 ---------------------------------------------------------------
    def call(self, floor):
        self.reserved = True
        self._led_all("calling")
        print(f"[ElevRobot] 로봇 전용 운행 시작 (다른 호출 무시) → {floor} 로 카 호출")
        self._start_move(floor)

    def go(self, floor):
        print(f"[ElevRobot] {self.floor} → {floor} (문 닫고 이동)")
        self.phase, self.target = "closing", floor

    def release(self):
        print("[ElevRobot] 로봇 전용 운행 끝 → 문 닫음")
        self.reserved = False
        self.phase, self.target, self.after = "closing", self.floor, "idle"

    def press(self, which):
        """Arm 팔로 버튼 누르기 시작 (진행·결과: builtins._elev_press)"""
        if self.presser is None:
            self.presser = ArmPresser(self.stage)
        self.presser.start(which)

    def set_arm_travel_pose(self, upright):
        if self.presser is None:
            self.presser = ArmPresser(self.stage)
        self.presser.start_travel_pose(upright)

    def _car_button_touched(self):
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        rb = bc.ComputeWorldBound(self.stage.GetPrimAtPath(BUTTONS["car"][0])).ComputeAlignedRange()
        if rb.IsEmpty():
            return False
        lo, hi = np.array(rb.GetMin()) - CAR_BTN_TOUCH_M, np.array(rb.GetMax()) + CAR_BTN_TOUCH_M
        for tip in ArmPresser.finger_tips(self.stage):
            if np.all(tip >= lo) and np.all(tip <= hi):
                return True
        return False

    # --- 내부 ----------------------------------------------------------------------
    def _start_move(self, floor):
        self.target = floor
        if floor == "lower" and self.floor == "upper":
            self._freeze_loose_bags(True)
            self._plane(False)                       # 로봇이 평면 아래로 내려감 → 평면 충돌 끔
        self.phase = "moving"

    def _plane(self, on):
        p = self.stage.GetPrimAtPath(PLANE_PATH)
        if p:
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(bool(on))
            print(f"[ElevRobot] 2층 바닥 평면 충돌 {'켬' if on else '끔'}")

    def _freeze_loose_bags(self, on):
        """평면을 끈 동안 2층 바닥에 남은 봉투가 떨어지지 않게 고정 (바구니 안 봉투는 제외 — Tray 와 같이 탐)"""
        if not on:
            for pth in self.frozen:
                pr = self.stage.GetPrimAtPath(pth)
                if pr:
                    UsdPhysics.RigidBodyAPI(pr).GetKinematicEnabledAttr().Set(False)
            if self.frozen:
                print(f"[ElevRobot] 2층 봉투 고정 풀기 {len(self.frozen)}개")
            self.frozen = []
            return
        root = self.stage.GetPrimAtPath(LOOSE_BAG_ROOT)
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        rb = bc.ComputeWorldBound(self.stage.GetPrimAtPath(BASKET_PATH)).ComputeAlignedRange()
        for p in (Usd.PrimRange(root) if root else []):
            if not p.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            c = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            in_basket = (not rb.IsEmpty()) and rb.GetMin()[0] - 0.05 <= c[0] <= rb.GetMax()[0] + 0.05 \
                and rb.GetMin()[1] - 0.05 <= c[1] <= rb.GetMax()[1] + 0.05 and c[2] > rb.GetMin()[2] - 0.1
            if not in_basket:
                UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
                self.frozen.append(str(p.GetPath()))
        print(f"[ElevRobot] 2층 바닥에 남은 봉투 고정 {len(self.frozen)}개")

    def _led_all(self, mode):
        for k in ("upper_call", "lower_call"):
            self.task.set_button_led(k, mode)

    @staticmethod
    def _ramp(curr, target, speed, dt):
        d = target - curr
        return target if abs(d) <= speed * dt else curr + math.copysign(speed * dt, d)

    def _pub(self, obs=None):
        obs = obs or self.task.get_observations()
        builtins._elev_state = {"phase": self.phase, "floor": self.floor, "reserved": self.reserved,
                                "car_z_rel": round(obs.get("car_z_rel", 0.0), 3),
                                "door_open": round(obs.get(f"door_{self.floor}_open", 0.0), 3),
                                "plane_on": bool(UsdPhysics.CollisionAPI(self.stage.GetPrimAtPath(PLANE_PATH)).GetCollisionEnabledAttr().Get() is not False)
                                if self.stage.GetPrimAtPath(PLANE_PATH) else None}

    def forward(self, dt):
        dt = max(0.0, min(dt, 0.05))
        self.t += dt
        obs = self.task.get_observations()
        # 버튼 (Arm 이 팔로 누름). 로봇 전용 중 층 호출은 무시 (사용자 설정 12-01: 로봇 탈 때 아무도 못 탐)
        hall = [fl for fl in ("upper", "lower") if obs.get(f"btn_{fl}_call_depth", 0.0) >= self.m.BUTTON_TRIGGER_DEPTH]
        if hall and not self.reserved and self.phase == "idle":
            print(f"[ElevRobot] {hall[0]} 호출 버튼 눌림 (깊이 {obs.get(f'btn_{hall[0]}_call_depth', 0.0) * 1000:.1f} mm)")
            self.call(hall[0])
        elif hall and self.reserved and self.t - self._last_btn_log > BTN_LOG_S:
            self._last_btn_log = self.t
            print("[ElevRobot] 로봇 전용 운행 중 — 호출 버튼 무시")
        if self.reserved and self.phase == "open" and self._car_button_touched():
            other = "lower" if self.floor == "upper" else "upper"
            print(f"[ElevRobot] 카 안 버튼 눌림 → 문 닫고 {other} 로")
            self.go(other)
        if self.presser is not None:
            self.presser.update(dt)
        if self.dumper is not None:
            self.dumper.update(dt)
        f = self.floor
        if self.phase == "closing":
            self.door_cmd[f] = self._ramp(self.door_cmd[f], 0.0, DOOR_SPEED_MPS, dt)
            if obs.get(f"door_{f}_open", 0.0) <= DOOR_OK_M and self.door_cmd[f] <= 0.005:
                if self.after == "idle":
                    self.phase, self.after = "idle", None
                    self._led_all("idle")
                elif self.target != f:
                    self._start_move(self.target)
                else:
                    self.phase = "idle"
        elif self.phase == "moving":
            goal = self.H if self.target == "upper" else 0.0
            self.car_cmd = self._ramp(self.car_cmd, goal, CAR_SPEED_MPS, dt)
            if abs(obs.get("car_z_rel", 0.0) - goal) < ARRIVE_TOL_M and abs(self.car_cmd - goal) < 1e-3:
                self.floor = self.target
                if self.floor == "upper":
                    self._plane(True)                # 카 바닥이 2층 높이 → 평면 다시 켬
                    self._freeze_loose_bags(False)
                self.task.set_button_led(f"{self.floor}_call", "arrived")
                print(f"[ElevRobot] {self.floor} 도착 (카 상대 높이 {obs.get('car_z_rel', 0.0):.3f} m) → 문 열기")
                self.phase = "opening"
        elif self.phase == "opening":
            self.door_cmd[f] = self._ramp(self.door_cmd[f], self.OPEN, DOOR_SPEED_MPS, dt)
            if obs.get(f"door_{f}_open", 0.0) >= self.OPEN - DOOR_OK_M and abs(self.door_cmd[f] - self.OPEN) < 0.005:
                print(f"[ElevRobot] {f} 문 열림 → 로봇 타고 내릴 때까지 열어 둠")
                self.phase = "open"
        self.task.set_car_target(self.car_cmd)
        for fl in ("upper", "lower"):
            self.task.set_door_target(fl, self.door_cmd[fl])
        self._pub(obs)

    # --- B1 배출: 팔로 투입 (12-01) ------------------------------------------------
    def arm_dump(self):
        self.dumper = B1ArmDump(self.stage)
        return self.dumper.n

    def tray_dump(self):
        self.dumper = TrayDump(self.stage)
        return self.dumper.n

    def dump_turn_done(self):
        if self.dumper is not None:
            self.dumper.turn_done()

    # --- B1 배출 (임시) -----------------------------------------------------------
    def dump_basket_to_bin(self):
        """바구니 안 봉투 → 초록 쓰레기통 위로 옮겨 떨어뜨림 (BR 1차 프로토타입: 배출 이벤트. 팔 투입은 다음 단계)"""
        from isaacsim.core.simulation_manager import SimulationManager
        sv = SimulationManager.get_physics_sim_view()
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        rb = bc.ComputeWorldBound(self.stage.GetPrimAtPath(BASKET_PATH)).ComputeAlignedRange()
        rbin = bc.ComputeWorldBound(self.stage.GetPrimAtPath(BIN_PATH)).ComputeAlignedRange()
        cx, cy = (rbin.GetMin()[0] + rbin.GetMax()[0]) / 2, (rbin.GetMin()[1] + rbin.GetMax()[1]) / 2
        top = rbin.GetMax()[2]
        root = self.stage.GetPrimAtPath(LOOSE_BAG_ROOT)
        moved = []
        for p in (Usd.PrimRange(root) if root else []):
            if not p.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            v = sv.create_rigid_body_view(str(p.GetPath()))
            pose = v.get_transforms().reshape(-1).astype(float)
            if not (rb.GetMin()[0] - 0.05 <= pose[0] <= rb.GetMax()[0] + 0.05 and rb.GetMin()[1] - 0.05 <= pose[1] <= rb.GetMax()[1] + 0.05):
                continue
            off = (len(moved) - 0.5) * DUMP_SPREAD_M
            pose[:3] = [cx + off, cy, top + DUMP_DROP_Z_M]
            v.set_transforms(pose.reshape(1, 7).astype(np.float32), np.arange(1))
            v.set_velocities(np.zeros((1, 6), dtype=np.float32), np.arange(1))
            moved.append(p.GetName() if p.GetName() != "TiedBagModel" else p.GetParent().GetName())
        print(f"[ElevRobot] B1 배출(임시): 바구니 봉투 {len(moved)}개 → 초록 쓰레기통 {moved}")
        builtins._elev_dump = {"done": True, "n": len(moved), "bags": moved}
        return len(moved)


class TrayDump:
    """덤프트럭식 배출: 뒷문 열기 → 앞 들기(-65°) → 기다림 → 원위치 → 뒷문 닫기 → 쓰레기통 안 봉투 확인.
    Tray 는 쓰레기통 서쪽 벽에 '뒤'를 붙이고 서 있어야 함 (mission_runner TRAY_B1_DUMP).
    진행 상태는 builtins._elev_dump (팔 투입과 같은 형식: phase / log / results / n) 로 미션에 알림."""

    def __init__(self, stage):
        self.stage = stage
        self.names = B1ArmDump._bags_in_basket(self)
        self.n = len(self.names)
        self.joint = stage.GetPrimAtPath(TILT_JOINT)
        self.log, self.results = [], {}
        self.ang, self.t, self.step = 0.0, 0.0, "open"
        if not self.joint:
            self._say("경첩 관절(basket_tilt_joint)이 없음 → setup_scene 을 다시 실행하고 Play 해야 함")
            self.step = None
            self._pub("failed")
            return
        self.drive = UsdPhysics.DriveAPI.Get(self.joint, "angular")
        self._say(f"바구니 봉투 {self.n}개 {self.names} → 덤프 배출 시작")
        self._pub("running" if self.n else "done")
        if not self.n:
            self.step = None

    def _say(self, msg):
        print(f"[ElevRobot][덤프] {msg}")
        self.log.append(msg)

    def _pub(self, phase):
        builtins._elev_dump = {"phase": phase, "results": dict(self.results), "n": self.n, "log": list(self.log[-40:])}

    def _tailgate(self, open_):
        pr = self.stage.GetPrimAtPath(TAILGATE)
        if pr:
            UsdPhysics.CollisionAPI(pr).CreateCollisionEnabledAttr().Set(not open_)
            UsdGeom.Imageable(pr).MakeInvisible() if open_ else UsdGeom.Imageable(pr).MakeVisible()

    def _set_angle(self, deg):
        self.ang = deg
        self.drive.GetTargetPositionAttr().Set(float(deg))

    def _check(self):
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        rbin = bc.ComputeWorldBound(self.stage.GetPrimAtPath(BIN_PATH)).ComputeAlignedRange()
        for n in self.names:
            body = self.stage.GetPrimAtPath(f"{LOOSE_BAG_ROOT}/{n}/TiedBagModel/Bag_body")
            r = bc.ComputeWorldBound(body).ComputeAlignedRange()
            c = (r.GetMin() + r.GetMax()) * 0.5
            inside = rbin.GetMin()[0] <= c[0] <= rbin.GetMax()[0] and rbin.GetMin()[1] <= c[1] <= rbin.GetMax()[1] \
                and c[2] < rbin.GetMax()[2] + 0.15
            self.results[n] = "투입 성공" if inside else f"밖에 있음 ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})"
        self._say(f"결과: {self.results}")

    def update(self, dt):
        if self.step is None:
            return
        self.t += dt
        if self.step == "open":
            self._tailgate(True)
            self._say("뒷문 열고 바구니 앞 들기")
            self.step, self.t = "tilt", 0.0
        elif self.step == "tilt":
            self._set_angle(max(TILT_DUMP_DEG, self.ang - TILT_SPEED_DEG_S * dt))
            if self.ang <= TILT_DUMP_DEG:
                self._say(f"{TILT_DUMP_DEG:.0f}° 기울임 → {TILT_HOLD_S:.0f} s 기다림")
                self.step, self.t = "hold", 0.0
        elif self.step == "hold":
            if self.t >= TILT_HOLD_S:
                self.step, self.t = "back", 0.0
        elif self.step == "back":
            self._set_angle(min(0.0, self.ang + TILT_SPEED_DEG_S * dt))
            if self.ang >= 0.0:
                self._tailgate(False)
                self._say("바구니 원위치, 뒷문 닫음")
                self.step, self.t = "settle", 0.0
        elif self.step == "settle":
            if self.t >= TILT_SETTLE_S:
                self._check()
                self.step = None
                self._pub("done")
                return
        self._pub("running")


def _nov30_module():
    """팀원 nov_30_B1_pick.py 를 모듈로 한 번만 읽음 (__name__ 이 달라 팀원 데모 자동 실행 안 됨)"""
    if ArmPresser._mod is None:
        spec = importlib.util.spec_from_file_location("echo_nov30_arm", ARM_SRC)
        ArmPresser._mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ArmPresser._mod)
    return ArmPresser._mod


def _arm_q_actual(stage, m, *, allow_target_fallback=True):
    """팔 관절 실측값을 읽는다. 요청한 경우에만 USD 드라이브 목표값으로 대체한다."""
    try:
        from isaacsim.core.simulation_manager import SimulationManager
        v = SimulationManager.get_physics_sim_view().create_articulation_view("/World/arm_amr/base_link")
        names = list(v.shared_metatype.dof_names)
        pos = v.get_dof_positions().reshape(-1)
        return np.array([float(pos[names.index(f"joint_{i}")]) for i in range(1, 7)])
    except Exception as e:  # noqa: BLE001
        if not allow_target_fallback:
            raise RuntimeError("팔 관절 실측값을 읽지 못했습니다.") from e
        print(f"[ElevRobot][팔] 실제 관절 읽기 실패 ({e}) → USD 목표값 사용")
    return np.array([math.radians(float(UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"{m.ARM_MODEL}/{n}"), "angular").GetTargetPositionAttr().Get() or 0.0))
                     for n in m.ARM_JOINTS])


class B1ArmDump:
    """B1 쓰레기통 앞에서 Arm 팔로 바구니 봉투 투입 — 팀원 nov_30 의 ArmPickPlace(계획·파지 확인·투입·재시도)를 그대로 돌림.
    다른 점만 끼워 넣음:
      - 봉투 경로: 팀원 /World/TrayBags/<이름>/BagModel/Bag_body → 우리 /World/test_bags/<이름>/TiedBagModel/Bag_body (같은 봉투 모델)
      - 봉투 목록: 지금 바구니 안에 있는 우리 봉투 (팀원은 bag_10L, bag_20L 고정)
      - 팔 '원위치': 팀원은 관절 0 고정 → 투입 시작할 때 자세로 돌아감 (지금 우리 홈도 관절 0 이라 결과는 같음, 홈을 바꿔도 안전하게)
      - 차체 위치 유지·Tray 180° 회전: 팀원은 Isaac 안에서 cmd_vel → 우리는 미션(mission_runner)이 함 (phase "turn")"""

    def __init__(self, stage):
        m = _nov30_module()
        self.m, self.stage = m, stage
        names = self._bags_in_basket()
        m.BAG_NAMES = tuple(names)                       # 팀원 코드가 모듈 전역으로 읽음 (큐·옆 봉투 여유·충돌 검사)

        class _Task(m.Nov30B1Task):
            """팀원 Task 에서 봉투 경로만 바꿈 (씬 리셋·배치는 안 씀)"""
            def _bag(self, name):
                return f"{LOOSE_BAG_ROOT}/{name}/TiedBagModel/Bag_body"

            def bag_hull(self, name):
                mp = self._bag(name) + "/Bag_body"
                prim = self.stage.GetPrimAtPath(mp)
                if not prim.IsValid():
                    return None
                pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                M = m._world_np(self.stage, mp)
                wp = (M @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
                hull = m.ConvexHull(wp)
                edges = set()
                for sm in hull.simplices:
                    for i in range(3):
                        edges.add(tuple(sorted((sm[i], sm[(i + 1) % 3]))))
                return {"pts": wp, "edges": list(edges), "top": float(wp[:, 2].max()), "bottom": float(wp[:, 2].min())}

            def bag_bottom_z(self, name):
                return m._bbox(self.stage, self._bag(name)).GetMin()[2]

            def bag_center(self, name):
                r = m._bbox(self.stage, self._bag(name))
                return np.array((r.GetMin() + r.GetMax()) * 0.5)

        self.task = _Task(stage)
        self.q_home = _arm_q_actual(stage, m)
        self.seq = m.ArmPickPlace(self.task)
        self.seq.q, self.seq.q_from = self.q_home.copy(), self.q_home.copy()
        self.seq.queue = list(names)
        self.n = len(names)
        self.finished = False
        print(f"[ElevRobot][투입] 바구니 봉투 {self.n}개 {names} → {self.task.target_bin} (팀원 ArmPickPlace)")
        self._pub("running" if names else "done")

    def _bags_in_basket(self):
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        rb = bc.ComputeWorldBound(self.stage.GetPrimAtPath(BASKET_PATH)).ComputeAlignedRange()
        root = self.stage.GetPrimAtPath(LOOSE_BAG_ROOT)
        out = []
        for c in (root.GetChildren() if root else []):
            body = self.stage.GetPrimAtPath(f"{c.GetPath()}/TiedBagModel/Bag_body")
            if not body:
                continue
            r = bc.ComputeWorldBound(body).ComputeAlignedRange()
            cx, cy = (r.GetMin()[0] + r.GetMax()[0]) / 2, (r.GetMin()[1] + r.GetMax()[1]) / 2
            if rb.GetMin()[0] <= cx <= rb.GetMax()[0] and rb.GetMin()[1] <= cy <= rb.GetMax()[1]:
                out.append(c.GetName())
        return out

    def _pub(self, phase):
        builtins._elev_dump = {"phase": phase, "results": dict(self.seq.results) if hasattr(self, "seq") else {},
                               "log": list(self.seq.log[-40:]) if hasattr(self, "seq") else [], "n": getattr(self, "n", 0)}

    def turn_done(self):
        self.seq.request_turn = False
        self.seq._say("tray_amr 180° 회전 완료 (미션) → 봉투 위치 다시 읽고 이어서 집기")

    def update(self, dt):
        if self.finished:
            return
        for st in self.seq.steps:                        # 팀원 '원위치'(관절 0) → 시작 자세
            if "원위치" in st["msg"]:
                st["qs"] = [self.q_home.copy()]
        self.seq.update(max(0.0, min(dt, 0.05)))
        if self.seq.done:
            self.finished = True
            ok = sum(1 for v in self.seq.results.values() if v == "투입 성공")
            print(f"[ElevRobot][투입] 끝: {ok}/{self.n} 성공 {self.seq.results}")
            self._pub("done")
        else:
            self._pub("turn" if self.seq.request_turn else "running")


class ArmPresser:
    """Arm AMR 팔로 버튼 누르기: 홈 → (관절 보간) 버튼 앞 6 cm → (직선) 버튼 면 + 1.2 cm → 잠깐 → (직선) 앞 6 cm → (관절 보간) 홈.
    IK 는 팀원 nov_30 의 ArmKinematics (USD 관절 정의로 FK, 감쇠 최소자승 IK). 공구축 = 누르는 방향(벽 안쪽),
    손가락 최소 간격이 9 cm 라 버튼(8.5 cm)을 사이에 끼움 → TCP 를 반 간격 옆으로 옮겨 한쪽 손끝이 버튼 가운데."""

    _mod = None

    def __init__(self, stage):
        self.m, self.stage = _nov30_module(), stage
        self.segs, self.si, self.st = [], 0, 0.0
        self.travel_target = None
        builtins._elev_press = {"phase": "idle"}

    @staticmethod
    def finger_tips(stage):
        """두 손끝(TCP ± 손가락 반 간격) 월드 위치 — 손가락 링크 원점 기준 공구축 방향 끝"""
        m = ArmPresser._mod
        if m is None:
            return []
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        tips = []
        for ln in m.FINGER_LINKS:
            pr = stage.GetPrimAtPath(f"{m.ARM_TOOL}/{ln}")
            if not pr:
                continue
            bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
            r = bc.ComputeWorldBound(pr)
            M = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{m.ARM_MODEL}/link_6")), dtype=float).T
            ax = M[:3, 2]                                  # link_6 z = 공구축
            box = r.ComputeAlignedRange()
            c = (np.array(box.GetMin()) + np.array(box.GetMax())) / 2
            half = (np.array(box.GetMax()) - np.array(box.GetMin())) / 2
            tips.append(c + ax * float(np.abs(half) @ np.abs(ax)))   # 상자 중심에서 공구축 방향 끝
        return tips

    def _q_now(self):
        return _arm_q_actual(self.stage, self.m)

    def start_travel_pose(self, upright):
        current = _arm_q_actual(self.stage, self.m, allow_target_fallback=False)
        target_deg = BOARDING_JOINTS_DEG if upright else runpy.run_path(str(ARM_CONFIG))["ARM_FOLD_DEG"]
        target = np.radians(target_deg)
        # J6의 ±180° 중 가까운 표현을 써 승강기 안에서 손목이 한 바퀴 돌지 않게 한다.
        if abs(target[-1]) == math.pi:
            target[-1] = math.copysign(math.pi, current[-1])
        if not np.isfinite(current).all():
            raise RuntimeError("팔 관절 실측값이 유효하지 않습니다.")
        self.travel_target = target
        self.segs, self.si, self.st = [], 0, 0.0
        if float(np.max(np.abs(target - current))) > TRAVEL_JOINT_TOL_RAD:
            self.segs = [("joint", current, target, TRAVEL_JOINT_MOVE_S)]
        else:
            self._set_q(target)

    def travel_pose_status(self):
        if self.segs:
            return {"phase": "moving"}
        current = _arm_q_actual(self.stage, self.m, allow_target_fallback=False)
        error = self.travel_target - current
        error[-1] = math.remainder(float(error[-1]), math.tau) if math.isfinite(error[-1]) else math.inf
        # 목표 명령을 보낸 뒤 관절 실측값이 도달해야 차체가 움직인다.
        reached = float(np.max(np.abs(error))) <= TRAVEL_JOINT_TOL_RAD
        return {"phase": "done" if reached else "moving"}

    def _set_q(self, q):
        for name, qi in zip(self.m.ARM_JOINTS, q):
            UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(f"{self.m.ARM_MODEL}/{name}"), "angular").GetTargetPositionAttr().Set(float(math.degrees(qi)))

    def _set_gap(self, gap):
        d = max(0.0, min(self.m.FINGER_MAX_STROKE, (self.m.FINGER_OPEN_GAP - gap) * 0.5))
        for name, sgn in zip(self.m.FINGER_JOINTS, (1.0, -1.0)):
            UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(f"{self.m.ARM_TOOL}/{name}"), "linear").GetTargetPositionAttr().Set(float(sgn * d))

    def start(self, which):
        self.travel_target = None
        cap, normal, close_ax = BUTTONS[which]
        normal, close_ax = np.array(normal), np.array(close_ax)
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        r = bc.ComputeWorldBound(self.stage.GetPrimAtPath(cap)).ComputeAlignedRange()
        lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
        face = (lo + hi) / 2
        k = int(np.argmax(np.abs(normal)))
        face[k] = lo[k] if normal[k] > 0 else hi[k]          # 로봇 쪽 면
        kin = self.m.ArmKinematics(self.stage)              # 지금 차체 위치 기준
        R = np.column_stack([np.cross(close_ax, normal), close_ax, normal])
        tip = close_ax * FINGER_PRESS_GAP_M / 2              # 한쪽 손끝이 버튼 가운데
        pts_in = [face + normal * d + tip for d in np.arange(-PRESS_APPROACH_M, PRESS_DEPTH_M + 1e-6, PRESS_STEP_M)]
        q_home = self._q_now()
        qs, q = [], None
        for i, p in enumerate(pts_in):
            seeds = [q] if q is not None else [q_home, np.radians([0, 0, 90, 0, 90, 0]), np.radians([90, 0, 90, 0, 90, 0]),
                                                np.radians([-90, 0, 90, 0, 90, 0]), np.radians([180, 0, 90, 0, 90, 0]), np.zeros(6)]
            ok = False
            for sd in seeds:
                qq, ok = kin._ik(p, R, sd, iters=300 if q is None else 120)
                if ok:
                    break
            if not ok:
                msg = f"{which}: {i}/{len(pts_in)} 번째 점 {np.round(p, 3).tolist()} IK 실패 (어깨 {np.round(kin.sh, 3).tolist()})"
                print("[ElevRobot][팔] " + msg)
                builtins._elev_press = {"phase": "failed", "which": which, "msg": msg}
                return
            q = qq
            qs.append(q)
        step_t = PRESS_STEP_M / PRESS_SPEED_MPS
        self.segs = [("gap", FINGER_PRESS_GAP_M, 0.5), ("joint", q_home, qs[0], JOINT_MOVE_S)]
        self.segs += [("joint", qs[i], qs[i + 1], step_t) for i in range(len(qs) - 1)]
        self.segs += [("hold", None, None, PRESS_HOLD_S)]
        self.segs += [("joint", qs[i + 1], qs[i], step_t) for i in reversed(range(len(qs) - 1))]
        self.segs += [("joint", qs[0], q_home, JOINT_MOVE_S)]
        self.si, self.st = 0, 0.0
        print(f"[ElevRobot][팔] {which} 누르기 시작: 버튼 면 {np.round(face, 3).tolist()}, 어깨까지 {np.linalg.norm(face - kin.sh):.2f} m, 직선 {len(qs)}점")
        builtins._elev_press = {"phase": "moving", "which": which, "msg": ""}

    def update(self, dt):
        if not self.segs or self.si >= len(self.segs):
            return
        seg = self.segs[self.si]
        self.st += dt
        if seg[0] == "gap":
            self._set_gap(seg[1])
            done = self.st >= seg[2]
        elif seg[0] == "hold":
            done = self.st >= seg[3]
        else:
            a = min(1.0, self.st / max(1e-3, seg[3]))
            a = a * a * (3 - 2 * a)                             # 부드럽게 출발·정지
            self._set_q(seg[1] + (seg[2] - seg[1]) * a)
            done = self.st >= seg[3]
        if done:
            self.si, self.st = self.si + 1, 0.0
            if self.si >= len(self.segs):
                self.segs = []
                if self.travel_target is None:
                    w = builtins._elev_press.get("which")
                    print(f"[ElevRobot][팔] {w} 누르기 끝 → 홈 자세")
                    builtins._elev_press = {"phase": "done", "which": w, "msg": ""}


class RosServices:
    """Isaac 안의 ROS 2 서비스 서버. 매 프레임 spin_once(0) 로 돌림 (Isaac 메인 스레드를 막지 않음).
    unload_tray 는 배출이 끝날 때 대답함 (약 15 s): 콜백을 async 로 만들어 배출 완료 Future 를 기다림.
    Trigger 는 '하라 → 됐다/안 됐다' 한 번 대답이라 진행 로그는 Isaac 콘솔, 결과 요약은 응답 message 로."""

    def __init__(self, ctrl):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from std_srvs.srv import Trigger
        if not rclpy.ok():
            rclpy.init()
        self.ctrl, self.pending = ctrl, None
        self.node = rclpy.create_node(ROS_NODE_NAME)
        self.node.create_service(Trigger, SRV_UNLOAD_TRAY, self._on_unload)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        print(f"[ElevRobot][ROS] 서비스 준비: {SRV_UNLOAD_TRAY} (std_srvs/Trigger)")

    async def _on_unload(self, req, resp):
        from rclpy.task import Future
        if self.pending is not None:
            resp.success, resp.message = False, "이미 배출 중"
            return resp
        if not omni.timeline.get_timeline_interface().is_playing():
            resp.success, resp.message = False, "시뮬레이션이 멈춰 있음 (Play 필요)"
            return resp
        print("[ElevRobot][ROS] unload_tray 요청 받음 → 덤프 배출")
        self.pending = Future()
        self.ctrl.tray_dump()
        d = await self.pending                      # update() 가 배출 끝나면 채움
        self.pending = None
        res = d.get("results", {})
        ok = sum(1 for v in res.values() if v == "투입 성공")
        resp.success = d.get("phase") == "done" and ok == d.get("n", 0)
        resp.message = json.dumps({"ok": ok, "n": d.get("n", 0), "results": res, "log": d.get("log", [])[-6:]}, ensure_ascii=False)
        print(f"[ElevRobot][ROS] unload_tray 응답: success={resp.success} ({ok}/{d.get('n', 0)})")
        return resp

    def update(self):
        if self.pending is not None and not self.pending.done():
            d = getattr(builtins, "_elev_dump", {}) or {}
            if d.get("phase") in ("done", "failed"):
                self.pending.set_result(dict(d))
        self.ex.spin_once(timeout_sec=0.0)

    def close(self):
        try:
            self.ex.remove_node(self.node)
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass


def attach():
    st = omni.usd.get_context().get_stage()
    # 팀원 자동 FSM 이 붙어 있으면 뗌 (3.5 s 자동 닫힘이 로봇을 끼움)
    s = getattr(builtins, "_echo_elevator_sub", None)
    if s is not None:
        s.unsubscribe()
        builtins._echo_elevator_sub = None
        builtins.echo_elevator_ctrl = None
        print("[ElevRobot] 팀원 자동 엘리베이터 제어기 분리")
    old = getattr(builtins, "_elev_robot_sub", None)
    if old is not None:
        old.unsubscribe()
    ctrl = RobotElevator(st)
    old_ros = getattr(builtins, "_elev_ros", None)
    if old_ros is not None:
        old_ros.close()
    try:
        ros = RosServices(ctrl)
    except Exception as e:  # noqa: BLE001   (Isaac 을 isaac_sim_env.sh 없이 켜면 rclpy 가 없음)
        ros = None
        print(f"[ElevRobot][ROS] 서비스 시작 실패 ({e}) → ROS 없이 동작 (소켓 명령만)")
    builtins._elev_ros = ros

    def _on_update(evt):
        # 장면을 새로 열면(setup_scene) 예전 stage 가 닫힘 → 이 구독이 매 프레임 에러를 냄 (12-01 Isaac 콘솔 8796번) → 스스로 해제
        if not st.GetPseudoRoot().IsValid() or omni.usd.get_context().get_stage() is not st:
            sub = getattr(builtins, "_elev_robot_sub", None)
            if sub is not None:
                sub.unsubscribe()
                builtins._elev_robot_sub, builtins._elev_robot = None, None
            if ros is not None:
                ros.close()
                builtins._elev_ros = None
            print("[ElevRobot] 장면이 바뀜 → 엘리베이터 제어기 해제 (미션이 새 장면에서 다시 붙임)")
            return
        if omni.timeline.get_timeline_interface().is_playing():
            ctrl.forward(float(evt.payload.get("dt", 1.0 / 60.0)))
        if ros is not None:
            ros.update()

    builtins._elev_robot_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(_on_update, name="echo_elev_robot")
    builtins._elev_robot = ctrl
    print(f"[ElevRobot] 준비 (카 {ctrl.floor}, 상대 높이 {ctrl.task.get_observations().get('car_z_rel', 0.0):.3f} m)")
    return ctrl


attach()
