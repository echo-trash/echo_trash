"""[Echo Trash] second_floor/corridor_env.usd 전용 엘리베이터 자동 제어 스크립트.

아키텍처 (Task / Controller 분리):
  - ElevatorRuntimeTask: 이미 열린 second_floor/corridor_env.usd Stage에서
      카·슬라이딩 문·물리 호출 버튼 상태를 관측(get_observations)하고 조인트/LED를 구동
  - ElevatorFSMController:
      2층 물리 버튼 눌림(>4mm) 감지 -> 카 상승 -> 문 열림 -> 탑승 대기/닫힘 -> 자동 하강 -> 아래층 문 열림

사용법:
  1. Isaac Sim에서 second_floor/corridor_env.usd 를 연다.
  2. Script Editor 또는 VS Code Isaac Sim 원격 실행으로 이 스크립트를 1회 실행한다.
  3. Play(▶) 후 2층 물리 호출 버튼(/World/Corridor_All/ElevatorSystem/Button_upper_call/ButtonCap)을
     로봇팔로 밀거나, 테스트 시 builtins.echo_elevator_ctrl.press_upper_call() 을 호출한다.
"""

import builtins
import math
from typing import Dict, Tuple

import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

# ============================================================
# 상단 설정 상수 (단위: m, s)
# ============================================================
UPPER_FLOOR_Z = 0.010
LOWER_FLOOR_Z = -3.300
FLOOR_HEIGHT = UPPER_FLOOR_Z - LOWER_FLOOR_Z  # 3.310m

ELEV_X_MIN = -6.417
ELEV_X_MAX = -5.517
ELEV_DOOR_WIDTH = ELEV_X_MAX - ELEV_X_MIN     # 0.900m
ELEV_OPEN_SLIDE = 0.435

BUTTON_Y_WALL = 3.662
BUTTON_REST_Y = BUTTON_Y_WALL - 0.036
BUTTON_TRIGGER_DEPTH = 0.004  # 4mm 이상 눌리면 호출 트리거

CAR_SPEED_MPS = 1.15
DOOR_SPEED_MPS = 0.65
WAIT_BOARDING_SEC = 3.5
WAIT_UNLOAD_SEC = 4.0


class ElevatorRuntimeTask:
    """이미 로드된 second_floor USD의 엘리베이터 센서 관측 및 액추에이터 인터페이스 담당."""

    ROOT_PATH = "/World/Corridor_All/ElevatorSystem"
    LOOKS_PATH = "/World/Corridor_All/Looks"

    def __init__(self, stage: Usd.Stage):
        self.stage = stage
        self.car_prim_path = f"{self.ROOT_PATH}/Car"
        self.car_joint_path = f"{self.ROOT_PATH}/CarLiftJoint"
        self.door_paths = {
            f"{floor}_{side}": f"{self.ROOT_PATH}/Door_{floor}_{side}"
            for floor in ("upper", "lower")
            for side in ("L", "R")
        }
        self.door_joint_paths = {
            f"{floor}_{side}": f"{self.ROOT_PATH}/DoorJoint_{floor}_{side}"
            for floor in ("upper", "lower")
            for side in ("L", "R")
        }
        self.button_cap_paths = {
            "upper_call": f"{self.ROOT_PATH}/Button_upper_call/ButtonCap",
            "lower_call": f"{self.ROOT_PATH}/Button_lower_call/ButtonCap",
        }
        self.button_led_shaders: Dict[str, UsdShade.Shader] = {}
        for key in ("upper_call", "lower_call", "car_close"):
            sh_prim = stage.GetPrimAtPath(f"{self.LOOKS_PATH}/BtnLed_{key}/PreviewSurface")
            if sh_prim.IsValid():
                self.button_led_shaders[key] = UsdShade.Shader(sh_prim)

    def get_observations(self) -> Dict[str, float]:
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        obs: Dict[str, float] = {}

        car_p = self.stage.GetPrimAtPath(self.car_prim_path)
        if car_p.IsValid():
            car_z = float(xc.GetLocalToWorldTransform(car_p).ExtractTranslation()[2])
            obs["car_z_world"] = car_z
            obs["car_z_rel"] = car_z - LOWER_FLOOR_Z

        closed_x = ELEV_X_MIN + (ELEV_DOOR_WIDTH * 0.5 - 0.004) * 0.5
        for floor_tag in ("upper", "lower"):
            dp = self.stage.GetPrimAtPath(self.door_paths[f"{floor_tag}_L"])
            if dp.IsValid():
                dx = float(xc.GetLocalToWorldTransform(dp).ExtractTranslation()[0])
                obs[f"door_{floor_tag}_open"] = max(0.0, closed_x - dx)

        for key, cap_path in self.button_cap_paths.items():
            cp = self.stage.GetPrimAtPath(cap_path)
            if cp.IsValid():
                cy = float(xc.GetLocalToWorldTransform(cp).ExtractTranslation()[1])
                obs[f"btn_{key}_depth"] = max(0.0, cy - BUTTON_REST_Y)

        return obs

    def set_car_target(self, target_rel_z: float) -> None:
        jp = self.stage.GetPrimAtPath(self.car_joint_path)
        if jp.IsValid():
            drv = UsdPhysics.DriveAPI.Get(jp, "linear")
            if drv:
                drv.GetTargetPositionAttr().Set(float(target_rel_z))

    def set_door_target(self, floor_tag: str, open_dist: float) -> None:
        for side, sgn in (("L", -1.0), ("R", +1.0)):
            jp = self.stage.GetPrimAtPath(self.door_joint_paths[f"{floor_tag}_{side}"])
            if jp.IsValid():
                drv = UsdPhysics.DriveAPI.Get(jp, "linear")
                if drv:
                    drv.GetTargetPositionAttr().Set(float(sgn * open_dist))

    def set_button_led(self, key: str, mode: str) -> None:
        sh = self.button_led_shaders.get(key)
        if sh is None:
            return
        if mode == "calling":
            sh.GetInput("diffuseColor").Set(Gf.Vec3f(1.0, 0.72, 0.15))
            sh.GetInput("emissiveColor").Set(Gf.Vec3f(1.8, 1.0, 0.1))
        elif mode == "arrived":
            sh.GetInput("diffuseColor").Set(Gf.Vec3f(0.25, 0.95, 0.45))
            sh.GetInput("emissiveColor").Set(Gf.Vec3f(0.2, 1.5, 0.4))
        else:
            sh.GetInput("diffuseColor").Set(Gf.Vec3f(0.75, 0.85, 0.95))
            sh.GetInput("emissiveColor").Set(Gf.Vec3f(0.15, 0.35, 0.55))


class ElevatorFSMController:
    """물리 버튼 감지 및 자동 승강·개폐 상태 머신(FSM) 제어기."""

    def __init__(self, task: ElevatorRuntimeTask):
        self.task = task
        self.state = "IDLE_LOWER"
        self.car_cmd = 0.0
        self.door_upper_cmd = 0.0
        self.door_lower_cmd = 0.0
        self.state_timer = 0.0
        self._soft_upper_call = False
        self._soft_lower_call = False
        self._soft_close_now = False

    def reset(self) -> None:
        self.state = "IDLE_LOWER"
        self.car_cmd = 0.0
        self.door_upper_cmd = 0.0
        self.door_lower_cmd = 0.0
        self.state_timer = 0.0
        self._soft_upper_call = False
        self._soft_lower_call = False
        self._soft_close_now = False
        self.task.set_car_target(0.0)
        self.task.set_door_target("upper", 0.0)
        self.task.set_door_target("lower", 0.0)
        self.task.set_button_led("upper_call", "idle")
        self.task.set_button_led("lower_call", "idle")
        self.task.set_button_led("car_close", "idle")

    def press_upper_call(self) -> None:
        self._soft_upper_call = True

    def press_lower_call(self) -> None:
        self._soft_lower_call = True

    def press_close_and_go_down(self) -> None:
        self._soft_close_now = True

    @staticmethod
    def _ramp(curr: float, target: float, speed: float, dt: float) -> float:
        diff = target - curr
        step = speed * dt
        if abs(diff) <= step:
            return target
        return curr + math.copysign(step, diff)

    def _transition(self, new_state: str) -> None:
        if self.state != new_state:
            print(f"[ElevatorCtrl] {self.state} -> {new_state}")
            self.state = new_state
            self.state_timer = 0.0

    def forward(self, obs: Dict[str, float], dt: float) -> None:
        dt = max(0.0, min(dt, 0.05))
        self.state_timer += dt

        upper_pressed = (obs.get("btn_upper_call_depth", 0.0) >= BUTTON_TRIGGER_DEPTH) or self._soft_upper_call
        lower_pressed = (obs.get("btn_lower_call_depth", 0.0) >= BUTTON_TRIGGER_DEPTH) or self._soft_lower_call
        close_pressed = self._soft_close_now
        self._soft_upper_call = False
        self._soft_lower_call = False
        self._soft_close_now = False

        car_z_rel = obs.get("car_z_rel", 0.0)
        u_open = obs.get("door_upper_open", 0.0)
        l_open = obs.get("door_lower_open", 0.0)

        if self.state == "IDLE_LOWER":
            self.car_cmd = 0.0
            self.door_upper_cmd = 0.0
            self.door_lower_cmd = 0.0
            self.task.set_button_led("upper_call", "idle")
            self.task.set_button_led("lower_call", "idle")
            if upper_pressed:
                self.task.set_button_led("upper_call", "calling")
                self._transition("MOVING_UP")
            elif lower_pressed:
                self.task.set_button_led("lower_call", "calling")
                self._transition("OPENING_LOWER")

        elif self.state == "MOVING_UP":
            self.car_cmd = self._ramp(self.car_cmd, FLOOR_HEIGHT, CAR_SPEED_MPS, dt)
            if abs(car_z_rel - FLOOR_HEIGHT) < 0.035 and abs(self.car_cmd - FLOOR_HEIGHT) < 0.01:
                self.task.set_button_led("upper_call", "arrived")
                self._transition("OPENING_UPPER")

        elif self.state == "OPENING_UPPER":
            self.door_upper_cmd = self._ramp(self.door_upper_cmd, ELEV_OPEN_SLIDE, DOOR_SPEED_MPS, dt)
            if u_open >= ELEV_OPEN_SLIDE - 0.03 and abs(self.door_upper_cmd - ELEV_OPEN_SLIDE) < 0.005:
                self._transition("WAIT_BOARDING")

        elif self.state == "WAIT_BOARDING":
            if close_pressed or self.state_timer >= WAIT_BOARDING_SEC:
                self.task.set_button_led("car_close", "calling")
                self._transition("CLOSING_UPPER")

        elif self.state == "CLOSING_UPPER":
            self.door_upper_cmd = self._ramp(self.door_upper_cmd, 0.0, DOOR_SPEED_MPS, dt)
            if u_open <= 0.025 and self.door_upper_cmd <= 0.005:
                self.task.set_button_led("upper_call", "idle")
                self.task.set_button_led("car_close", "idle")
                self._transition("MOVING_DOWN")

        elif self.state == "MOVING_DOWN":
            self.car_cmd = self._ramp(self.car_cmd, 0.0, CAR_SPEED_MPS, dt)
            if abs(car_z_rel - 0.0) < 0.035 and self.car_cmd <= 0.01:
                self.task.set_button_led("lower_call", "arrived")
                self._transition("OPENING_LOWER")

        elif self.state == "OPENING_LOWER":
            self.door_lower_cmd = self._ramp(self.door_lower_cmd, ELEV_OPEN_SLIDE, DOOR_SPEED_MPS, dt)
            if l_open >= ELEV_OPEN_SLIDE - 0.03 and abs(self.door_lower_cmd - ELEV_OPEN_SLIDE) < 0.005:
                self._transition("WAIT_UNLOAD")

        elif self.state == "WAIT_UNLOAD":
            if close_pressed or self.state_timer >= WAIT_UNLOAD_SEC:
                self._transition("CLOSING_LOWER")

        elif self.state == "CLOSING_LOWER":
            self.door_lower_cmd = self._ramp(self.door_lower_cmd, 0.0, DOOR_SPEED_MPS, dt)
            if l_open <= 0.025 and self.door_lower_cmd <= 0.005:
                self.task.set_button_led("lower_call", "idle")
                self._transition("IDLE_LOWER")

        self.task.set_car_target(self.car_cmd)
        self.task.set_door_target("upper", self.door_upper_cmd)
        self.task.set_door_target("lower", self.door_lower_cmd)


def attach_elevator_controller() -> Tuple[ElevatorRuntimeTask, ElevatorFSMController]:
    """현재 열린 second_floor/corridor_env.usd Stage에 엘리베이터 자동 제어 루프를 연결."""
    stage = omni.usd.get_context().get_stage()
    if not stage.GetPrimAtPath(ElevatorRuntimeTask.ROOT_PATH).IsValid():
        raise RuntimeError("현재 Stage에 /World/Corridor_All/ElevatorSystem 이 없습니다. second_floor/corridor_env.usd 를 먼저 열어주세요.")

    old_sub = getattr(builtins, "_echo_elevator_sub", None)
    if old_sub is not None:
        try:
            old_sub.unsubscribe()
        except Exception:
            pass

    timeline = omni.timeline.get_timeline_interface()
    task = ElevatorRuntimeTask(stage)
    ctrl = ElevatorFSMController(task)
    was_playing = {"v": False}

    def _on_update(evt):
        playing = timeline.is_playing()
        if not playing:
            if was_playing["v"]:
                ctrl.reset()
                was_playing["v"] = False
            return
        was_playing["v"] = True
        dt = float(evt.payload.get("dt", 1.0 / 60.0))
        ctrl.forward(task.get_observations(), dt)

    sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
        _on_update, name="echo_trash_elevator_fsm"
    )
    builtins._echo_elevator_sub = sub
    builtins.echo_elevator_task = task
    builtins.echo_elevator_ctrl = ctrl
    print("[ElevatorCtrl] second_floor 엘리베이터 자동 제어기 연결 완료 (Play 후 버튼 누름 감지 활성화)")
    return task, ctrl


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    attach_elevator_controller()
