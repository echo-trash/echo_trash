"""[Task] Arm AMR + Tray AMR 동시 출발 및 다중 호수 연속 수거 총괄 코디네이터 (Part 2 핵심 노드).

시나리오 상태 머신 (FSM):
  1. IDLE          : 호출 큐(`/echo_trash/call_room` 또는 시작 파라미터 `target_rooms`)에서 다음 호수 선택
  2. DISPATCH_BOTH : Arm AMR(쓰레기 앞)과 Tray AMR(1차 예비 대기점)을 **동시에 출발**시킨다.
                     - 현재 구역 -> 목표 구역에 따라 복도 교차점 경유지를 동적 생성하므로
                       엘베(0) -> 2번 -> 1번 -> 3번 -> 0번 등 어떤 순서로 연속 호출해도 이동 가능
                     - Arm(0.55 m/s) > Tray(0.38 m/s) + Tray 동적 양보로 항상 Arm이 먼저 도착
  3. DETECT_TRASH  : Arm 선도착 후 Part 3 비전 객체 인식 단계 (현재 `detect_mock_sec` 대기 Mock —
                     추후 Part 3 `/echo_trash/detect_trash` 서비스 호출로 교체)
  4. TRAY_DOCKING  : 인식 완료 + Tray 1차 예비 대기 완료 시 Tray를 Arm 옆 적재 위치(~0.90 m)로 합류
  5. PICK_AND_LOAD : 두 AMR 배치 완료 -> Part 4 로봇팔 파지·적재 단계 (현재 `pick_mock_sec` 대기 Mock —
                     추후 Part 4 `/echo_trash/pick_and_load` 서비스 호출로 교체)
                     완료 후 큐에 다음 방이 있으면 자동으로 연속 이동!

실행 예시:
  # 1) 기본: 1번 방 소화기 테스트 후 다음 호출 대기
  ros2 run part2_nav_coordinator dual_amr_coordinator --ros-args -p use_sim_time:=true

  # 2) 다중 호수 연속 시나리오 (예: 2번 -> 1번 -> 3번 순서대로 자동 순회)
  ros2 run part2_nav_coordinator dual_amr_coordinator --ros-args -p use_sim_time:=true -p target_rooms:="[2, 1, 3]"

  # 3) 실행 중 추가 호수 호출 (다른 터미널)
  ros2 topic pub --once /echo_trash/call_room std_msgs/msg/Int32 "{data: 2}"
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
import math
from pathlib import Path
from typing import Dict, List, Optional

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32
import yaml

from part2_nav_coordinator.nav_action_controller import (
    DEFAULT_ARM_NAV_ACTION,
    NavActionController,
)
from part2_nav_coordinator.tray_nav_task import ACTION_TRAY_NAV

# ICD(docs/04_ICD_TEMPLATE.md) 기준 토픽 및 기본 상수
TOPIC_CALL_ROOM = "/echo_trash/call_room"
DEFAULT_GOALS_FILENAME = "room_goals.yaml"
DEFAULT_TARGET_ROOMS = [1]          # 기본 테스트: 1번 방
DEFAULT_DETECT_MOCK_SEC = 3.0       # Part 3 비전 객체 인식 Mock 대기 (초)
DEFAULT_PICK_MOCK_SEC = 3.0         # Part 4 로봇팔 파지·적재 Mock 대기 (초)
DISPATCH_TICK_SEC = 0.5
WAYPOINT_PASS_RADIUS_M = 0.55       # 중간 교차점 통과 반경
FINAL_GOAL_PASS_RADIUS_M = 0.25     # 최종 쓰레기 앞 도착 확정 반경
FINAL_GOAL_HOLD_SEC = 1.5


class MissionState(Enum):
    IDLE = auto()
    DISPATCH_BOTH = auto()   # Arm(쓰레기 앞) + Tray(예비 대기점) 동시 출발
    DETECT_TRASH = auto()    # Arm 도착 후 쓰레기 인식 (Part 3 Mock)
    TRAY_DOCKING = auto()    # Tray가 Arm 옆 로봇팔 적재 위치(~0.90 m)로 합류
    PICK_AND_LOAD = auto()   # 로봇팔 파지 및 트레이 적재 (Part 4 Mock)


@dataclass(frozen=True)
class PoseGoal:
    x: float
    y: float
    yaw_rad: float
    label: str


@dataclass(frozen=True)
class RoomMission:
    """단일 호수의 구역 및 Arm/Tray 목표 좌표 묶음."""

    room_id: int
    name: str
    zone: str  # "elevator" | "room1" | "corridor"
    arm_goal: PoseGoal
    tray_staging: PoseGoal
    tray_dock: PoseGoal


class DualAmrCoordinatorTask(Node):
    """두 AMR의 동시 출발·선도착·합류·다중 호수 연속 이동을 조율하는 총괄 Task 노드."""

    def __init__(self) -> None:
        super().__init__("dual_amr_coordinator")

        default_goals = str(
            Path(get_package_share_directory("part2_nav_coordinator"))
            / "config"
            / DEFAULT_GOALS_FILENAME
        )
        self.declare_parameter("goals_file", default_goals)
        self.declare_parameter("target_rooms", DEFAULT_TARGET_ROOMS)
        self.declare_parameter("arm_action_name", DEFAULT_ARM_NAV_ACTION)
        self.declare_parameter("tray_action_name", ACTION_TRAY_NAV)
        self.declare_parameter("detect_mock_sec", DEFAULT_DETECT_MOCK_SEC)
        self.declare_parameter("pick_mock_sec", DEFAULT_PICK_MOCK_SEC)

        goals_path = Path(self.get_parameter("goals_file").get_parameter_value().string_value)
        arm_action = self.get_parameter("arm_action_name").get_parameter_value().string_value
        tray_action = self.get_parameter("tray_action_name").get_parameter_value().string_value
        self._detect_mock_sec = (
            self.get_parameter("detect_mock_sec").get_parameter_value().double_value
        )
        self._pick_mock_sec = (
            self.get_parameter("pick_mock_sec").get_parameter_value().double_value
        )

        self._frame_id, self._waypoint_settle_sec, self._hubs, self._missions = (
            self._load_config(goals_path)
        )

        # 공용 NavActionController를 Arm / Tray Action에 각각 연결
        self._arm_nav = NavActionController(
            self, name="ArmNav", action_name=arm_action, frame_id=self._frame_id
        )
        self._tray_nav = NavActionController(
            self, name="TrayNav", action_name=tray_action, frame_id=self._frame_id
        )

        self._state = MissionState.IDLE
        self._current_room_id: int = 0
        self._current_zone: str = "elevator"
        self._queue: deque[int] = deque()
        self._mission: Optional[RoomMission] = None
        self._arm_legs: deque[PoseGoal] = deque()

        # 동시 출발 합류 동기화 플래그
        self._detection_done = False
        self._tray_staging_arrived = False
        self._settle_timer = None
        self._detect_timer = None
        self._pick_timer = None

        self.create_subscription(Int32, TOPIC_CALL_ROOM, self._on_call_msg, 10)

        init_rooms = list(
            self.get_parameter("target_rooms").get_parameter_value().integer_array_value
        )
        for rid in init_rooms:
            if rid >= 0:
                self.enqueue_room(int(rid))

        self.create_timer(DISPATCH_TICK_SEC, self._tick)
        self.get_logger().info(
            f"[Coordinator] 준비 완료 | 등록 호수: {sorted(self._missions.keys())} "
            f"| 시작 대기열: {list(self._queue)} "
            f"| Mock(인식 {self._detect_mock_sec:.1f}s / 파지 {self._pick_mock_sec:.1f}s)"
        )

    def _load_config(
        self, path: Path
    ) -> tuple[str, float, Dict[str, PoseGoal], Dict[int, RoomMission]]:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        frame_id = str(data.get("frame_id", "map"))
        settle_sec = float(data.get("waypoint_settle_sec", 1.0))

        def _parse_pose(d: dict, label: str) -> PoseGoal:
            return PoseGoal(
                x=float(d["x"]),
                y=float(d["y"]),
                yaw_rad=math.radians(float(d.get("yaw_deg", 0.0))),
                label=label,
            )

        hubs: Dict[str, PoseGoal] = {}
        for hname, hd in (data.get("hubs") or {}).items():
            hubs[str(hname)] = _parse_pose(hd, str(hd.get("label", hname)))

        missions: Dict[int, RoomMission] = {}
        for raw_id, entry in (data.get("rooms") or {}).items():
            rid = int(raw_id)
            missions[rid] = RoomMission(
                room_id=rid,
                name=str(entry.get("name", f"{rid}번 방")),
                zone=str(entry.get("zone", "corridor")),
                arm_goal=_parse_pose(entry["arm_goal"], f"{rid}번 Arm 목표"),
                tray_staging=_parse_pose(entry["tray_staging_goal"], f"{rid}번 Tray 1차 대기"),
                tray_dock=_parse_pose(entry["tray_dock_goal"], f"{rid}번 Tray 팔 합류"),
            )
        return frame_id, settle_sec, hubs, missions

    def _on_call_msg(self, msg: Int32) -> None:
        self.enqueue_room(int(msg.data))

    def enqueue_room(self, room_id: int) -> None:
        if room_id not in self._missions:
            self.get_logger().warn(f"[Coordinator] 미등록 호수({room_id}) 호출 무시")
            return
        if (self._mission and self._mission.room_id == room_id) or room_id in self._queue:
            self.get_logger().info(f"[Coordinator] {room_id}번 방은 이미 진행/대기 중입니다.")
            return
        self._queue.append(room_id)
        self.get_logger().info(
            f"[Coordinator] 호출 큐 등록 -> {room_id}번 ({self._missions[room_id].name}) "
            f"| 현재 대기열: {list(self._queue)}"
        )

    def _build_arm_legs(self, from_zone: str, target: RoomMission) -> List[PoseGoal]:
        """현재 구역 -> 목표 구역에 맞는 Arm AMR 경유지 리스트를 동적 생성한다.

        엘베(0) <-> 1번 <-> 2번 <-> 3번 어떤 순서로 이동해도 코너/박스/자전거를 안전 통과한다.
        """
        legs: List[PoseGoal] = []
        west = self._hubs.get("corridor_west_corner")
        east = self._hubs.get("corridor_east_entry")
        to_zone = target.zone

        if from_zone == "elevator" and to_zone == "corridor":
            if west:
                legs.append(PoseGoal(west.x, west.y, math.radians(30.0), "엘베홀 코너 경유"))
            if east:
                legs.append(PoseGoal(east.x, east.y, math.radians(90.0), "긴 복도 진입 경유"))
        elif from_zone == "room1" and to_zone == "corridor":
            if east:
                legs.append(PoseGoal(east.x, east.y, math.radians(90.0), "긴 복도 진입 경유"))
        elif from_zone == "corridor" and to_zone == "room1":
            if east:
                legs.append(PoseGoal(east.x, east.y, math.radians(-90.0), "긴 복도 탈출 경유"))
        elif from_zone == "corridor" and to_zone == "elevator":
            if east:
                legs.append(PoseGoal(east.x, east.y, math.radians(-90.0), "긴 복도 탈출 경유"))
            if west:
                legs.append(PoseGoal(west.x, west.y, math.radians(180.0), "엘베홀 복귀 코너"))
        elif from_zone == "room1" and to_zone == "elevator":
            if west:
                legs.append(PoseGoal(west.x, west.y, math.radians(180.0), "엘베홀 복귀 코너"))

        legs.append(target.arm_goal)
        return legs

    def _tick(self) -> None:
        if self._state != MissionState.IDLE or not self._queue:
            return

        rid = self._queue.popleft()
        self._mission = self._missions[rid]
        self._arm_legs = deque(self._build_arm_legs(self._current_zone, self._mission))
        self._detection_done = False
        self._tray_staging_arrived = False
        self._state = MissionState.DISPATCH_BOTH

        self.get_logger().info(
            f"[Coordinator] === 미션 시작: {self._current_room_id}번({self._current_zone}) "
            f"-> {rid}번({self._mission.name}) | Arm & Tray 동시 출발! ==="
        )
        # 1) Arm AMR 출발 (쓰레기 앞 수거 위치)
        self._send_next_arm_leg()

        # 2) Tray AMR 동시 출발 (1차 예비 대기점으로 추종 — Arm 통과까지 자동 양보)
        stg = self._mission.tray_staging
        sent_tray = self._tray_nav.send_goal(
            x=stg.x,
            y=stg.y,
            yaw_rad=stg.yaw_rad,
            label=stg.label,
            on_done=self._on_tray_staging_done,
        )
        if not sent_tray:
            self.get_logger().error("[Coordinator] Tray AMR 동시 출발 실패")

    # ------------------------------------------------------------------
    # Arm AMR 주행 + 선도착 후 Part 3 비전 인식 (Mock)
    # ------------------------------------------------------------------
    def _send_next_arm_leg(self) -> None:
        if not self._arm_legs:
            return
        leg = self._arm_legs[0]
        is_wp = len(self._arm_legs) > 1
        sent = self._arm_nav.send_goal(
            x=leg.x,
            y=leg.y,
            yaw_rad=leg.yaw_rad,
            label=leg.label,
            on_done=self._on_arm_leg_done,
            arrival_radius_m=WAYPOINT_PASS_RADIUS_M if is_wp else FINAL_GOAL_PASS_RADIUS_M,
            arrival_hold_sec=0.0 if is_wp else FINAL_GOAL_HOLD_SEC,
        )
        if sent:
            self._arm_legs.popleft()

    def _on_arm_leg_done(self, success: bool, message: str) -> None:
        if not success:
            self.get_logger().error(f"[Coordinator] Arm AMR 이동 실패: {message}")
            self._abort_mission()
            return

        if self._arm_legs:
            # 교차점 통과 후 SLAM 지도 갱신 잠시 대기
            self._settle_timer = self.create_timer(self._waypoint_settle_sec, self._on_arm_settle)
            return

        if self._mission is None:
            return

        # 0번(엘리베이터 복귀)은 쓰레기 인식 없이 곧바로 Tray 최종 주차 진행
        if self._mission.room_id == 0:
            self._detection_done = True
            self.get_logger().info("[Coordinator] Arm AMR 엘리베이터 복귀 완료!")
            self._try_start_tray_docking()
            return

        self._state = MissionState.DETECT_TRASH
        self.get_logger().info(
            f"[Coordinator] Arm AMR {self._mission.room_id}번 방 선도착 완료! ({message}) "
            f"-> [Part 3 비전 인식 Mock] {self._detect_mock_sec:.1f}초 대기 시작"
        )
        # TODO(Part 3 통합): 아래 타이머를 `/echo_trash/detect_trash` 서비스 호출로 교체
        self._detect_timer = self.create_timer(self._detect_mock_sec, self._on_detection_done)

    def _on_arm_settle(self) -> None:
        if self._settle_timer is not None:
            self._settle_timer.cancel()
            self.destroy_timer(self._settle_timer)
            self._settle_timer = None
        self._send_next_arm_leg()

    def _on_detection_done(self) -> None:
        if self._detect_timer is not None:
            self._detect_timer.cancel()
            self.destroy_timer(self._detect_timer)
            self._detect_timer = None
        self._detection_done = True
        self.get_logger().info("[Coordinator] [Part 3 비전 인식 완료(Mock)] 쓰레기(소화기) 확인됨!")
        self._try_start_tray_docking()

    # ------------------------------------------------------------------
    # Tray AMR 1차 예비 대기 -> 2차 로봇팔 적재 위치 최종 합류
    # ------------------------------------------------------------------
    def _on_tray_staging_done(self, success: bool, message: str) -> None:
        if not success:
            self.get_logger().error(f"[Coordinator] Tray 1차 예비 대기 이동 실패: {message}")
            return
        self._tray_staging_arrived = True
        self.get_logger().info("[Coordinator] Tray AMR 1차 예비 대기점 도착 완료!")
        self._try_start_tray_docking()

    def _try_start_tray_docking(self) -> None:
        """Arm 인식 완료 + Tray 1차 대기 도착이 모두 충족되면 Arm 옆 적재 위치로 합류한다."""
        if (
            self._mission is None
            or not self._detection_done
            or not self._tray_staging_arrived
            or self._state == MissionState.TRAY_DOCKING
        ):
            return

        self._state = MissionState.TRAY_DOCKING
        dock = self._mission.tray_dock
        self.get_logger().info(
            f"[Coordinator] Tray AMR 최종 근접 합류 시작 -> {dock.label} "
            f"({dock.x:.2f}, {dock.y:.2f})"
        )
        self._tray_nav.send_goal(
            x=dock.x,
            y=dock.y,
            yaw_rad=dock.yaw_rad,
            label=dock.label,
            on_done=self._on_tray_dock_done,
        )

    def _on_tray_dock_done(self, success: bool, message: str) -> None:
        if self._mission is None:
            return
        rid = self._mission.room_id

        if not success:
            self.get_logger().error(f"[Coordinator] Tray 최종 합류 실패: {message}")
            self._finish_mission(update_location=False)
            return

        if rid == 0:
            self.get_logger().info("[Coordinator] === 두 AMR 엘리베이터 앞 대기소 복귀 완료! ===")
            self._finish_mission(update_location=True)
            return

        self._state = MissionState.PICK_AND_LOAD
        self.get_logger().info(
            f"[Coordinator] === {rid}번 방 Arm + Tray 배치 완료! ({message}) "
            f"-> [Part 4 파지·적재 Mock] {self._pick_mock_sec:.1f}초 대기 ==="
        )
        # TODO(Part 4 통합): 아래 타이머를 `/echo_trash/pick_and_load` 서비스 호출로 교체
        self._pick_timer = self.create_timer(self._pick_mock_sec, self._on_pick_done)

    def _on_pick_done(self) -> None:
        if self._pick_timer is not None:
            self._pick_timer.cancel()
            self.destroy_timer(self._pick_timer)
            self._pick_timer = None
        rid = self._mission.room_id if self._mission else -1
        self.get_logger().info(
            f"[Coordinator] [Part 4 파지·적재 완료(Mock)] {rid}번 방 수거 종료! "
            f"(남은 호출 큐: {list(self._queue)})"
        )
        self._finish_mission(update_location=True)

    def _finish_mission(self, update_location: bool) -> None:
        if update_location and self._mission is not None:
            self._current_room_id = self._mission.room_id
            self._current_zone = self._mission.zone
        self._mission = None
        self._arm_legs.clear()
        self._state = MissionState.IDLE

    def _abort_mission(self) -> None:
        self._arm_nav.cancel_goal()
        self._tray_nav.cancel_goal()
        for t_attr in ("_settle_timer", "_detect_timer", "_pick_timer"):
            tmr = getattr(self, t_attr)
            if tmr is not None:
                tmr.cancel()
                self.destroy_timer(tmr)
                setattr(self, t_attr, None)
        self._mission = None
        self._arm_legs.clear()
        self._state = MissionState.IDLE


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DualAmrCoordinatorTask()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node._abort_mission()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
