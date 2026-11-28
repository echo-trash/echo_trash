"""Corridor geometry, obstacle list, and trash-based room definitions (map/corridor_env.usd)."""

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float  # rad


@dataclass(frozen=True)
class CircleObstacle:
    """추후 박스·소화기·자전거 등 장애물 안전거리 검사용 원형 장애물."""
    name: str
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class RoomTrashSpec:
    room_id: int
    name: str
    trash_xy: Tuple[float, float]       # 실제 배치된 쓰레기봉투 중심 (x, y)
    inward_normal: Tuple[float, float]  # 벽 -> 복도 안쪽 단위 법선 벡터
    corridor_yaw: float                 # 해당 복도의 기본 진행 방향 (rad)
    tray_stage_point: Tuple[float, float]


# ---------------------------------------------------------------------------
# 복도 'ㄴ'자 실측 경계 (map/corridor_env.usd 기준)
# - 세로 복도: x in [-8.46, -5.29], y in [-3.14, 3.66]
# - 가로 복도: x in [-5.29, -0.50], y in [-3.14, -0.26]
# ---------------------------------------------------------------------------
WALL_MARGIN_M = 0.42  # 차체 길이 절반(0.39m) 고려 안전 여유

VERTICAL_X_BOUNDS = (-8.46 + WALL_MARGIN_M, -5.29 - WALL_MARGIN_M)     # (-8.04, -5.71)
VERTICAL_Y_BOUNDS = (-3.14 + WALL_MARGIN_M, 3.66 - WALL_MARGIN_M)      # (-2.72,  3.24)

HORIZONTAL_X_BOUNDS = (-8.46 + WALL_MARGIN_M, -0.50 - WALL_MARGIN_M)   # (-8.04, -0.92)
HORIZONTAL_Y_BOUNDS = (-3.14 + WALL_MARGIN_M, -0.26 - WALL_MARGIN_M)   # (-2.72, -0.68)

VERTICAL_CENTER_X = -6.88
HORIZONTAL_CENTER_Y = -1.70
CORNER_WAYPOINT = (VERTICAL_CENTER_X, HORIZONTAL_CENTER_Y)

# 엘리베이터 앞 시작/복귀 위치 (엘베 내렸을 때 기준 좌: Arm, 우: Tray, 복도 정면 -Y)
ELEVATOR_ARM_POSE = Pose2D(x=-5.97, y=2.90, yaw=-math.pi / 2.0)
ELEVATOR_TRAY_POSE = Pose2D(x=-7.81, y=2.90, yaw=-math.pi / 2.0)

# 쓰레기 기준 Arm 파지 안전 거리 및 Tray 뒤쪽 1열(종대) 정렬 거리
ARM_STANDOFF_M = 1.00          # 쓰레기봉투에서 복도 안쪽 1.00 m (차체·의자 회피 + 횡전도 안정 황금점)
TRAY_BEHIND_OFFSET_M = 1.05    # Arm 뒤쪽 1.05 m (차체 간격 0.27 m 여유, M1013 리치 내)
ROBOT_FOOTPRINT_RADIUS_M = 0.44

# 추후 박스·소화기·자전거 장애물을 여기에 추가하면 자동으로 충돌 회피 정차 각도를 선택함
STATIC_OBSTACLES: List[CircleObstacle] = []

# 1·2·3호실 실제 쓰레기봉투 위치 및 복도 평행 축 정의
# - 1호실: 쓰레기 (-8.17, -1.41), 세로 복도 평행(-90°/+90°)으로 서면 회전 없이 오른쪽/왼쪽 파지 후 뒤쪽 Tray 투하
# - 2호실: 쓰레기 (-3.13, -2.97), 가로 복도 평행(0°/180°)으로 서면 회전 없이 옆 파지 후 뒤쪽 Tray 투하
# - 3호실: 쓰레기 (-2.93, -0.47), 가로 복도 평행(0°/180°)으로 서면 회전 없이 옆 파지 후 뒤쪽 Tray 투하
ROOMS: Dict[int, RoomTrashSpec] = {
    1: RoomTrashSpec(
        room_id=1,
        name="1호실 (쓰레기 기준 · 최적 평행)",
        trash_xy=(-8.17, -1.41),
        inward_normal=(1.0, 0.0),
        corridor_yaw=-math.pi / 2.0,
        tray_stage_point=(-7.22, 0.85),
    ),
    2: RoomTrashSpec(
        room_id=2,
        name="2호실 (쓰레기 기준 · 최적 평행)",
        trash_xy=(-3.13, -2.97),
        inward_normal=(0.0, 1.0),
        corridor_yaw=0.0,
        tray_stage_point=(-4.85, -1.95),
    ),
    3: RoomTrashSpec(
        room_id=3,
        name="3호실 (쓰레기 기준 · 최적 평행)",
        trash_xy=(-2.93, -0.47),
        inward_normal=(0.0, -1.0),
        corridor_yaw=0.0,
        tray_stage_point=(-4.85, -1.45),
    ),
}

# 객체인식 대체 대기 시간 (초)
PERCEPTION_WAIT_SEC = 5.0
