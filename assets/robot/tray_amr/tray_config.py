"""Echo Trash Tray AMR 공통 설정값 (build / test / 무게 센서 스크립트가 모두 이 파일만 참조).

- Arm AMR(mobile_manipulator)과 같은 Ranger Mini 차체·주행 그래프·LiDAR·전방 카메라를 재사용하고,
  로봇팔 대신 '낮은 받침대 + 무게 센서 + 수거 바구니'를 올린다.
- 차체 실측값(데크 높이, 바퀴 위치 등)은 mobile_manipulator/mm_config.py 를 '읽기만' 한다 (원본 수정 없음).
- 거리 m, 각도 rad, 질량 kg, 힘 N (도 단위 변수는 끝에 _deg).
- 이름은 docs/04_ICD_TEMPLATE.md 기준 (Tray AMR = /tray_robot, tray_robot/odom → tray_robot/base_link → tray_link).
  ⚠ bin_weight / bin_full 은 ICD 미기재 토픽 → 팀장 합의 후 확정 (합의 전 임시 이름).
- 이 파일은 pxr / isaacsim 을 import 하지 않으므로 일반 python3 로도 읽을 수 있다.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

# 모든 경로는 이 파일 위치 기준 상대경로 → 팀원 PC 계정명이 달라도 동작
ASSET_DIR = Path(__file__).resolve().parent
MM_DIR = ASSET_DIR.parent / "mobile_manipulator"          # Arm AMR 폴더 (읽기 전용으로 재사용)
sys.path.insert(0, str(MM_DIR))
import mm_config as MM  # noqa: E402  (차체 실측값·센서 사양·안전 임계값 재사용)

OUTPUT_USD = ASSET_DIR / "tray_amr.usd"
BASKET_USD = ASSET_DIR / "trash_basket.usd"
SENSOR_USD = ASSET_DIR / "weight_sensor.usd"

# ---------------------------------------------------------------------------
# 1. 모바일 베이스 (Arm AMR 과 같은 Ranger Mini 원본을 참조, 파일 복사 없음)
# ---------------------------------------------------------------------------
BASE_USD_REL = "../mobile_manipulator/third_party/ranger_mini/Ranger Mini.usda"   # tray_amr.usd 기준 상대경로
BASE_VARIANTS = MM.BASE_VARIANTS
ROBOT_ROOT_NAME = "tray_amr"          # defaultPrim 이름
BASE_LINK = MM.BASE_LINK              # "base_link"
DECK_TOP_Z = MM.DECK_TOP_Z            # 0.330 m (데크 윗면, base_link 기준)
WHEEL_POSITIONS = MM.WHEEL_POSITIONS

# ---------------------------------------------------------------------------
# 2. 받침대 tray_mount_link — Arm AMR 과 같은 '기둥 4개 + 상판' 구조, 높이만 낮춤
#    기둥 간격(0.35 m 정사각)을 Arm AMR 과 똑같이 둬서 LiDAR 사각지대·near range(0.26 m)가 그대로 유지됨.
#    상판만 바구니 크기로 넓힘 (기둥 바깥으로 내민 캔틸레버 구조)
# ---------------------------------------------------------------------------
@dataclass
class TrayStandSpec:
    height: float = 0.12                                  # 데크 윗면 → 상판 윗면 (m), 요구 0.10~0.15
    plate_size_xy: Tuple[float, float] = (0.66, 0.46)     # 상판 (무게 센서 하부 본체를 받칠 크기)
    plate_thickness: float = 0.015
    pillar_span_xy: Tuple[float, float] = (0.35, 0.35)    # 기둥 바깥 모서리 간격 = Arm AMR 상판 크기와 동일
    pillar_section: Tuple[float, float] = MM.STAND.pillar_section   # 0.03 x 0.03 (기존 유지)
    center_xy: Tuple[float, float] = MM.STAND.center_xy             # 데크 평평한 구간 중앙 (-0.015, 0)
    plate_density: float = 2700.0                         # 알루미늄
    pillar_linear_mass: float = MM.STAND.pillar_linear_mass

    @property
    def pillar_height(self) -> float:
        return self.height - self.plate_thickness

    @property
    def top_z(self) -> float:
        return DECK_TOP_Z + self.height


STAND = TrayStandSpec()

# ---------------------------------------------------------------------------
# 3. 무게 센서 (weight_sensor.usd) — 하부 본체(받침대에 고정) + 상부 측정판(바구니를 받침)
#    측정판 ↔ 하부 본체를 잇는 Fixed Joint 의 '관절 반력'을 PhysX 에서 읽어 하중(N)을 구한다.
# ---------------------------------------------------------------------------
@dataclass
class WeightSensorSpec:
    body_size: Tuple[float, float, float] = (0.62, 0.42, 0.020)    # 하부 본체 (x, y, 두께)
    platter_size: Tuple[float, float, float] = (0.70, 0.50, 0.008)  # 상부 측정판 = 바구니 바닥 크기
    gap: float = 0.002                     # 본체 ↔ 측정판 틈 (시각용, 두 링크는 같은 Articulation 이라 서로 충돌 안 함)
    body_mass: float = 1.5                 # kg (로드셀 4개 + 프레임 근사)
    platter_mass: float = 1.2              # kg (알루미늄 판 근사) → 영점 보정에 포함
    range_max_kg: float = 30.0             # 전체 하중 측정 범위 (측정판 위 모든 질량)

    @property
    def thickness(self) -> float:
        return self.body_size[2] + self.gap + self.platter_size[2]


SENSOR = WeightSensorSpec()
SENSOR_ROOT_NAME = "weight_sensor"
SENSOR_BODY = "sensor_body"            # 하부 본체 강체 prim 이름
SENSOR_PLATTER = "sensor_platter"      # 상부 측정판 강체 prim 이름
SENSOR_JOINT = "load_cell_joint"       # 측정용 Fixed Joint (body0 = 본체, body1 = 측정판)

# ---------------------------------------------------------------------------
# 4. 수거 바구니 (trash_basket.usd) — 위가 열린 직사각형, 바닥 1장 + 벽 4장 충돌체 (속이 빈 구조)
# ---------------------------------------------------------------------------
@dataclass
class BasketSpec:
    size: Tuple[float, float, float] = (0.70, 0.50, 0.35)   # 바깥 치수 L x W x H
    wall: float = 0.01                                       # 벽·바닥 두께
    mass: float = 3.0                                        # kg (플라스틱)
    color: Tuple[float, float, float] = (0.15, 0.45, 0.25)

    @property
    def inner(self) -> Tuple[float, float, float]:
        L, W, H = self.size
        return (L - 2 * self.wall, W - 2 * self.wall, H - self.wall)

    @property
    def volume_l(self) -> float:
        a, b, c = self.inner
        return a * b * c * 1000.0


BASKET = BasketSpec()
BASKET_ROOT_NAME = "trash_basket"
# 바구니 내부 '바닥 중앙' 프레임 (ICD: tray_link = 적재 트레이 기준 프레임, Part 4 가 적재 목표로 사용)
FRAME_TRAY = "tray_link"

# 바구니 바닥 높이 (base_link 기준) = 받침대 윗면 + 센서 두께
BASKET_BOTTOM_Z = STAND.top_z + SENSOR.thickness
BASKET_TOP_Z = BASKET_BOTTOM_Z + BASKET.size[2]

# 물리 재질 (바구니·측정판): 봉투가 미끄러져 쌓이지 않게 마찰 약간 높게
BASKET_STATIC_FRICTION = 0.6
BASKET_DYNAMIC_FRICTION = 0.5
# 얇은 벽(0.01 m) 관통 방지: 충돌 오프셋 + 바구니 CCD
BASKET_CONTACT_OFFSET = 0.004
BASKET_REST_OFFSET = 0.0

# ---------------------------------------------------------------------------
# 5. 쓰레기봉투 (테스트용, 실제 봉투 에셋은 P1-4 trashbag_2k 에서 별도 작업)
# ---------------------------------------------------------------------------
BAG_VOLUME_L = 20.0
BAG_MASS = 5.0                                    # kg / 개 (팀 결정 2026-11-27: 4 → 5 kg)
# 팀 봉투 에셋 (Tier 1: 강체 + SDF 메쉬 충돌, 원점 = 봉투 바닥 중앙). 질량만 테스트 씬에서 BAG_MASS 로 덮어씀 (원본 수정 없음)
BAG_USD = ASSET_DIR.parent.parent / "props" / "trashbag_2k.gltf" / "trashbag_tier1_sdf.usd"
BAG_SIZE = (0.235, 0.206, 0.256)                  # 에셋 실측 바운딩 박스 (m)
BAG_STORAGE_XY = (-20.0, 20.0)                     # 하차한 봉투 보관 위치 (맵 밖). 재생 중 prim 삭제 대신 여기로 옮김

# ---------------------------------------------------------------------------
# 6. 무게 측정 / 만재 판단 (weight_sensor_script.py 가 OmniGraph 입력으로 받음 → GUI 에서도 값 변경 가능)
# ---------------------------------------------------------------------------
GRAVITY = 9.81
# 영점(Tare): '빈 바구니 + 측정판' 하중. 측정값으로 자동 영점을 잡지 않는다 (쓰레기가 든 채 Play 해도 0 으로 바뀌지 않게)
#  → 빌드 시 USD 질량으로 계산한 값을 기본 영점으로 넣고, 테스트에서 '빈 상태 측정값'과 일치하는지 검증한다.
TARE_MASS_KG = BASKET.mass + SENSOR.platter_mass
# 만재 = 봉투 3개 (팀 결정 2026-11-27, SR-07 max_capacity 2~3 과 일치). 5 kg x 3 = 15 kg
MAX_BAGS = 3
FULL_THRESHOLD_KG = 14.0         # 순수 쓰레기 이 값 이상 → bin_full True (15 kg 에서 측정 오차 1 kg 여유)
FULL_HYSTERESIS_KG = 0.5         # 만재 해제는 (기준 - 0.5 kg) 미만일 때만 → 노이즈로 깜빡이지 않게
MAX_PAYLOAD_KG = 15.0            # 순수 적재 상한 = 봉투 3개 (전복 여유 계산에 사용)
FILTER_TAU_S = 0.3               # 측정값 저역통과 시정수
STABLE_WINDOW_S = 0.5            # 이 시간 동안 변동폭이 STABLE_BAND 이내면 '안정' 판정
STABLE_BAND_KG = 0.2
ITEM_ADDED_MIN_KG = 1.0          # 안정 측정값이 이만큼 늘면 /echo_trash/tray_item_added 1회 발행
PUBLISH_RATE_HZ = 10.0

# ---------------------------------------------------------------------------
# 7. ROS 2 이름 (ICD 기준) — 두 로봇을 한 씬에 넣어도 겹치지 않게 전부 tray_robot 접두어
# ---------------------------------------------------------------------------
ROS_NAMESPACE = "tray_robot"
TF_PREFIX = f"{ROS_NAMESPACE}/"
TOPIC_CMD_VEL = MM.TOPIC_CMD_VEL          # /tray_robot/cmd_vel
TOPIC_ODOM = MM.TOPIC_ODOM                # /tray_robot/odom
TOPIC_SCAN = MM.TOPIC_SCAN                # /tray_robot/scan
TOPIC_SCAN_POINTS = MM.TOPIC_SCAN_POINTS  # /tray_robot/scan_points
TOPIC_JOINT_STATES = MM.TOPIC_JOINT_STATES
ENABLE_FRONT_CAM = False                  # 2026-12-03 비활성화: 미사용 AMR 전방 카메라 제거
FRONT_CAM_NS = f"{ROS_NAMESPACE}/camera"  # /tray_robot/camera/... (Arm AMR 의 /camera/... 와 분리)
TOPIC_CAM_RGB = MM.TOPIC_CAM_RGB
TOPIC_CAM_DEPTH = MM.TOPIC_CAM_DEPTH
TOPIC_CAM_POINTS = MM.TOPIC_CAM_POINTS
TOPIC_CAM_INFO = MM.TOPIC_CAM_INFO
TOPIC_BIN_WEIGHT = "bin_weight"           # /tray_robot/bin_weight  std_msgs/Float32 (kg)   ⚠ ICD 추가 필요
TOPIC_BIN_FULL = "bin_full"               # /tray_robot/bin_full    std_msgs/Bool           ⚠ ICD 추가 필요
TOPIC_ITEM_ADDED = "/echo_trash/tray_item_added"   # ICD 기존 토픽 (std_msgs/Bool, 적재 감지 시 true 1회)
TOPIC_CLOCK = "/clock"
PUBLISH_CLOCK = False            # 한 씬에 Arm AMR 과 같이 둘 때 /clock 중복 방지 (Tray 단독 테스트는 스크립트에서 켬)
PUBLISH_WORLD_TO_ODOM = False

PRIM_LIDAR = MM.PRIM_LIDAR
PRIM_FRONT_CAM = MM.PRIM_FRONT_CAM
PRIM_FRONT_CAM_OPTICAL = MM.PRIM_FRONT_CAM_OPTICAL
PRIM_MOUNT = "tray_mount_link"

FRAME_ODOM = f"{TF_PREFIX}odom"
FRAME_BASE = f"{TF_PREFIX}base_link"
FRAME_LIDAR = f"{TF_PREFIX}lidar_link"
FRAME_FRONT_CAM = f"{TF_PREFIX}camera_link"                     # Arm AMR camera_link 와 충돌 방지
FRAME_FRONT_CAM_OPTICAL = f"{TF_PREFIX}camera_color_optical_frame"
FRAME_MOUNT = f"{TF_PREFIX}tray_mount_link"

# ---------------------------------------------------------------------------
# 8. 센서·주행 안전 설정은 Arm AMR 값 그대로 (같은 차체·같은 그래프 스크립트)
# ---------------------------------------------------------------------------
LIDAR_CONFIG = MM.LIDAR_CONFIG
LIDAR_SCAN_Z = MM.LIDAR_SCAN_Z
LIDAR_MIN_RANGE_M = MM.LIDAR_MIN_RANGE_M
LIDAR_MAX_RANGE_M = MM.LIDAR_MAX_RANGE_M
LIDAR_SCAN_RATE_HZ = MM.LIDAR_SCAN_RATE_HZ
LIDAR_SCAN_BINS = MM.LIDAR_SCAN_BINS
LIDAR_HOUSING_HEIGHT = MM.LIDAR_HOUSING_HEIGHT
LIDAR_HOUSING_RADIUS = MM.LIDAR_HOUSING_RADIUS
FRONT_CAM_XYZ = MM.FRONT_CAM_XYZ
FRONT_CAM_PITCH_DEG = MM.FRONT_CAM_PITCH_DEG
FRONT_CAM_RESOLUTION = MM.FRONT_CAM_RESOLUTION
FRONT_CAM_HFOV_DEG = MM.FRONT_CAM_HFOV_DEG
FRONT_CAM_CLIP = MM.FRONT_CAM_CLIP
FRONT_CAM_HORIZONTAL_APERTURE_MM = MM.FRONT_CAM_HORIZONTAL_APERTURE_MM
CMD_VEL_TIMEOUT_ENABLED = MM.CMD_VEL_TIMEOUT_ENABLED
CMD_VEL_TIMEOUT_S = MM.CMD_VEL_TIMEOUT_S
WHEEL_BRAKE_ENABLED = MM.WHEEL_BRAKE_ENABLED
STEER_FOLD_ENABLED = getattr(MM, "STEER_FOLD_ENABLED", False)   # 조향 ±180° 뒤집힘 방지 (Arm AMR 과 같은 노드, mobile_manipulator/WORKLOG 19번)
# 적재 한도 인터록 (load_interlock_script.py): bin_full 이면 cmd_vel 차단 → 정지. 1차 정책, 추후 '시작 위치 복귀'로 교체 예정
LOAD_INTERLOCK_ENABLED = True
WHEEL_BRAKE_HOLD_S = MM.WHEEL_BRAKE_HOLD_S
WHEEL_BRAKE_STIFFNESS = MM.WHEEL_BRAKE_STIFFNESS
WHEEL_BRAKE_CMD_EPS = MM.WHEEL_BRAKE_CMD_EPS
BASE_STOP_LIN_VEL = MM.BASE_STOP_LIN_VEL
BASE_STOP_ANG_VEL = MM.BASE_STOP_ANG_VEL
PHYSICS_DT = MM.PHYSICS_DT
RENDERING_DT = MM.RENDERING_DT

# 팔 높이 참고값 (Arm AMR 의 팔이 바구니에 닿는지 확인용)
ARM_BASE_Z_ON_ARM_AMR = MM.STAND.top_z     # 0.68 m


if __name__ == "__main__":
    # python3 assets/robot/tray_amr/tray_config.py → 주요 치수 요약 출력
    L, W, H = BASKET.size
    print(f"받침대 높이 {STAND.height} m → 상판 윗면 z {STAND.top_z:.3f} m (base_link 기준)")
    print(f"무게 센서 두께 {SENSOR.thickness:.3f} m → 바구니 바닥 z {BASKET_BOTTOM_Z:.3f}, 윗면 z {BASKET_TOP_Z:.3f} m")
    print(f"바구니 {L}x{W}x{H} m, 내부 {BASKET.inner[0]:.2f}x{BASKET.inner[1]:.2f}x{BASKET.inner[2]:.2f} = {BASKET.volume_l:.1f} L")
    print(f"영점 질량 {TARE_MASS_KG} kg (바구니 {BASKET.mass} + 측정판 {SENSOR.platter_mass}), 만재 {FULL_THRESHOLD_KG} kg")
    print(f"Arm AMR 팔 베이스 z {ARM_BASE_Z_ON_ARM_AMR:.3f} m vs 바구니 윗면 z {BASKET_TOP_Z:.3f} m")
    print(f"LiDAR 스캔 z {LIDAR_SCAN_Z:.3f} m < 상판 아랫면 z {STAND.top_z - STAND.plate_thickness:.3f} m")

# ---------------------------------------------------------------------------
# 복도 맵(assets/scenes/corridor_env/corridor_env.usd) 스폰 위치 — 엘리베이터 앞 (2026-11-27 GUI 에서 지정, 같은 날 Arm 과 나란히 재지정)
# (x, y, yaw_deg) 월드 좌표. 1차 정책의 '시작 위치'(추후 만재 시 복귀 지점)로도 사용
# ---------------------------------------------------------------------------
SPAWN_ELEVATOR = (-7.5, 3.05, 180.0)     # Arm AMR(mm_config.SPAWN_ELEVATOR) 왼쪽 0.75 m, 같은 방향
