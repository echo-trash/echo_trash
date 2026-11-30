"""Echo Trash 모바일 매니퓰레이터 공통 설정값 (build / test / 제어 모듈이 모두 이 파일만 참조).

- 거리 단위 m, 각도 단위 rad (도 단위 변수는 끝에 _deg).
- 받침대 치수, 센서 위치, 토픽 이름은 여기서만 바꾸고 `build_robot.py`를 다시 실행하면 USD가 재생성됩니다.
- 로봇팔 교체 시 `ARM` (ArmSpec) 하나만 새로 정의하면 됩니다.
- 이 파일은 pxr / isaacsim 을 import 하지 않으므로 일반 python3 로도 읽을 수 있습니다.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# 모든 경로는 이 파일 위치 기준 상대경로 → 팀원 PC 계정명이 달라도 동작
ASSET_DIR = Path(__file__).resolve().parent
THIRD_PARTY_DIR = ASSET_DIR / "third_party"
OUTPUT_USD = ASSET_DIR / "mobile_manipulator.usd"

# ---------------------------------------------------------------------------
# 1. 모바일 베이스 (AgileX Ranger Mini, fiveages-sim/robot_usds 의 USD 그대로 참조)
# ---------------------------------------------------------------------------
BASE_USD_REL = "./third_party/ranger_mini/Ranger Mini.usda"   # mobile_manipulator.usd 기준 상대경로
BASE_VARIANTS = {"Physics": "physx", "ROS": "ros2"}            # 원본 기본값과 동일 (명시만 함)
ROBOT_ROOT_NAME = "mobile_manipulator"                         # defaultPrim 이름 (= Articulation Root)
BASE_LINK = "base_link"

# 실측값 (Isaac Sim 에서 base_link/visuals 메시 정점 분석, README 참조)
DECK_TOP_Z = 0.330             # 차체 상판(데크) 윗면 높이, base_link 원점 기준
DECK_FLAT_X = (-0.29, 0.26)    # 평평한 데크 구간 (앞/뒤 범퍼는 0.346m 로 솟아 있음)
DECK_FLAT_Y = (-0.25, 0.25)
BODY_FRONT_X = 0.356           # 차체 앞 범퍼 끝
WHEEL_RADIUS = 0.09
WHEEL_POSITIONS = {            # 원본 조향 ScriptNode 에 하드코딩된 값과 동일
    "fl": (0.241, 0.185), "rl": (-0.253, 0.185), "rr": (-0.253, -0.185), "fr": (0.241, -0.185),
}
BASE_JOINTS = ["fl_steering_joint", "fl_wheel", "fr_steering_joint", "fr_wheel",
               "rl_steering_joint", "rl_wheel", "rr_steering_joint", "rr_wheel"]

# ---------------------------------------------------------------------------
# 2. 로봇팔 받침대 (arm_mount_link, 기둥 4개 + 상판)
# ---------------------------------------------------------------------------
@dataclass
class StandSpec:
    plate_size_xy: Tuple[float, float] = (0.35, 0.35)   # 상판 가로 x 세로 (m)
    plate_thickness: float = 0.02                       # 상판 두께 (m)
    height: float = 0.35                                # 데크 윗면 → 상판 윗면 높이 (m)
    pillar_section: Tuple[float, float] = (0.03, 0.03)  # 기둥 단면 (m)
    # 받침대 중심의 데크 상 위치: 평평한 데크 구간의 중앙
    center_xy: Tuple[float, float] = (round((DECK_FLAT_X[0] + DECK_FLAT_X[1]) / 2, 4), 0.0)
    plate_density: float = 2700.0          # 알루미늄 판 (kg/m^3)
    pillar_linear_mass: float = 0.85       # 30x30 알루미늄 프로파일 (kg/m)
    pillar_span_xy: Tuple[float, float] = (0.0, 0.0)    # 기둥 바깥 모서리 간격. 0 이면 상판 크기 (상판이 기둥 밖으로 나온 캔틸레버 구조용)
    # 받침대 상판 위 컨트롤러 박스 (11-28): 크기(x, y, z m)·질량이 있으면 박스 + 그 위 팔 장착판 + 팔
    controller_box_size: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    controller_box_mass: float = 0.0
    arm_plate_size_xy: Tuple[float, float] = (0.0, 0.0)  # 박스 위 팔 장착판
    arm_plate_thickness: float = 0.0

    @property
    def has_controller_box(self) -> bool:
        return self.controller_box_mass > 0.0

    @property
    def pillar_height(self) -> float:
        return self.height - self.plate_thickness

    @property
    def pillar_span(self) -> Tuple[float, float]:
        return self.pillar_span_xy if self.pillar_span_xy[0] > 0 else self.plate_size_xy

    @property
    def arm_top_h(self) -> float:
        """데크 윗면 → 팔 바닥이 닿는 면 높이 (박스 있으면 받침대 + 박스 + 장착판)"""
        if self.has_controller_box:
            return self.height + self.controller_box_size[2] + self.arm_plate_thickness
        return self.height

    @property
    def top_z(self) -> float:
        """base_link 기준 팔 바닥이 닿는 면 z (= 로봇팔 base_link 원점 높이)"""
        return DECK_TOP_Z + self.arm_top_h


# 받침대 = Tray AMR 받침대와 같은 구조 (11-28 사용자 결정): 높이 0.12 m, 기둥 간격 0.35 x 0.35 (그 아래 가운데 라이다), 상판 0.66 x 0.46 캔틸레버
#  11-30 사용자 결정 (jhk): 두산 CS-01 컨트롤러 박스(490 x 390 x 252 mm, 13 kg)를 받침대 상판 위에 다시 올리고 그 위 장착판 + 팔 (WORKLOG 27번 구조)
#  → 받침대 0.22 → 0.12 m 로 되돌림. 팔 바닥 z = 0.33 + 0.12 + 0.252 + 0.02 = 0.722 m (main 0.68 m 와 4.2 cm 차이)
#  (11-28 에는 박스 빼고 받침대 0.22 m, 팔 바닥 0.55 m 였음 → junhyuk 데모 버전)
#  11-30 사용자 결정: 박스 높이만 0.252 → 0.15 m (무게 13 kg 그대로) → 팔 바닥 z = 0.33 + 0.12 + 0.15 + 0.02 = 0.62 m
STAND = StandSpec(height=0.12, plate_size_xy=(0.66, 0.46), plate_thickness=0.015, pillar_span_xy=(0.35, 0.35),
                  controller_box_size=(0.49, 0.39, 0.15), controller_box_mass=13.0,
                  arm_plate_size_xy=(0.49, 0.39), arm_plate_thickness=0.02)

# ---------------------------------------------------------------------------
# 3. 로봇팔 사양 (교체 시 이 블록만 새로 작성)
# ---------------------------------------------------------------------------
@dataclass
class ArmSpec:
    name: str
    usd_rel: str                      # mobile_manipulator.usd 기준 상대경로
    prim_name: str                    # /mobile_manipulator/<prim_name> 으로 붙는다
    base_link: str                    # 팔 USD 안의 베이스 링크 이름 (Fixed Joint body1)
    world_fixed_joint: str            # 원본에서 World 에 고정하던 관절 (비활성화 대상)
    arm_joints: List[str]
    urdf: Path                        # Lula IK 용 URDF
    descriptor: Path                  # Lula robot description yaml
    tcp_frame: str                    # IK/FK 기준 프레임 (URDF 링크 이름)
    ee_prim: str                      # ParallelGripper / SingleManipulator 용 end effector prim (팔 prim 기준)
    gripper_joints: List[str]         # 직접 구동하는 그리퍼 관절 (mimic 은 자동 추종)
    gripper_open: List[float]         # rad
    gripper_closed: List[float]       # rad
    use_mimic_joints: bool = True
    tf_links: List[str] = field(default_factory=list)   # TF 로 내보낼 팔 링크 (팔 prim 기준 경로)
    mount_yaw: float = 0.0            # 받침대 위 장착 yaw (rad). 0 = 팔 +X 가 AMR 전방
    usd_prim: str = ""                # 팔 USD 안에서 참조할 prim 경로 (빈 값 = defaultPrim)
    com_fix_vendor: str = ""          # 두산 m1013.usd (COM 좌표계 보정 기준, mobile_manipulator.usd 기준 상대경로). 빈 값 = 보정 안 함
    wrist_camera_parent: str = ""     # 손목 RGB-D(D455) 를 붙일 링크 (팔 prim 기준). 빈 값 = 팔 USD 에 이미 포함
    wrist_camera_pose: tuple = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))   # 부모 링크 기준 (xyz m, rpy deg)
    extra_articulation_roots: List[str] = field(default_factory=list)  # 팔 USD 안의 별도 ArticulationRoot (팔 prim 기준) → 빌드에서 제거해 차체 하나로 묶음
    joint_max_torque_nm: List[float] = field(default_factory=list)
    # 충돌체 자르기: {강체 상대경로: ((x,y,z 최소), (x,y,z 최대))} 강체 좌표. 범위 안 점만 볼록 껍데기 충돌체로, 원본 충돌은 끔 (시각은 그대로)
    collider_crop: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = field(default_factory=dict)
    # 잘라낸 충돌체를 높이(z, 강체 좌표) 구간별 볼록 껍데기 여러 개로 나눔 → 판 + 원통처럼 오목한 모양을 실제대로 (껍데기 하나면 빈 공간이 비탈면으로 막힘)
    collider_slices_z: Dict[str, List[Tuple[float, float]]] = field(default_factory=dict)   # 관절별 최대 토크 (N·m, arm_joints 순서). 비우면 원본 USD 값 유지
    mount_z_offset: float = 0.0       # 팔 base_link 원점 ~ 팔 바닥면 높이 (m). 원점보다 바닥이 아래인 USD 는 그만큼 올려 상판에 얹음
    inline_gripper: bool = False      # True면 WristMount를 tool0 축과 일자(I자) 정면 체결로 정렬


ARM = ArmSpec(
    name="m0609_rg2_d455",
    usd_rel="./third_party/m0609_rg2_d455/m0609_rg2_d455.usd",
    prim_name="m0609_rg2",
    base_link="base_link",
    world_fixed_joint="root_joint",
    arm_joints=["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"],
    urdf=THIRD_PARTY_DIR / "m0609_rg2_d455" / "m0609_rg2_ik.urdf",
    descriptor=THIRD_PARTY_DIR / "m0609_rg2_d455" / "m0609_robot_description.yaml",
    tcp_frame="gripper_center",
    ee_prim="gripper_body",
    gripper_joints=["finger_joint"],
    gripper_open=[0.0],
    gripper_closed=[1.0],
    tf_links=["link_1", "link_2", "link_3", "link_4", "link_5", "link_6",
              "link_6/tool0", "link_6/gripper_center", "gripper_body",
              "angle_bracket/realsense_d455"],
)

# 후보 팔: 두산 M1013 + OnRobot 2FGP20 (팀원 브랜치 feat/part1-m1013-2fgp20 의 조립 씬을 참조, 복사 안 함)
#   에셋 준비: bash isaac_sim/m1013_2fgp20/prepare_assets.sh ~/isaacsim  (vendor/ 는 git 제외)
#   선택: 환경변수 ECHO_ARM=m1013 → 출력 mobile_manipulator_m1013.usd (기본 M0609 빌드·파일은 그대로)
#   Lula IK 설정(URDF/descriptor)은 아직 없음 → 시험은 관절 각도 직접 지정
ARM_M1013 = ArmSpec(
    name="m1013_2fgp20",
    usd_rel="../../../isaac_sim/m1013_2fgp20/m1013_2fgp20.usda",
    prim_name="m1013_2fgp20",
    base_link="M1013/Model/base_link",
    world_fixed_joint="M1013/Model/root_joint",
    arm_joints=["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"],
    urdf=Path(),
    descriptor=Path(),
    tcp_frame="tool0",
    ee_prim="M1013/Tool_2FGP20/Housing",
    gripper_joints=["FingerNegativeSlide", "FingerPositiveSlide"],
    gripper_open=[0.0, 0.0],
    gripper_closed=[0.13, -0.13],     # m, 스트로크 최대 0.13 (README)
    use_mimic_joints=False,
    tf_links=["M1013/Model/link_1", "M1013/Model/link_2", "M1013/Model/link_3", "M1013/Model/link_4",
              "M1013/Model/link_5", "M1013/Model/link_6", "M1013/Model/tool0", "M1013/Tool_2FGP20/Housing"],
)

# 확정 팔 (2026-11-27 팀 결정): 두산 M1013 + OnRobot 2FGP20 'A안'(커스텀 패드 핑거) — Part 4 브랜치 feat/part4-2fgp20-grasp-control
#   Part 4 스냅샷(isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd)의 /World/ArmComparison/M1013_Row2 만 참조 (복사·수정 안 함)
#   스냅샷은 인양 시험 중 자세·COM(두산 원본과 같은 루트 좌표 COM 버그)을 그대로 담고 있음 → build_robot.py 가 영점 자세·링크 COM 으로 보정
#   손목 RGB-D: M0609 에 쓰던 RealSense D455 를 그리퍼 Housing 윗면에 장착 (그리퍼 접근 방향 +X 를 보도록, 10° 아래로)
#   Lula IK/RMPflow 설정(URDF·충돌 구)은 아직 없음
ARM_M1013A = ArmSpec(
    name="m1013_2fgp20_a",
    usd_rel="../../../isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd",
    usd_prim="/World/ArmComparison/M1013_Row2",
    prim_name="m1013_2fgp20",
    base_link="Model/base_link",
    world_fixed_joint="Model/root_joint",
    arm_joints=["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"],
    urdf=Path(),
    descriptor=Path(),
    tcp_frame="tool0",
    ee_prim="Tool_2FGP20/Housing",
    gripper_joints=["FingerNegativeSlide", "FingerPositiveSlide"],
    gripper_open=[0.0, 0.0],
    gripper_closed=[0.13, -0.13],     # m, 슬라이드 한계 (Part 4 시험은 ±0.08 m 에서 20 L 봉투 파지)
    use_mimic_joints=False,
    com_fix_vendor="../../robots/comparison/m1013.usd",
    wrist_camera_parent="Tool_2FGP20/Housing",
    wrist_camera_pose=((0.10, 0.0, 0.115), (0.0, 10.0, 0.0)),
    tf_links=["Model/link_1", "Model/link_2", "Model/link_3", "Model/link_4", "Model/link_5", "Model/link_6",
              "Model/tool0", "Tool_2FGP20/Housing", "Tool_2FGP20/Housing/realsense_d455"],
)
# 후보 팔 (2026-11-28 팀원 시험): 두산 M0609 + OnRobot 2FGP20 곡면 핑거 — 브랜치 feat/part1-robot-comparison-assets
#   팀원 시험 월드(isaac_sim/m0609_force_grasp_world.usda)의 /World/ArmComparison/M0609 만 참조 (복사·수정 안 함)
#   구조는 M1013 A안과 같음 (Model/…, Tool_2FGP20/Housing, Finger*Slide) → 관절·TF 이름 그대로
#   M1013 A안과 다른 점: ① 링크 COM 이 이미 링크 좌표 → COM 보정 불필요 ② 링크·그리퍼가 영점 자세로 저장돼 있음 → 자세 보정 불필요
#   ③ 그리퍼(Tool_2FGP20)에 자체 ArticulationRoot 가 있음 → build_robot.py 가 제거 (extra_articulation_roots)
#   파지 목표 접촉력: M0609 prim 의 echo:targetPadForceN (핑거당 85 N, 팀원 기준 65~85 N) 이 참조로 같이 들어옴
#   선택: ECHO_ARM=m0609c → 출력 mobile_manipulator_m0609c.usd (확정 팔 mobile_manipulator.usd 는 그대로)
ARM_M0609C = ArmSpec(
    name="m0609_2fgp20_curved",
    usd_rel="../../../isaac_sim/m0609_force_grasp_world.usda",
    usd_prim="/World/ArmComparison/M0609",
    prim_name="m0609_2fgp20",
    base_link="Model/base_link",
    world_fixed_joint="Model/root_joint",
    arm_joints=["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"],
    urdf=Path(),
    descriptor=Path(),
    tcp_frame="tool0",
    ee_prim="Tool_2FGP20/Housing",
    gripper_joints=["FingerNegativeSlide", "FingerPositiveSlide"],
    gripper_open=[0.0, 0.0],
    gripper_closed=[0.13, -0.13],     # m, 슬라이드 한계 (실제 파지는 접촉력 제어로 이보다 덜 닫힘)
    use_mimic_joints=False,
    extra_articulation_roots=["Tool_2FGP20"],
    # 두산 매뉴얼 'Allowable Torque' 표 M0609: J1 160, J2 160, J3 90, J4~J6 45 N·m (11-28)
    #  원본 USD 는 joint_1~2 maxForce 9600 N·m → 충돌해도 모터가 밀고 들어가 link_2 가 팔 바닥을 관통 (WORKLOG 26번)
    joint_max_torque_nm=[160.0, 160.0, 90.0, 45.0, 45.0, 45.0],
    # 팔 바닥 메쉬에 뒤로 늘어진 케이블(y −0.10 ~ −0.34 m)이 포함 → 볼록 껍데기가 34 cm 쐐기가 되어 몸통 회전 시 link_2 가 허공에서 걸림 (11-28)
    #  케이블은 실제로 휘는 물체 → 본체(18 x 18 cm, y ≥ −0.097)만 충돌, 케이블·커넥터는 시각만 (사용자 결정 'B안')
    collider_crop={"Model/base_link": ((-0.13, -0.097, -0.06), (0.13, 0.13, 0.07))},
    # M0609 팔 바닥 = 정사각 판(18.2 cm, 모서리 볼트 자리까지 z 0~0.018) + 둥근 목(z 0.013~0.035, 반지름 8.4 → 6.4 cm) + 원통(반지름 6.5 cm, ~0.052)
    #  껍데기 하나로 싸면 원통 꼭대기 ↔ 판 모서리 사이가 비탈면으로 막혀 몸통 회전 시 link_2 가 걸림 (실물은 안 걸림, 11-28 사용자 승인)
    collider_slices_z={"Model/base_link": [(-0.06, 0.0185), (0.018, 0.026), (0.025, 0.036), (0.035, 0.07)]},
    # 0.0452 → 0 (11-28): 원점 아래 4.52 cm 는 본체가 아니라 늘어진 케이블 끝이었음 (본체 바닥 z = 0). 케이블을 충돌에서 뺐으므로
    #  본체 바닥이 상판에 바로 닿게 0. 전엔 팔이 케이블 끝으로 서서 상판 위 4.5 cm 떠 있었음 (팀원 월드도 +0.04525 로 같은 상태)
    mount_z_offset=0.0,
    # 11-30 (jhk): main 과 같이 플랜지 정면 일자 체결 — M0609 tool0 축이 플랜지와 90° 틀어져 있어 그대로 붙이면 그리퍼가 옆으로 누움 (실물은 일자)
    inline_gripper=True,
    wrist_camera_parent="Tool_2FGP20/Housing",
    wrist_camera_pose=((0.10, 0.0, 0.115), (0.0, 10.0, 0.0)),   # M1013 A안과 같은 Housing 기준 (빌드 후 위치 확인 필요)
    tf_links=["Model/link_1", "Model/link_2", "Model/link_3", "Model/link_4", "Model/link_5", "Model/link_6",
              "Model/tool0", "Tool_2FGP20/Housing", "Tool_2FGP20/Housing/realsense_d455"],
)
ARM_M0609 = ARM
ARM_M1013.com_fix_vendor = "../../../isaac_sim/m1013_2fgp20/vendor/m1013.usd"

# 팔 선택 (환경변수 ECHO_ARM): 기본 = 확정 팔 m1013a → mobile_manipulator.usd
#   m0609 (이전 기본, 비교용) → mobile_manipulator_m0609.usd / m1013 (Part1 브랜치 조립, 비교용) → mobile_manipulator_m1013.usd
#   m0609c (M0609 + 2FGP20 곡면 핑거, 11-28 팀원 파지 확인) → mobile_manipulator_m0609c.usd
import os as _os  # noqa: E402
ARM_VARIANT = _os.environ.get("ECHO_ARM", "m0609c")   # 기본 팔 m0609c (2026-11-28 변경: M1013 AMR 전복 → M0609+2FGP20 곡면 핑거)
if ARM_VARIANT == "m1013a":
    ARM = ARM_M1013A
elif ARM_VARIANT == "m1013":
    ARM = ARM_M1013
    OUTPUT_USD = ASSET_DIR / "mobile_manipulator_m1013.usd"
elif ARM_VARIANT == "m0609":
    OUTPUT_USD = ASSET_DIR / "mobile_manipulator_m0609.usd"
elif ARM_VARIANT == "m0609c":
    ARM = ARM_M0609C
    OUTPUT_USD = ASSET_DIR / "mobile_manipulator_m0609c.usd"
else:
    raise ValueError(f"ECHO_ARM={ARM_VARIANT} (m1013a / m0609 / m0609c / m1013)")

# 팔 자세 (deg 로 적고 사용할 때 rad 변환)
ARM_HOME_DEG = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]       # 수업 L7~L9 홈 (TCP 하향)
# 주행용 접힘 자세: test_arm.py --search-fold 의 Lula FK 격자 탐색 결과
#   팔 base 기준 TCP (0.10, 0.01, 0.14)m 하향, 팔꿈치 x=-0.26m / z=0.45m, 모든 링크 프레임이 상판 위 0.12m 이상, 차체 폭 안
ARM_FOLD_DEG = [0.0, -40.0, 130.0, 0.0, 90.0, 0.0]

# ---------------------------------------------------------------------------
# 4. 센서
# ---------------------------------------------------------------------------
# 2D LiDAR (RTX, SLAMTEC RPLIDAR S2E) — 받침대 아래 중앙, base_link 에 부착
LIDAR_CONFIG = "RPLIDAR_S2E"                 # IsaacSensorCreateRtxLidar config 이름
LIDAR_HOUSING_HEIGHT = 0.035                 # 스캔 평면 아래 하우징 높이 (시각용, 충돌 없음)
LIDAR_HOUSING_RADIUS = 0.038
LIDAR_SCAN_Z = DECK_TOP_Z + 0.040            # 스캔 평면 높이 (base_link 기준)
# 기둥까지 최대 거리 ≈ 0.247m → 자기 기둥 반사를 LaserScan 에서 빼기 위해 near range 를 그보다 크게
LIDAR_MIN_RANGE_M = 0.26
# Arm AMR 라이다: 받침대(Tray 와 같은 구조) 아래 가운데 — 기둥 사이로 360° (11-28 앞 범퍼 이동안은 받침대 유지로 취소)
#  Tray AMR 은 tray_config 가 LIDAR_SCAN_Z / LIDAR_MIN_RANGE_M 를 직접 참조
ARM_LIDAR_XY = STAND.center_xy
ARM_LIDAR_SCAN_Z = LIDAR_SCAN_Z              # 0.37 m (받침대 상판 아래면 0.435 m 보다 아래)
ARM_LIDAR_MIN_RANGE_M = LIDAR_MIN_RANGE_M    # 기둥 반사 제거 (기둥 간격 0.35 x 0.35 그대로)
LIDAR_MAX_RANGE_M = 30.0                     # S2E 사양 최대 거리
LIDAR_SCAN_RATE_HZ = 10.0                    # S2E 회전 주기 (config scanRateBaseHz)
LIDAR_SCAN_BINS = 3200                       # 1회전 빔 수 = 32000 points/s ÷ 10 Hz (각 분해능 0.1125°)

# 전방 주행용 RGB-D 카메라 (D455 와 비슷한 화각)
# base_link 기준. 범퍼 앞면(0.356m)보다 앞 + LiDAR 스캔 평면(0.37m)보다 충분히 아래 (하우징이 빔을 가리지 않게)
FRONT_CAM_XYZ = (BODY_FRONT_X + 0.029, 0.0, 0.30)
FRONT_CAM_PITCH_DEG = 30.0                         # 아래로 숙인 각도
FRONT_CAM_RESOLUTION = (640, 360)
FRONT_CAM_HFOV_DEG = 87.0
FRONT_CAM_CLIP = (0.1, 10.0)
FRONT_CAM_HORIZONTAL_APERTURE_MM = 20.955

# ---------------------------------------------------------------------------
# 5. ROS 2 이름 — docs/04_ICD_TEMPLATE.md (2대 분리형: Arm AMR = /arm_robot, Tray AMR = /tray_robot) 기준
#    주행 토픽은 로봇 네임스페이스, 탐색 카메라는 ICD 대로 전역 /camera/...,
#    TF 는 두 로봇이 겹치지 않게 odom/base_link 에 'arm_robot/' 접두어 (arm_base_link 는 ICD 대로 접두어 없음)
# ---------------------------------------------------------------------------
ROS_NAMESPACE = "arm_robot"
TF_PREFIX = f"{ROS_NAMESPACE}/"
TOPIC_CMD_VEL = "cmd_vel"           # → /arm_robot/cmd_vel
TOPIC_ODOM = "odom"                 # → /arm_robot/odom
TOPIC_SCAN = "scan"                 # → /arm_robot/scan
TOPIC_SCAN_POINTS = "scan_points"   # → /arm_robot/scan_points (LiDAR 프레임별 원시 점군, scan 조립 입력)
TOPIC_JOINT_STATES = "joint_states"  # → /arm_robot/joint_states (ICD 미기재, 네임스페이스만 맞춤)
FRONT_CAM_NS = "camera"             # → /camera/... (ICD: 네임스페이스 없음)
TOPIC_CAM_RGB = "rgb/image_raw"
TOPIC_CAM_DEPTH = "depth/image_rect_raw"
TOPIC_CAM_POINTS = "depth/points"   # ICD 미기재 (Part 3 필요 시 ICD 추가 요청)
TOPIC_CAM_INFO = "camera_info"
TOPIC_CLOCK = "/clock"
PUBLISH_CLOCK = True                # 씬에 로봇이 여러 대면 한 대만 True 로
PUBLISH_WORLD_TO_ODOM = False       # 원본 그래프의 world→odom TF. Nav2(map→odom)와 충돌하므로 끔

# USD prim 이름 (씬 트리 안의 이름)
PRIM_LIDAR = "lidar_link"
PRIM_FRONT_CAM = "camera_link"
PRIM_FRONT_CAM_OPTICAL = "camera_color_optical_frame"

# ROS TF 프레임 이름 (prim 이름과 다르면 isaac:nameOverride 로 바꿔 발행)
FRAME_ODOM = f"{TF_PREFIX}odom"
FRAME_BASE = f"{TF_PREFIX}base_link"
FRAME_LIDAR = f"{TF_PREFIX}lidar_link"   # Tray AMR 의 lidar_link 와 충돌 방지 (ICD 미기재)
FRAME_FRONT_CAM = "camera_link"
FRAME_FRONT_CAM_OPTICAL = "camera_color_optical_frame"
FRAME_ARM_MOUNT = "arm_mount_link"   # prim 이름과 동일
FRAME_ARM_BASE = "arm_base_link"    # ICD: 파지 목표 좌표 기준 프레임 (prim 이름과 동일)

# ---------------------------------------------------------------------------
# 6. 제어 / 안전 임계값
# ---------------------------------------------------------------------------
BASE_STOP_LIN_VEL = 0.01      # m/s 이하
BASE_STOP_ANG_VEL = 0.02      # rad/s 이하
BASE_STOP_HOLD_S = 0.5        # 이 시간 동안 계속 정지해야 팔 동작 허용
# 히스테리시스: 한 번 정지 판정 후에는 cmd_vel 입력 또는 아래 속도 초과 시에만 '주행 중'으로 전환
# (팔이 움직일 때의 반작용으로 차체가 수 mm/s 흔들리는 것은 주행으로 보지 않음)
BASE_MOVE_LIN_VEL = 0.05      # m/s 초과
BASE_MOVE_ANG_VEL = 0.10      # rad/s 초과
BASE_SPEED_FILTER_TAU = 0.25  # s, 차체 속도 저역통과 시정수

# cmd_vel 타임아웃 (cmd_watchdog_script.py): Isaac 수신 노드는 마지막 명령을 계속 유지 → 발행이 끊기면 계속 달림
CMD_VEL_TIMEOUT_ENABLED = True
CMD_VEL_TIMEOUT_S = 0.5            # 마지막 메시지 후 이 시간이 지나면 속도 0 (Nav2 controller 주기 20 Hz 보다 충분히 김)

# 정지 브레이크 (wheel_brake_script.py): 원본 바퀴 Drive 는 위치를 붙잡지 않아 정지 중 0.3~1 mm/s 로 굴러감
WHEEL_BRAKE_ENABLED = True
WHEEL_BRAKE_HOLD_S = 0.5           # cmd_vel 이 0 으로 이만큼 유지되면 브레이크
WHEEL_BRAKE_STIFFNESS = 1.0e8      # 물리 텐서 API 단위(1/rad). 바퀴 댐핑 5.73e6 기준 위치 복원 시정수 약 0.06 s
WHEEL_BRAKE_CMD_EPS = 1.0e-3       # m/s, rad/s 이하 명령은 '정지'로 간주

# 조향 각도 접기 (steer_fold_script.py): 원본 조향 명령이 ±180° 경계에서 뒤집혀 바퀴가 한 바퀴씩 도는 문제 방지 (WORKLOG 19번)
STEER_FOLD_ENABLED = True
# 자기 충돌 (11-28): 꺼져 있으면 팔이 차체·받침대·라이다를 그냥 관통함 → 켜되, 영점 자세에서 이미 붙어 있는/겹친 강체 쌍만 제외
#  (Ranger 바퀴 충돌체가 차체 박스와 겹쳐 있어 그냥 켜면 폭주 → 그 쌍은 FilteredPairsAPI 로 제외)
SELF_COLLISION_ENABLED = True
SELF_COLLISION_FILTER_GAP = 0.01   # m, 충돌체 AABB 끼리 이 거리 안이면 '원래 붙어 있는 쌍'으로 보고 충돌 제외
SOLVER_VELOCITY_ITERATIONS = 8     # PhysX Articulation 속도 반복 횟수 (접촉 안정성 보강, main)

# 전체 차체·마운트·센서 물리 콜라이더 (main changro_world 검증 사양)
CHASSIS_FULL_COLLIDER_ENABLED = True
CHASSIS_FULL_COLLIDER_CENTER = (-0.019, 0.0, 0.226)     # 차체는 main 과 같음
CHASSIS_FULL_COLLIDER_SIZE = (0.752, 0.502, 0.240)
# 받침대 기둥 안쪽을 채우는 충돌체: main 은 0.68 m 받침대 고정값(0.35 x 0.35 x 0.33) → 우리 받침대(기둥 간격·높이)에서 계산 (11-30)
#  상판 아래 기둥 구간만 (상판·컨트롤러 박스·장착판은 각자 충돌체가 있음). mount 프레임 = 데크 윗면 기준
MOUNT_CORE_COLLIDER_ENABLED = True
MOUNT_CORE_COLLIDER_CENTER = (0.0, 0.0, round(STAND.pillar_height / 2, 4))
MOUNT_CORE_COLLIDER_SIZE = (STAND.pillar_span[0], STAND.pillar_span[1], round(STAND.pillar_height, 4))
SENSOR_HOUSING_COLLISION_ENABLED = True
COLLIDER_CONTACT_OFFSET = 0.008
COLLIDER_REST_OFFSET = 0.0
# 팔 바닥은 main 의 원통 충돌체 대신 ARM_M0609C.collider_crop + collider_slices_z (WORKLOG 28번) 사용
ARM_JOINT_TOL = 0.0175        # rad (≈1도) 관절 목표 도달 판정
# 관절공간 보간 최대 속도/가속도 (관절별 지정 가능)
ARM_MAX_JOINT_SPEED = [0.8, 0.8, 0.8, 0.8, 0.8, 0.8]   # rad/s
ARM_MAX_JOINT_ACC = [1.5, 1.5, 1.5, 1.5, 1.5, 1.5]     # rad/s^2 (계단 입력은 반작용으로 차체를 민다)
# 런타임 드라이브 게인 override (USD 원본 값은 그대로 두고 Python 팔 제어 시작 시에만 적용, {} 이면 원본 사용)
#  joint_1 원본: stiffness 25,316,552 /deg (kp≈1.45e9 Nm/rad), damping 1 /deg (kd≈57) → 감쇠비 ≈0.0003
#  이동 base 위에서는 토크가 maxForce(163Nm)에 포화·진동하며 차체를 1~2cm 밀어냄 (test_arm 실측, README 참조)
#  아래 값: 팔 j1 관성 ≈1.3 kg·m^2 기준 감쇠비 ≈1.1 → 측면 뻗기 밀림 22.8mm → 3.7mm
ARM_GAIN_OVERRIDES = {"joint_1": (1.0e5, 800.0)}       # 관절명: (kp Nm/rad, kd Nm·s/rad)
IK_MAX_JUMP = 1.05            # rad, 현재 자세와 너무 먼 IK 해 거부

PHYSICS_DT = 1.0 / 120.0
RENDERING_DT = 1.0 / 60.0

# ---------------------------------------------------------------------------
# 복도 맵(assets/scenes/corridor_env/corridor_env.usd) 시나리오 시작 위치 — 엘리베이터 앞 (2026-11-27 GUI 에서 지정)
# (x, y, yaw_deg) 월드 좌표. Tray AMR 은 tray_config.SPAWN_ELEVATOR (이 로봇 왼쪽 0.75 m)
# ---------------------------------------------------------------------------
SPAWN_ELEVATOR = (-7.5, 2.3, 180.0)
