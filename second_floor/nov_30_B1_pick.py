"""[Echo Trash] 11/30 B1 하차 → 초록 큰 쓰레기통 앞 정차 → 로봇팔이 tray 봉투 2개를 실제 파지해 쓰레기통에 투입.

시나리오 (윗층에서 수거한 봉투 2개를 tray 바구니에 싣고 B1 에 도착한 상태):
  1. 엘리베이터 카 + 두 로봇을 B1 에 배치, 봉투 2개(10L/20L)는 초록 tray 바구니 안에 재배치
  2. B1 큰 쓰레기통 3개 좌표를 USD 에서 읽고, 그중 초록색 쓰레기통을 목표로 선택
  3. 문이 열리면 arm_amr(앞) 과 tray_amr(뒤) 가 '동시에' 엘리베이터에서 -y 로 나와, 각자 차선(y)에서 꺾어 +x 로 주행
     (엘리베이터 앞 세로 구간에서는 tray 가 arm 뒤 1.4 m 간격 유지, arm 이 꺾으면 0.9 m 까지 좁혀 자기 차선 진입)
  4. 최종 정차 좌표 (ARM_FINAL / TRAY_FINAL, 위에서 본 모습, +y 위쪽 = 엘리베이터 쪽):

        [tray_amr]  (-3.855, 2.780) yaw 90°
        [arm_amr ]  (-3.785, 1.850) yaw 90°   [초록 쓰레기통 x -3.375 ~ -2.525]

     - 로봇팔 베이스가 차체 중앙에 있어서, 이 배치면 팔이 tray 바구니와 쓰레기통 양쪽에 닿는다.
     - 도착 후 팔 작업 동안 두 차체를 이 좌표에 계속 붙잡아 둔다.
  5. 로봇팔(M0609 + 2FG-P20) 이 봉투마다 '실제 마찰 파지' 로 옮긴다 (봉투-팔 충돌 켜짐, 붙이기 없음):
       봉투 위 접근 → 직선 하강(그리퍼가 닿는 가장 깊은 곳까지) → 손가락(85 N)으로 몸통을 움켜쥠 → 쥐었는지 확인
       → 3 cm 시험 들기(따라오는지 확인) → 바구니 테두리 위로 직선 상승(유지 확인) → 같은 높이로 원호 회전
       → 정해진 투입 위치(쓰레기통 앞벽 안쪽 위)로 이동하다가, 봉투가 쓰레기통 범위에 들어오는 즉시 손가락을 열어 떨어뜨림
       → 원위치

  파지 설계 (실측 기반):
   - 봉투 충돌 모양은 위가 좁은 원뿔형 → 위쪽(목)을 쥐면 들 때 손가락이 좁은 쪽으로 미끄러져 빠진다.
     → 손끝을 그리퍼가 닿는 최대 깊이(꼭대기에서 약 18 cm, 하우징이 봉투에 닿기 직전)까지 넣어 몸통을 감싸 쥔다.
       내려가다 막히면 막힌 높이에서 다시 계획해 그 자리에서 잡는다.
   - 봉투에 LDPE 비닐 마찰 재질(정지 0.9 / 운동 0.8) 적용 + 실리콘 패드(0.85) + 손가락 쥐는 힘 85 N.
   - 손가락은 바구니 '긴 방향'(옆 봉투 방향)으로 여닫고, 벌리는 폭은 '봉투 폭 + 여유' 를
     양옆 바구니 벽·옆 봉투까지 실제 남는 거리로 제한 → 초록 바구니·옆 봉투 충돌 방지.
   - 어깨(z≈-2.57)가 바구니 테두리(z≈-2.46)보다 낮아, 봉투를 테두리 위로 빼려면 그리퍼를 기울여야 한다.
     → 모든 이동을 2 cm 간격 직선/원호 웨이포인트로 IK 를 풀고, 그리퍼 기울기는 필요한 만큼만 조금씩 바꾼다.
   - 실패 시: 손가락을 열고 빠진 뒤 2 cm 얕게 재시도 (최대 2회), 그래도 실패면 그 봉투는 건너뛰고 로그로 알림.
   - 팔 작업 중에는 두 차체를 정렬 위치에 계속 붙잡아 둔다 (팔 반동으로 차체가 밀리는 것 방지).
   - 남은 봉투가 어깨에서 0.85 m 보다 멀면 tray_amr 을 제자리 180° 회전해 먼 쪽을 팔 쪽으로 가져온 뒤 집는다.

실행 방법:
  - START_MODE = "elevator" : 엘리베이터 안에서 시작 → 주행 → 정렬 → 투입 (전체)
  - START_MODE = "here"     : 로봇을 최종 정차 좌표(ARM_FINAL / TRAY_FINAL)에 두고 로봇팔 투입만 실행
                              (매번 Stop → 같은 위치로 리셋 → Play 이므로 몇 번을 돌려도 시작 위치가 같다)
  - VS Code: 이 파일을 연 상태에서 Ctrl+Shift+B  (작업: "Isaac Sim: 현재 파일 원격 실행")
  - 터미널 : python3 scripts/isaac_remote_run.py second_floor/nov_30_B1_pick.py --host <Isaac Sim PC 유선 IP>
  - 진행 로그는 Isaac Sim 콘솔의 [Nov30] (상태: builtins.nov30_ctrl.state / builtins.nov30_ctrl.arm_seq.log)
"""

import asyncio
import builtins
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull

# ============================================================
# 설정 상수 (단위: m, rad, s — 도 단위 변수는 _deg)
# ============================================================
START_MODE = "elevator"     # "elevator" | "here" | "as_is"

ELEV_ROOT = "/World/Corridor_All/ElevatorSystem"
BIN_ROOT = "/World/Corridor_All/TrashCollectionFloor"
B1_FLOOR_Z = -3.300
ELEV_X_CENTER = -5.967
ELEV_OPEN_SLIDE = 0.435
DOOR_SPEED_MPS = 0.40
DOOR_OPEN_OK = ELEV_OPEN_SLIDE - 0.03

ARM_PATH = "/World/arm_amr"
TRAY_PATH = "/World/tray_amr"
BASKET_PATH = f"{TRAY_PATH}/trash_basket"
BAG_ROOT = "/World/TrayBags"
BAG_NAMES = ("bag_10L", "bag_20L")
OLD_GRASP_JOINT_ROOT = "/World/Nov30Grasp"           # 이전 버전(붙이기 방식)이 남긴 조인트 — 리셋 때 제거

# 로봇팔 (M0609 + 2FG-P20) — USD 관절 정의에서 FK 를 직접 계산 (실측 검증: 링크 위치 오차 0.1 mm 이하)
ARM_MODEL = f"{ARM_PATH}/m0609_2fgp20/Model"
ARM_TOOL = f"{ARM_PATH}/m0609_2fgp20/Tool_2FGP20"
ARM_JOINTS = ("base_link/joint_1", "link_1/joint_2", "link_2/joint_3",
              "link_3/joint_4", "link_4/joint_5", "link_5/joint_6")
ARM_JOINT_LIMIT_DEG = (360.0, 360.0, 150.0, 360.0, 360.0, 360.0)
TCP_OFFSET = (0.0, 0.0, 0.3445)        # link_6 기준 손가락 끝(RoundTip 캡슐) 중심 = 파지점
FINGER_JOINTS = ("FingerNegativeSlide", "FingerPositiveSlide")
FINGER_LINKS = ("FingerNegative", "FingerPositive")
FINGER_OPEN_GAP = 0.350                # 드라이브 0 일 때 손끝 안쪽 간격 (실측: 0.184 - r 0.009 = 0.175 x 2)
FINGER_MAX_STROKE = 0.13               # 손가락 1개 최대 이동 → 최소 손끝 간격 0.09 m
OLD_FILTER_LINKS = (f"{ARM_MODEL}/link_4", f"{ARM_MODEL}/link_5", f"{ARM_MODEL}/link_6",
                    f"{ARM_TOOL}/Housing", f"{ARM_TOOL}/FingerNegative", f"{ARM_TOOL}/FingerPositive")

# 엘리베이터 안 시작 배치 (x, y, yaw_deg)
ARM_IN_CAR = (ELEV_X_CENTER, 4.56, 180.0)
TRAY_IN_CAR = (ELEV_X_CENTER, 5.30, 180.0)

BINS_DEFAULT = {
    "Bin_General": ((-3.375, 1.425), (-2.525, 2.275)),
    "Bin_Recycle": ((-3.375, 0.275), (-2.525, 1.125)),
    "Bin_Extra": ((-3.375, -0.875), (-2.525, -0.025)),
}
FALLBACK_TARGET_BIN = "Bin_General"
TARGET_COLOR_KEYWORD = "green"

# 최종 정차 좌표 (B1 초록 쓰레기통 앞, 실측 배치) — (x, y, yaw_deg)
#   arm_amr 은 쓰레기통 앞, tray_amr 은 그 북쪽(+y, 엘리베이터 쪽)에 나란히 → 팔이 tray 와 쓰레기통 양쪽에 닿는 배치
ARM_FINAL = (-3.785, 1.850, 90.0)
TRAY_FINAL = (-3.855, 2.780, 90.0)
LINEUP_YAW_DEG = 90.0

# convoy 주행
GAP_TRAVEL = 1.40           # 엘리베이터 앞 세로 구간에서 tray 가 arm 뒤에 두는 간격 (y 방향)
LANE_MIN_SEP = 0.90         # arm 이 꺾은 뒤 tray 가 자기 차선(y)으로 들어올 때 arm 과의 최소 y 간격
COLUMN_CLEAR_X = 0.60       # arm 이 엘리베이터 앞 세로 구간에서 x 로 이만큼 벗어나면 tray 제약 해제
ROT_START = 0.30
ROT_END = 1.10
LEAD_V = 0.35
CARROT_MAX = 0.30
DRIVE_V = 0.45
DRIVE_W = 0.70
K_POS = 1.6
K_YAW = 1.6
POS_TOL = 0.03
YAW_TOL = 0.03
CONVOY_TIMEOUT = 60.0
HOLD_K = 1.0                # 팔 작업 중 차체 위치 유지 게인
HOLD_V = 0.10
HOLD_W = 0.30
HOLD_DEADBAND = 0.005

# 먼 봉투 처리: 다음 봉투가 팔 어깨에서 이보다 멀면 tray_amr 을 제자리 180° 회전 → 먼 쪽이 팔 쪽으로 옴
FAR_BAG_DIST = 0.85
TRAY_TURN_W = 0.30          # 회전 속도 (rad/s) — 바구니 안 봉투가 쏠리지 않게 천천히
TRAY_TURN_TOL_DEG = 1.0
TRAY_TURN_SETTLE = 1.0      # 목표 방향 도달 후 안정 대기 (s)

# 봉투 물리 재질 (LDPE 비닐 ↔ 실리콘 패드, 팀 기존 파지 코드와 같은 수준의 마찰)
#  재질이 없으면 PhysX 기본 마찰 0.5 가 적용돼 5 kg 봉투가 쉽게 미끄러진다
BAG_MAT_PATH = "/World/Nov30PhysMat/BagLDPE"
BAG_STATIC_FRICTION = 0.9
BAG_DYNAMIC_FRICTION = 0.8

# 파지 (트레이 안 봉투는 '정확하게')
#  봉투 충돌 모양은 위가 좁은 원뿔형 → 위쪽을 쥐면 들 때 손가락이 좁은 쪽으로 미끄러져 빠진다.
#  → 그리퍼가 닿을 수 있는 가장 깊은 곳까지 손끝을 넣어, 손가락 패드(손끝 위로 약 15 cm)로 몸통을 감싸 쥔다.
#    깊이 한계: 손끝 → 그리퍼 하우징 아랫면이 0.21 m 라, 더 깊이 넣으면 하우징이 봉투 꼭대기를 누른다.
FINGER_REACH = 0.21         # 손끝 → 하우징 아랫면 거리 (실측: link_6 기준 0.3445 - 0.134)
HOUSING_CLEAR = 0.03        # 하우징 ↔ 봉투 꼭대기 여유 → 손끝 깊이 = 꼭대기에서 0.18 m
TIP_FLOOR_CLEAR = 0.03      # 손끝 ↔ 바구니 바닥 최소 여유
REACH_TOL = 0.01            # 하강 후 실제 손끝이 목표보다 이만큼 이상 높으면 '막힘' → 막힌 높이에서 다시 계획
RETRY_SHALLOWER = 0.02      # 파지 실패 재시도 때 손끝을 이만큼 덜 깊게
GRIP_FORCE = 85.0           # 손가락 1개 최대 쥐는 힘 (N) — 손가락 드라이브 maxForce
MAX_RETRY = 2
PRE_OPEN_MARGIN = 0.035     # 하강 시 손끝 간격 = 봉투 폭 + 여유 (벽·옆 봉투 여유가 부족하면 자동으로 줄임)
PRE_OPEN_MIN_MARGIN = 0.012
FINGER_THICK = 0.04         # 손끝 안쪽면 → 손가락 바깥면 두께 (손끝 아래쪽 실측 기준 여유 포함)
SQUEEZE = 0.06              # 닫을 때 목표 간격 = 봉투 폭 - SQUEEZE (강성 12000 N/m x 3 cm ≫ 85 N → 항상 GRIP_FORCE 로 쥠)
APPROACH_UP = 0.12          # 접근 시 손끝 높이 = max(봉투 꼭대기, 바구니 테두리) + 이 값
CONTACT_MIN = 0.012         # (실제 간격 - 명령 간격) 이 이보다 크면 봉투에 막혀 쥔 것으로 판정
CHECK_LIFT = 0.03           # 시험 들기 높이
CHECK_RISE_RATIO = 0.7      # 시험 들기 때 봉투가 '손끝 실제 상승량' 의 이 비율 이상 따라 올라와야 성공
HOLD_DIST_MAX = 0.12        # 운반 중 '손끝 ↔ 봉투 목' 거리가 이보다 크면 놓친 것
LIFT_CLEAR = 0.05           # 들기: 봉투 바닥 ↔ 바구니 테두리 여유

# 투입 (쓰레기통 좌표를 알고 있으므로 정해진 위치로 가서 바로 놓는다)
DROP_WALL_MARGIN = 0.06     # 투입점: 쓰레기통 앞벽(로봇 쪽) 안쪽면 + 봉투 반폭 + 이 값
DROP_ZONE_MARGIN = 0.05     # 운반 중 봉투 중심이 '쓰레기통 안쪽 - 이 여유' 범위에 들어오면 그 자리에서 바로 놓음

# 경로/속도
PATH_STEP = 0.02            # 직선 경로 웨이포인트 간격
ARC_STEP_DEG = 5.0          # 원호 회전 웨이포인트 간격
SPEED_FREE = 0.12           # 빈 손 직선 이동 속도 (m/s)
SPEED_LOADED = 0.06         # 봉투를 쥐고 들어 올리는 속도 (흔들림 최소화)
SPEED_ARC = 0.10            # 봉투를 쥐고 원호 회전 속도
JOINT_MOVE_TIME = 3.0       # 관절 공간 큰 이동 시간
GRIP_TIME = 1.5
SETTLE_TIME = 0.8
RELEASE_WAIT = 2.0

# IK
TILT_STEP_DEG = 5.0         # 그리퍼 기울기 탐색 간격 (0 = 수직 아래, 90 = 바깥쪽 수평)
TILT_BACKOFF_DEG = 10.0     # 다음 점에서 기울기를 이만큼 줄여 보는 것부터 시작 (부드러운 변화)
COLL_MARGIN = 0.01          # 그리퍼 ↔ 바구니 벽/바닥·다른 봉투 최소 간격 (충돌 검사)
IK_POS_TOL = 0.004
IK_ROT_TOL = math.radians(3.0)

SUB_KEYS = ("_echo_elev_demo_sub", "_echo_elevator_sub", "_echo_elev_exit_sub", "_b1_pickout_sub", "_nov30_b1_sub")


# ============================================================
# 공용 유틸
# ============================================================
def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _bbox(stage: Usd.Stage, path: str) -> Gf.Range3d:
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    return bc.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()


def _world_np(stage: Usd.Stage, path: str) -> np.ndarray:
    """프림 월드 변환 (4x4, 열벡터 규약 — Gf 는 행벡터라 전치)."""
    m = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    return np.array(m).T


def _rot_z(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def _rotvec(R: np.ndarray) -> np.ndarray:
    cos_a = max(-1.0, min(1.0, (np.trace(R) - 1.0) * 0.5))
    a = math.acos(cos_a)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-6:
        return 0.5 * v
    if a > math.pi - 1e-4:
        return a * np.sqrt(np.maximum((np.diag(R) + 1.0) * 0.5, 0.0))
    return a / (2.0 * math.sin(a)) * v


def _horiz(v) -> np.ndarray:
    h = np.array([v[0], v[1], 0.0])
    return h / max(np.linalg.norm(h), 1e-9)


# ============================================================
# 로봇팔 기구학
# ============================================================
class ArmKinematics:
    """USD 관절 프레임 기반 FK + 감쇠 최소자승 IK.
    그리퍼 자세는 '기울기(tilt)' 하나로 표현: 공구축 = 수직 아래에서 '어깨→목표 수평 방향(바깥쪽)'으로 tilt 만큼 기울임,
    손가락 여닫는 축 = 그 수평 방향에 직각인 수평축 (→ 기울여도 두 손끝 높이가 같아 대칭 파지)."""

    def __init__(self, stage: Usd.Stage):
        self.stage = stage
        self.M0 = []
        for name in ARM_JOINTS:
            j = UsdPhysics.Joint(stage.GetPrimAtPath(f"{ARM_MODEL}/{name}"))
            M = np.eye(4)
            M[:3, :3] = np.array(Gf.Matrix3d(Gf.Rotation(Gf.Quatd(j.GetLocalRot0Attr().Get())))).T
            M[:3, 3] = np.array(j.GetLocalPos0Attr().Get())
            self.M0.append(M)
        self.T_tcp = np.eye(4)
        self.T_tcp[:3, 3] = TCP_OFFSET
        self.lim = np.radians(ARM_JOINT_LIMIT_DEG)
        self.T_base = self.base()
        self.sh = self.shoulder()

    def base(self) -> np.ndarray:
        return _world_np(self.stage, f"{ARM_MODEL}/base_link")

    def shoulder(self) -> np.ndarray:
        return (self.T_base @ self.M0[0])[:3, 3]

    def fk(self, q: np.ndarray) -> np.ndarray:
        T = self.T_base.copy()
        for M, qi in zip(self.M0, q):
            T = T @ M @ _rot_z(qi)
        return T @ self.T_tcp

    def tool_R(self, p: np.ndarray, tilt: float) -> np.ndarray:
        h = _horiz(p - self.sh)
        z = math.cos(tilt) * np.array([0.0, 0.0, -1.0]) + math.sin(tilt) * h   # 공구축(손가락 방향)
        y = np.array([-h[1], h[0], 0.0])                                         # 손가락 여닫는 축
        x = np.cross(y, z)
        return np.column_stack([x, y, z])

    def _ik(self, p_goal, R_goal, seed, iters=120):
        q = np.array(seed, dtype=float)
        Wt = np.diag([1, 1, 1, 0.4, 0.4, 0.4])
        for _ in range(iters):
            T = self.fk(q)
            e = np.concatenate([p_goal - T[:3, 3], _rotvec(R_goal @ T[:3, :3].T)])
            if np.linalg.norm(e[:3]) < IK_POS_TOL and np.linalg.norm(e[3:]) < IK_ROT_TOL:
                return q, True
            J = np.zeros((6, 6))
            for i in range(6):
                dq = np.zeros(6)
                dq[i] = 1e-4
                T2 = self.fk(q + dq)
                J[:3, i] = (T2[:3, 3] - T[:3, 3]) / 1e-4
                J[3:, i] = _rotvec(T2[:3, :3] @ T[:3, :3].T) / 1e-4
            Jw, ew = Wt @ J, Wt @ e
            step = Jw.T @ np.linalg.solve(Jw @ Jw.T + 0.02 ** 2 * np.eye(6), ew)
            n = np.linalg.norm(step)
            if n > 0.2:
                step *= 0.2 / n
            q = np.clip(q + step, -self.lim, self.lim)
        T = self.fk(q)
        ok = (np.linalg.norm(p_goal - T[:3, 3]) < IK_POS_TOL * 2
              and np.linalg.norm(_rotvec(R_goal @ T[:3, :3].T)) < IK_ROT_TOL * 2)
        return q, ok

    def fk_link6(self, q: np.ndarray) -> np.ndarray:
        T = self.T_base.copy()
        for M, qi in zip(self.M0, q):
            T = T @ M @ _rot_z(qi)
        return T

    def solve_point(self, p, seed, tilt_start_deg: float, max_jump_deg: Optional[float] = 60.0,
                    collide=None) -> Optional[Tuple[np.ndarray, float]]:
        """tilt_start 부터 기울기를 늘려 가며(그다음 줄여 가며) 처음 풀리고 '충돌 없는' 해.
        max_jump_deg: 연속 경로에서는 관절이 seed 에서 크게 튀는 해(자세 뒤집힘)를 버림. None 이면 제한 없음.
        collide(q) → True 면 그리퍼가 바구니 벽/바닥·다른 봉투와 겹치는 해라 버림."""
        p = np.asarray(p, float)
        t0 = min(90.0, max(0.0, tilt_start_deg))
        order = list(np.arange(t0, 90.0 + 1e-6, TILT_STEP_DEG)) + list(np.arange(t0 - TILT_STEP_DEG, -1e-6, -TILT_STEP_DEG))
        for t in order:
            q, ok = self._ik(p, self.tool_R(p, math.radians(t)), seed, iters=120 if max_jump_deg else 300)
            if not ok or (max_jump_deg is not None and np.max(np.abs(q - seed)) >= math.radians(max_jump_deg)):
                continue
            if collide is not None and collide(q):
                continue
            return q, float(t)
        return None

    def solve_path(self, pts: List[np.ndarray], seed, tilt0_deg: float, label: str, collide=None):
        """웨이포인트 목록을 차례로 IK (이전 해를 seed 로, 기울기는 조금씩만 변화, 충돌 해 제외)."""
        qs, tilts, q, t = [], [], np.array(seed, float), tilt0_deg
        for i, p in enumerate(pts):
            r = self.solve_point(p, q, t - TILT_BACKOFF_DEG, collide=collide)
            if r is None:
                print(f"[Nov30][IK] {label}: {i}/{len(pts)} 번째 점 {np.round(p, 3).tolist()} 도달 불가")
                return None
            q, t = r
            qs.append(q)
            tilts.append(t)
        print(f"[Nov30][IK] {label}: {len(pts)}점, 기울기 {tilts[0]:.0f}°→{tilts[-1]:.0f}° "
              f"(최대 {max(tilts):.0f}°)")
        return qs, tilts


class TrayCollision:
    """트레이(초록 바구니) 안 작업용 간단 충돌 모델.
    그리퍼(하우징 + 두 손가락)에서 점을 뽑아, 바구니 벽·바닥 상자 / 다른 봉투 / 집는 봉투(하우징만) 와 겹치는지 검사.
    (손가락은 집는 봉투를 감싸야 하므로 집는 봉투와의 검사는 하우징 점만)"""

    def __init__(self, task: "Nov30B1Task", kin: ArmKinematics, name: str):
        self.kin = kin
        g = f"{BASKET_PATH}/geometry/"
        self.boxes = []
        for w in ("wall_front", "wall_back", "wall_left", "wall_right", "bottom"):
            r = _bbox(task.stage, g + w)
            self.boxes.append((np.array(r.GetMin()) - COLL_MARGIN, np.array(r.GetMax()) + COLL_MARGIN))
        self.others, self.own = [], None
        for n in BAG_NAMES:
            h = task.bag_hull(n)
            if h is None:
                continue
            eq = ConvexHull(h["pts"]).equations
            if n == name:
                self.own = eq
            else:
                self.others.append(eq)

    @staticmethod
    def _local_pts(gap: float):
        housing = [(sx * 0.05, sy * 0.20, z) for sx in (-1, 1) for sy in (-1, 0, 1) for z in (0.0, 0.067, 0.134)]
        fingers = [(x, sy * (gap * 0.5 + 0.02), z) for sy in (-1, 1) for x in (-0.07, 0.0, 0.07)
                   for z in np.linspace(0.14, TCP_OFFSET[2], 6)]
        return np.array(housing, float), np.array(fingers, float)

    def __call__(self, q: np.ndarray, gap: float) -> bool:
        T = self.kin.fk_link6(q)
        hl, fl = self._local_pts(gap)
        H = (T[:3, :3] @ hl.T).T + T[:3, 3]
        F = (T[:3, :3] @ fl.T).T + T[:3, 3]
        P = np.vstack([H, F])
        for lo, hi in self.boxes:
            if np.any(np.all((P >= lo) & (P <= hi), axis=1)):
                return True
        for eq in self.others:
            if np.any(np.all(P @ eq[:, :3].T + eq[:, 3] <= COLL_MARGIN, axis=1)):
                return True
        if self.own is not None and np.any(np.all(H @ self.own[:, :3].T + self.own[:, 3] <= 0.0, axis=1)):
            return True
        return False


def _line(p0, p1, step=PATH_STEP) -> List[np.ndarray]:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / step)))
    return [p0 + (p1 - p0) * (i / n) for i in range(1, n + 1)]


def _path_len(pts: List[np.ndarray], start) -> float:
    prev, L = np.asarray(start, float), 0.0
    for p in pts:
        L += float(np.linalg.norm(p - prev))
        prev = p
    return L


# ============================================================
# Task : 씬 구성 / 관측 / 액추에이터
# ============================================================
class Nov30B1Task:
    def __init__(self, stage: Usd.Stage):
        self.stage = stage
        self.bins = self._read_bins()
        self.target_bin = self._pick_green_bin()
        self.half = {}
        self.pubs = {}
        self._Twist = None

    # ---------- 쓰레기통 ----------
    def _read_bins(self):
        out = {}
        root = self.stage.GetPrimAtPath(BIN_ROOT)
        if root.IsValid():
            for c in root.GetChildren():
                if c.GetName().startswith("Bin_"):
                    r = _bbox(self.stage, str(c.GetPath()))
                    out[c.GetName()] = ((r.GetMin()[0], r.GetMin()[1]), (r.GetMax()[0], r.GetMax()[1]))
        if not out:
            print("[Nov30] 경고: USD 에서 쓰레기통을 못 찾아 fallback 좌표 사용")
            out = dict(BINS_DEFAULT)
        for name, (mn, mx) in out.items():
            print(f"[Nov30] {name}: x[{mn[0]:.3f}, {mx[0]:.3f}] y[{mn[1]:.3f}, {mx[1]:.3f}] "
                  f"center({(mn[0] + mx[0]) / 2:.3f}, {(mn[1] + mx[1]) / 2:.3f}) 재질={self._bin_material(name)}")
        return out

    def _bin_material(self, name: str) -> str:
        p = self.stage.GetPrimAtPath(f"{BIN_ROOT}/{name}")
        mats = []
        if p.IsValid():
            for q in Usd.PrimRange(p):
                m = UsdShade.MaterialBindingAPI(q).GetDirectBinding().GetMaterialPath()
                if m and m.name not in mats:
                    mats.append(m.name)
        return ",".join(mats) or "-"

    def _pick_green_bin(self) -> str:
        green = [n for n in self.bins if TARGET_COLOR_KEYWORD in self._bin_material(n).lower()]
        name = max(green, key=lambda n: self.bins[n][1][1]) if green else FALLBACK_TARGET_BIN
        print(f"[Nov30] 목표 쓰레기통: {name}")
        return name

    def bin_inner(self) -> Tuple[float, float, float, float, float]:
        """쓰레기통 안쪽 (x0, x1, y0, y1, 테두리 최고 z) — 벽 프림이 있으면 벽 안쪽면 기준."""
        root = f"{BIN_ROOT}/{self.target_bin}"
        r = _bbox(self.stage, root)
        walls = {n: f"{root}/{n}" for n in ("Wall_W", "Wall_E", "Wall_S", "Wall_N")}
        if all(self.stage.GetPrimAtPath(p).IsValid() for p in walls.values()):
            return (_bbox(self.stage, walls["Wall_W"]).GetMax()[0], _bbox(self.stage, walls["Wall_E"]).GetMin()[0],
                    _bbox(self.stage, walls["Wall_S"]).GetMax()[1], _bbox(self.stage, walls["Wall_N"]).GetMin()[1],
                    r.GetMax()[2])
        return (r.GetMin()[0] + 0.05, r.GetMax()[0] - 0.05, r.GetMin()[1] + 0.05, r.GetMax()[1] - 0.05, r.GetMax()[2])

    # ---------- 씬 구성 ----------
    def _shift(self, path, dx=0.0, dy=0.0, dz=0.0):
        xf = UsdGeom.Xformable(self.stage.GetPrimAtPath(path))
        for op in xf.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                v = op.Get()
                op.Set(Gf.Vec3d(v[0] + dx, v[1] + dy, v[2] + dz))
                return
        xf.AddTranslateOp().Set(Gf.Vec3d(dx, dy, dz))

    def _set_drive(self, joint_name, val):
        jp = self.stage.GetPrimAtPath(f"{ELEV_ROOT}/{joint_name}")
        if jp.IsValid():
            drv = UsdPhysics.DriveAPI.Get(jp, "linear")
            if drv:
                drv.GetTargetPositionAttr().Set(float(val))

    def place_robot(self, path, x, y, yaw_deg):
        xf = UsdGeom.Xformable(self.stage.GetPrimAtPath(path))
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(x, y, B1_FLOOR_Z + 0.015))
        xf.AddRotateZOp().Set(float(yaw_deg))

    def reset_scene(self, robot_poses: Optional[Dict[str, Tuple[float, float, float]]] = None,
                    keep_layout: bool = False) -> None:
        """정지 상태에서 시작 배치 기록 (세션 레이어만, USD 파일은 건드리지 않음).
        robot_poses=None → 엘리베이터 안 시작, 아니면 {"arm": (x, y, yaw_deg), "tray": ...} 위치 유지."""
        self.stage.SetEditTarget(Usd.EditTarget(self.stage.GetSessionLayer()))

        # 0) 이전 버전이 남긴 '붙이기' 조인트와 '봉투-팔 충돌 끄기' 설정 제거 → 실제 접촉 파지
        if self.stage.GetPrimAtPath(OLD_GRASP_JOINT_ROOT).IsValid():
            self.stage.RemovePrim(OLD_GRASP_JOINT_ROOT)
        for link in OLD_FILTER_LINKS:
            p = self.stage.GetPrimAtPath(link)
            if p.IsValid() and p.HasAPI(UsdPhysics.FilteredPairsAPI):
                UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().ClearTargets(True)   # 세션 레이어 의견만 삭제

        # 1) 엘리베이터: 카 B1, 문 닫힘
        floor_top = _bbox(self.stage, f"{ELEV_ROOT}/Car/Floor").GetMax()[2]
        if abs(floor_top - B1_FLOOR_Z) > 1e-3:
            self._shift(f"{ELEV_ROOT}/Car", dz=B1_FLOOR_Z - floor_top)
        self._set_drive("CarLiftJoint", 0.0)
        for floor in ("upper", "lower"):
            for side, sgn in (("L", -1.0), ("R", 1.0)):
                path = f"{ELEV_ROOT}/Door_{floor}_{side}"
                r = _bbox(self.stage, path)
                cx = (r.GetMin()[0] + r.GetMax()[0]) * 0.5
                closed_cx = ELEV_X_CENTER + sgn * 0.2255
                if abs(cx - closed_cx) > 0.01:
                    self._shift(path, dx=closed_cx - cx)
                self._set_drive(f"DoorJoint_{floor}_{side}", 0.0)

        # 2) 로봇 배치 + 차체 반치수 (로봇 자기 좌표계 bbox) — keep_layout 이면 로봇·봉투를 옮기지 않음
        if keep_layout:
            pass
        elif robot_poses is None:
            self.place_robot(ARM_PATH, *ARM_IN_CAR)
            self.place_robot(TRAY_PATH, *TRAY_IN_CAR)
        else:
            self.place_robot(ARM_PATH, *robot_poses["arm"])
            self.place_robot(TRAY_PATH, *robot_poses["tray"])
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        for key, path in (("arm", ARM_PATH), ("tray", TRAY_PATH)):
            r = bc.ComputeUntransformedBound(self.stage.GetPrimAtPath(path)).ComputeAlignedRange()
            self.half[key] = ((r.GetMax()[0] - r.GetMin()[0]) * 0.5, (r.GetMax()[1] - r.GetMin()[1]) * 0.5)

        # 3) 로봇팔 수직, 손가락 열림, 쥐는 힘 85 N
        for jn in FINGER_JOINTS:
            UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(f"{ARM_TOOL}/{jn}"), "linear").GetMaxForceAttr().Set(GRIP_FORCE)
        self.set_arm_targets(np.zeros(6))
        self.set_finger_gap(FINGER_OPEN_GAP)

        # 4) 봉투를 바구니 안에 배치 + 비닐 마찰 재질 적용
        if not keep_layout:
            self.place_bags_in_basket()
        self.apply_bag_material()
        print("[Nov30] 씬 리셋 완료 (팔 수직 / 손가락 열림 / 봉투 바구니 안 / 봉투-팔 충돌 켜짐)")

    def apply_bag_material(self) -> None:
        """봉투 충돌 메시에 LDPE 물리 재질 바인딩 (세션 레이어)."""
        mat = UsdShade.Material.Define(self.stage, BAG_MAT_PATH)
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr().Set(BAG_STATIC_FRICTION)
        pm.CreateDynamicFrictionAttr().Set(BAG_DYNAMIC_FRICTION)
        pm.CreateRestitutionAttr().Set(0.0)
        for n in BAG_NAMES:
            p = self.stage.GetPrimAtPath(f"{BAG_ROOT}/{n}/BagModel/Bag_body/Bag_body")
            if p.IsValid():
                UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
        print(f"[Nov30] 봉투 마찰 재질: 정지 {BAG_STATIC_FRICTION} / 운동 {BAG_DYNAMIC_FRICTION}")

    def basket_inner(self):
        """바구니 안쪽 범위 (x0, x1, y0, y1, 바닥 윗면 z, 테두리 z). 로봇 방향과 무관하게 벽 bbox 로 계산."""
        g = f"{BASKET_PATH}/geometry/"
        walls = [_bbox(self.stage, g + w) for w in ("wall_front", "wall_back", "wall_left", "wall_right")]
        thin_x = [w for w in walls if (w.GetMax()[0] - w.GetMin()[0]) < (w.GetMax()[1] - w.GetMin()[1])]
        thin_y = [w for w in walls if w not in thin_x]
        thin_x.sort(key=lambda w: w.GetMin()[0])
        thin_y.sort(key=lambda w: w.GetMin()[1])
        return (thin_x[0].GetMax()[0], thin_x[-1].GetMin()[0], thin_y[0].GetMax()[1], thin_y[-1].GetMin()[1],
                _bbox(self.stage, g + "bottom").GetMax()[2], max(w.GetMax()[2] for w in walls))

    def place_bags_in_basket(self) -> None:
        """바구니 긴 방향으로 [벽-봉투-봉투-벽] 간격이 모두 같게, 짧은 방향은 가운데.
        (손가락이 봉투 양옆으로 들어갈 자리를 벽 쪽과 봉투 사이에 고르게 확보)"""
        x0, x1, y0, y1, zf, _ = self.basket_inner()
        long_ax = 0 if (x1 - x0) >= (y1 - y0) else 1
        lo, hi = (x0, x1) if long_ax == 0 else (y0, y1)
        oc = (y0 + y1) * 0.5 if long_ax == 0 else (x0 + x1) * 0.5
        names = [n for n in BAG_NAMES if self.stage.GetPrimAtPath(f"{BAG_ROOT}/{n}/BagModel").IsValid()]
        if not names:
            print("[Nov30] 경고: 봉투 없음")
            return
        boxes = {n: _bbox(self.stage, f"{BAG_ROOT}/{n}/BagModel") for n in names}
        w = {n: boxes[n].GetMax()[long_ax] - boxes[n].GetMin()[long_ax] for n in names}
        gap = ((hi - lo) - sum(w.values())) / (len(names) + 1)
        pos = lo + gap
        for n in names:
            r = boxes[n]
            c = (r.GetMin() + r.GetMax()) * 0.5
            tgt = [0.0, 0.0]
            tgt[long_ax], tgt[1 - long_ax] = pos + w[n] * 0.5, oc
            self._shift(f"{BAG_ROOT}/{n}", dx=tgt[0] - c[0], dy=tgt[1] - c[1], dz=zf + 0.01 - r.GetMin()[2])
            pos += w[n] + gap
        print(f"[Nov30] 봉투 {len(names)}개 바구니 안 배치 (벽·봉투 사이 간격 {gap:.3f} m)")

    # ---------- 목표 자세 ----------
    def lineup_goals(self):
        """최종 정차 좌표 (ARM_FINAL / TRAY_FINAL). 반환: (arm xy), (tray xy), arm yaw, tray yaw (rad)."""
        return ((ARM_FINAL[0], ARM_FINAL[1]), (TRAY_FINAL[0], TRAY_FINAL[1]),
                math.radians(ARM_FINAL[2]), math.radians(TRAY_FINAL[2]))

    # ---------- ROS 2 (주행) ----------
    def setup_ros(self) -> None:
        import rclpy
        from geometry_msgs.msg import Twist

        self._Twist = Twist
        if not rclpy.ok():
            rclpy.init()
        old = getattr(builtins, "_b1_ros_node", None)
        if old is not None:
            try:
                old.destroy_node()
            except Exception:
                pass
            builtins._b1_ros_node = None
        node = getattr(builtins, "_nov30_ros_node", None)
        if node is None:
            node = rclpy.create_node("nov_30_b1_pick")
            builtins._nov30_ros_node = node
        pubs = getattr(builtins, "_nov30_pubs", {})
        for key, root in (("arm", ARM_PATH), ("tray", TRAY_PATH)):
            p = self.stage.GetPrimAtPath(f"{root}/steering_wheel_controller/ros2_subscribe_twist")
            ns = (p.GetAttribute("inputs:nodeNamespace").Get() or "").strip("/") if p.IsValid() else ""
            topic = f"/{ns}/cmd_vel" if ns else "/cmd_vel"
            if key not in pubs:
                pubs[key] = node.create_publisher(Twist, topic, 10)
        builtins._nov30_pubs = pubs
        self.pubs = pubs

    # ---------- 관측 ----------
    def _pose(self, path, xc):
        m = xc.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))
        t = m.ExtractTranslation()
        r = m.ExtractRotationMatrix()
        return (float(t[0]), float(t[1]), float(t[2]), math.atan2(float(r[0][1]), float(r[0][0])))

    def get_observations(self) -> Dict:
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        door = _bbox(self.stage, f"{ELEV_ROOT}/Door_lower_L")
        return {
            "arm": self._pose(f"{ARM_PATH}/base_link", xc),
            "tray": self._pose(f"{TRAY_PATH}/base_link", xc),
            "door_lower_open": max(0.0, (ELEV_X_CENTER - 0.2255) - (door.GetMin()[0] + door.GetMax()[0]) * 0.5),
            "car_floor_z": _bbox(self.stage, f"{ELEV_ROOT}/Car/Floor").GetMax()[2],
        }

    def bag_hull(self, name: str) -> Optional[Dict]:
        """봉투 충돌 모양(볼록 껍질)을 월드 좌표로: 꼭대기 z, 바닥 z, 높이별 폭 계산용 모서리."""
        mp = f"{BAG_ROOT}/{name}/BagModel/Bag_body/Bag_body"
        prim = self.stage.GetPrimAtPath(mp)
        if not prim.IsValid():
            return None
        pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        M = _world_np(self.stage, mp)
        wp = (M @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
        hull = ConvexHull(wp)
        edges = set()
        for s in hull.simplices:
            for i in range(3):
                edges.add(tuple(sorted((s[i], s[(i + 1) % 3]))))
        return {"pts": wp, "edges": list(edges), "top": float(wp[:, 2].max()), "bottom": float(wp[:, 2].min())}

    @staticmethod
    def hull_section(hull: Dict, z: float, axis: np.ndarray) -> Tuple[float, np.ndarray]:
        """높이 z 단면에서 axis 방향 폭과 단면 중심."""
        wp, P = hull["pts"], []
        for a, b in hull["edges"]:
            za, zb = wp[a, 2], wp[b, 2]
            if (za - z) * (zb - z) < 0:
                P.append(wp[a] + (wp[b] - wp[a]) * (z - za) / (zb - za))
        if not P:
            return 0.0, wp.mean(axis=0)
        P = np.array(P)
        proj = P @ axis
        return float(proj.max() - proj.min()), P.mean(axis=0)

    def bag_bottom_z(self, name: str) -> float:
        return _bbox(self.stage, f"{BAG_ROOT}/{name}/BagModel/Bag_body").GetMin()[2]

    def bag_center(self, name: str) -> np.ndarray:
        r = _bbox(self.stage, f"{BAG_ROOT}/{name}/BagModel/Bag_body")
        return np.array((r.GetMin() + r.GetMax()) * 0.5)

    def finger_gap(self) -> float:
        """실제 손끝 간격 = 열린 간격 - 두 손가락 실제 이동량 (link_6 기준 손가락 프레임 y 변위)."""
        inv6 = np.linalg.inv(_world_np(self.stage, f"{ARM_MODEL}/link_6"))
        d = sum(abs((inv6 @ _world_np(self.stage, f"{ARM_TOOL}/{f}"))[1, 3]) for f in FINGER_LINKS)
        return FINGER_OPEN_GAP - d

    # ---------- 액추에이터 ----------
    def hold_elevator(self, door_cmd: float) -> None:
        self._set_drive("CarLiftJoint", 0.0)
        self._set_drive("DoorJoint_upper_L", 0.0)
        self._set_drive("DoorJoint_upper_R", 0.0)
        self._set_drive("DoorJoint_lower_L", -door_cmd)
        self._set_drive("DoorJoint_lower_R", +door_cmd)

    def send_world_vel(self, key, vx_w, vy_w, wz, yaw) -> None:
        c, s = math.cos(yaw), math.sin(yaw)
        m = self._Twist()
        m.linear.x = float(c * vx_w + s * vy_w)
        m.linear.y = float(-s * vx_w + c * vy_w)
        m.angular.z = float(wz)
        self.pubs[key].publish(m)

    def stop(self, key) -> None:
        if self._Twist is not None and key in self.pubs:
            self.pubs[key].publish(self._Twist())

    def set_arm_targets(self, q: np.ndarray) -> None:
        for name, qi in zip(ARM_JOINTS, q):
            drv = UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(f"{ARM_MODEL}/{name}"), "angular")
            drv.GetTargetPositionAttr().Set(float(math.degrees(qi)))

    def set_finger_gap(self, gap: float) -> None:
        d = max(0.0, min(FINGER_MAX_STROKE, (FINGER_OPEN_GAP - gap) * 0.5))
        for name, sgn in zip(FINGER_JOINTS, (1.0, -1.0)):
            drv = UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(f"{ARM_TOOL}/{name}"), "linear")
            drv.GetTargetPositionAttr().Set(float(sgn * d))


# ============================================================
# 경로 (주행)
# ============================================================
class ConvoyPath:
    def __init__(self, pts, corner_idx, yaw_start, yaw_goal):
        self.pts = pts
        self.seg_len = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])]
        self.cum = [0.0]
        for L in self.seg_len:
            self.cum.append(self.cum[-1] + L)
        self.length = self.cum[-1]
        self.s_corner = self.cum[corner_idx]
        self.yaw_start = yaw_start
        self.dyaw = _wrap(yaw_goal - yaw_start)

    def point(self, s):
        s = max(0.0, min(self.length, s))
        for i, L in enumerate(self.seg_len):
            if s <= self.cum[i + 1] or i == len(self.seg_len) - 1:
                t = 0.0 if L < 1e-9 else (s - self.cum[i]) / L
                a, b = self.pts[i], self.pts[i + 1]
                return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        return self.pts[-1]

    def yaw(self, s):
        u = max(0.0, min(1.0, (s - self.s_corner - ROT_START) / (ROT_END - ROT_START)))
        return _wrap(self.yaw_start + self.dyaw * u)

    def project(self, x, y):
        best_s, best_d = 0.0, 1e9
        for i, L in enumerate(self.seg_len):
            if L < 1e-9:
                continue
            a, b = self.pts[i], self.pts[i + 1]
            t = max(0.0, min(1.0, ((x - a[0]) * (b[0] - a[0]) + (y - a[1]) * (b[1] - a[1])) / (L * L)))
            d = math.hypot(x - (a[0] + (b[0] - a[0]) * t), y - (a[1] + (b[1] - a[1]) * t))
            if d < best_d:
                best_d, best_s = d, self.cum[i] + t * L
        return best_s


# ============================================================
# 로봇팔 실제 파지·투입 시퀀서
# ============================================================
class ArmPickPlace:
    """봉투마다 웨이포인트를 IK 로 미리 풀고, 단계(step)별로 관절 목표를 보간해 보낸다.
    step = {"qs": [관절해...], "T": 시간, "gap": 손끝 간격 목표(None=유지), "msg": 설명, "end": 끝났을 때 호출}"""

    def __init__(self, task: Nov30B1Task):
        self.task = task
        self.kin = ArmKinematics(task.stage)
        self.q = np.zeros(6)
        self.gap = FINGER_OPEN_GAP
        self.steps: List[Dict] = []
        self.k = 0
        self.t = 0.0
        self.q_from = self.q.copy()
        self.gap_from = self.gap
        self.queue = list(BAG_NAMES)
        self.cur = None             # 현재 봉투 계획
        self.retry = 0
        self.results: Dict[str, str] = {}
        self.log: List[str] = []
        self.done = False
        self.request_turn = False    # True 면 컨트롤러가 tray_amr 을 180° 돌린 뒤 False 로 되돌림
        self.turned = 0

    def _say(self, s: str) -> None:
        print(f"[Nov30] {s}")
        self.log.append(s)

    # ----- 계획 -----
    def _choose_depth(self, hull: Dict, axis: np.ndarray, shallower: float) -> Tuple[float, float, float]:
        """손끝 깊이 = 그리퍼가 닿는 최대 깊이 (꼭대기 - (FINGER_REACH - HOUSING_CLEAR)), 재시도 시 shallower 만큼 얕게.
        바구니 바닥 여유는 유지. 반환: (꼭대기 기준 깊이, 손끝 높이 폭, 손끝 높이 옆면 경사 deg)"""
        top = hull["top"]
        floor_z = self.task.basket_inner()[4]
        tip_z = top - (FINGER_REACH - HOUSING_CLEAR) + shallower
        tip_z = max(tip_z, floor_z + TIP_FLOOR_CLEAR)
        w = self.task.hull_section(hull, tip_z, axis)[0]
        w0 = self.task.hull_section(hull, tip_z + 0.015, axis)[0]
        w1 = self.task.hull_section(hull, tip_z - 0.015, axis)[0]
        slope = math.degrees(math.atan2(abs(w1 - w0) * 0.5, 0.03))
        return top - tip_z, w, slope

    def _side_clearance(self, name: str, grasp: np.ndarray, axis: np.ndarray, rim: float) -> float:
        """손끝 높이 ~ 12 cm 위까지, 손가락 여닫는 방향으로 '바구니 벽 / 옆 봉투' 까지 남는 거리 (양쪽 중 작은 값)."""
        bx0, bx1, by0, by1, _, _ = self.task.basket_inner()
        corners = np.array([[bx0, by0], [bx0, by1], [bx1, by0], [bx1, by1]])
        proj = corners @ axis[:2]
        g = float(grasp[:2] @ axis[:2])
        free_neg, free_pos = g - proj.min(), proj.max() - g
        for other in BAG_NAMES:
            if other == name:
                continue
            oh = self.task.bag_hull(other)
            if oh is None:
                continue
            for dz in (0.0, 0.04, 0.08, 0.12):
                z = grasp[2] + dz
                wp, P = oh["pts"], []
                for a, b in oh["edges"]:
                    za, zb = wp[a, 2], wp[b, 2]
                    if (za - z) * (zb - z) < 0:
                        P.append(wp[a] + (wp[b] - wp[a]) * (z - za) / (zb - za))
                if not P:
                    continue
                P2 = np.array(P)[:, :2]
                perp = np.array([-axis[1], axis[0]])
                P2 = P2[np.abs((P2 - grasp[:2]) @ perp) < 0.09]      # 손가락 폭(±7.5 cm) 범위 안의 점만 장애물
                if len(P2) == 0:
                    continue
                pr = P2 @ axis[:2]
                if pr.min() > g:
                    free_pos = min(free_pos, pr.min() - g)
                elif pr.max() < g:
                    free_neg = min(free_neg, g - pr.max())
        return min(free_neg, free_pos)

    def _plan_bag(self, name: str, extra_depth: float = 0.0) -> bool:
        task, kin = self.task, self.kin
        hull = task.bag_hull(name)
        if hull is None:
            return False
        _, _, _, _, _, rim = task.basket_inner()
        c_top = hull["pts"][hull["pts"][:, 2] > hull["top"] - 0.03].mean(axis=0)       # 목 부분 중심
        h = _horiz(c_top - kin.sh)
        close_axis = np.array([-h[1], h[0], 0.0])                                      # 손가락 여닫는 방향

        # (0) 파지 높이·폭·손가락 간격 결정 (충돌 모양 실측 + 벽/옆 봉투 여유)
        depth, width, slope = self._choose_depth(hull, close_axis, extra_depth)
        tip_z = hull["top"] - depth
        sec_c = task.hull_section(hull, tip_z, close_axis)[1]
        grasp = np.array([sec_c[0], sec_c[1], tip_z])
        free = self._side_clearance(name, grasp, close_axis, rim)
        half_allowed = free - FINGER_THICK - 0.005
        pre_gap = min(FINGER_OPEN_GAP, width + PRE_OPEN_MARGIN, 2.0 * half_allowed)
        if pre_gap < width + PRE_OPEN_MIN_MARGIN:
            self._say(f"  주의: 손가락 옆 여유 부족 (남는 거리 {free:.3f} m) → 최소 여유로 접근")
            pre_gap = width + PRE_OPEN_MIN_MARGIN
        close_gap = max(FINGER_OPEN_GAP - 2 * FINGER_MAX_STROKE, width - SQUEEZE)
        approach = np.array([grasp[0], grasp[1], max(hull["top"], rim) + APPROACH_UP])

        hang = tip_z - hull["bottom"]                                                  # 손끝 아래로 매달리는 길이
        lift_z = rim + hang + LIFT_CLEAR
        ix0, ix1, iy0, iy1, _ = task.bin_inner()
        bag_r = 0.5 * max(np.ptp(hull["pts"][:, 0]), np.ptp(hull["pts"][:, 1]))
        drop = np.array([ix0 + DROP_WALL_MARGIN + bag_r, (iy0 + iy1) * 0.5, lift_z])   # 쓰레기통 앞벽 넘어 안쪽, 들기 높이 그대로

        self._say(f"{name} 계획: 손끝 = 바닥 위 {(tip_z - hull['bottom']) * 100:.0f} cm / 높이 {(hull['top'] - hull['bottom']) * 100:.0f} cm "
                  f"(폭 {width:.3f}, 옆면 경사 {slope:.0f}°), "
                  f"옆 여유 {free:.3f} → 접근 간격 {pre_gap:.3f} / 닫기 {close_gap:.3f}, 들기 z={lift_z:.3f}")

        # (1) 하강: 파지점에서 위로 올라가는 경로를 풀고 뒤집는다 (기울기는 파지점에서 최소)
        coll = TrayCollision(task, kin, name)
        col_open = lambda q: coll(q, pre_gap)          # 하강: 손가락 벌린 상태
        col_hold = lambda q: coll(q, close_gap)        # 들기: 손가락 닫은 상태
        r0 = kin.solve_point(grasp, self.q, 0.0, max_jump_deg=None, collide=col_open)   # 첫 자세는 원위치에서 멀어도 됨
        if r0 is None:
            self._say(f"{name}: 파지 자세 IK 실패 (도달 불가 또는 바구니 벽/옆 봉투와 충돌 없는 자세가 없음)")
            return False
        q_grasp, tilt_grasp = r0
        up = kin.solve_path(_line(grasp, approach), q_grasp, tilt_grasp, f"{name}:하강(역)", collide=col_open)
        if up is None:
            return False
        down_qs = up[0][::-1][1:] + [q_grasp]                       # 접근점 → 파지점
        q_approach = up[0][-1]

        # (2) 시험 들기 + 본 들기 (수직 직선)
        check_pts = _line(grasp, grasp + [0, 0, CHECK_LIFT])
        chk = kin.solve_path(check_pts, q_grasp, tilt_grasp, f"{name}:시험들기", collide=col_hold)
        if chk is None:
            return False
        lift_top = np.array([grasp[0], grasp[1], lift_z])
        lift_pts = _line(check_pts[-1], lift_top)
        lift = kin.solve_path(lift_pts, chk[0][-1], chk[1][-1], f"{name}:들기", collide=col_hold)
        if lift is None:
            return False

        # (3) 같은 높이·같은 반경으로 원호 회전 (바구니 위 → 쓰레기통 쪽)
        rel = lift_top - kin.sh
        radius = math.hypot(rel[0], rel[1])
        a0 = math.atan2(rel[1], rel[0])
        a1 = math.atan2(drop[1] - kin.sh[1], drop[0] - kin.sh[0])
        da = _wrap(a1 - a0)
        n = max(2, int(abs(math.degrees(da)) / ARC_STEP_DEG))
        arc_pts = [np.array([kin.sh[0] + radius * math.cos(a0 + da * i / n),
                             kin.sh[1] + radius * math.sin(a0 + da * i / n), lift_z]) for i in range(1, n + 1)]
        arc = kin.solve_path(arc_pts, lift[0][-1], lift[1][-1], f"{name}:회전")
        if arc is None:
            return False

        # (4) 정해진 투입 위치로 이동 (같은 높이) → 바로 놓음
        drop_pts = _line(arc_pts[-1], drop)
        to_bin = kin.solve_path(drop_pts, arc[0][-1], arc[1][-1], f"{name}:투입위치")
        if to_bin is None:
            return False

        T = lambda pts, start, v: max(1.0, _path_len(pts, start) / v)
        self.cur = {"name": name, "depth": depth, "extra": extra_depth, "down_qs": down_qs, "q_approach": q_approach}
        self.steps = [
            {"qs": [q_approach], "T": JOINT_MOVE_TIME, "gap": pre_gap, "msg": f"{name}: 봉투 위로 접근"},
            {"qs": down_qs, "T": T(_line(approach, grasp), approach, SPEED_FREE), "gap": pre_gap, "msg": "직선 하강",
             "end": lambda: self._check_reached(grasp)},
            {"qs": [q_grasp], "T": GRIP_TIME, "gap": close_gap, "msg": "손가락 닫기"},
            {"qs": [q_grasp], "T": SETTLE_TIME, "gap": close_gap, "msg": "쥐었는지 확인", "end": self._check_contact},
            {"qs": chk[0], "T": 1.5, "gap": close_gap, "msg": "3 cm 시험 들기", "end": self._mark_bag_z_and_check},
            {"qs": lift[0], "T": T(lift_pts, check_pts[-1], SPEED_LOADED), "gap": close_gap,
             "msg": "바구니 테두리 위로 들기", "end": lambda: self._check_holding("들기 후")},
            {"qs": arc[0], "T": T(arc_pts, lift_top, SPEED_ARC), "gap": close_gap, "msg": "쓰레기통 쪽으로 회전",
             "carry": True},
            {"qs": to_bin[0], "T": T(drop_pts, arc_pts[-1], SPEED_LOADED), "gap": close_gap,
             "msg": "투입 위치로", "carry": True, "end": lambda: self._check_holding("투입 직전")},
            {"qs": [to_bin[0][-1]], "T": 0.8, "gap": FINGER_OPEN_GAP, "msg": "손가락 열어 투입", "release": True},
            {"qs": [to_bin[0][-1]], "T": RELEASE_WAIT, "gap": None, "msg": "낙하 대기", "end": self._check_in_bin},
            {"qs": [np.zeros(6)], "T": JOINT_MOVE_TIME, "gap": None, "msg": "팔 원위치"},
        ]
        self.k, self.t = 0, 0.0
        self.q_from, self.gap_from = self.q.copy(), self.gap
        self._say(self.steps[0]["msg"])
        return True

    # ----- 단계 끝 검사 -----
    def _tcp_actual(self) -> np.ndarray:
        return (_world_np(self.task.stage, f"{ARM_MODEL}/link_6") @ np.append(TCP_OFFSET, 1.0))[:3]

    def _bag_over_bin(self) -> bool:
        """운반 중인 봉투 중심이 쓰레기통 안쪽 범위(벽에서 DROP_ZONE_MARGIN 안) 위에 있는지."""
        c = self.task.bag_center(self.cur["name"])
        ix0, ix1, iy0, iy1, rim = self.task.bin_inner()
        m = DROP_ZONE_MARGIN
        return ix0 + m <= c[0] <= ix1 - m and iy0 + m <= c[1] <= iy1 - m

    def _release_now(self) -> None:
        """쓰레기통 범위에 들어온 즉시 그 자리에서 놓기: 남은 운반 단계를 건너뛰고 '손가락 열기' 단계로."""
        rk = next(i for i, st in enumerate(self.steps) if st.get("release"))
        here = self.q.copy()
        self.steps[rk]["qs"] = [here]
        self.steps[rk + 1]["qs"] = [here]        # 낙하 대기도 그 자세 그대로
        self.k, self.t = rk, 0.0
        self.q_from, self.gap_from = here, self.gap
        self._say(f"  쓰레기통 범위 진입 → 바로 놓기 (봉투 중심 {np.round(self.task.bag_center(self.cur['name']), 3).tolist()})")

    def _check_reached(self, grasp: np.ndarray) -> None:
        """하강 끝: 실제 손끝이 목표보다 높게 멈췄으면(하우징·손가락이 봉투/바구니에 막힘)
        막힌 높이를 새 파지 깊이로 삼아 그 자리에서 다시 계획 → 닿는 데까지 내려서 잡는다."""
        tcp = self._tcp_actual()
        dz = float(tcp[2] - grasp[2])
        if dz <= REACH_TOL:
            return
        name = self.cur["name"]
        self.cur["replan_extra"] = self.cur.get("extra", 0.0) + dz + 0.005
        self._say(f"  하강 중 {dz * 100:.1f} cm 위에서 막힘 → 막힌 높이에서 다시 잡기")
        # 손가락 벌린 채 접근점으로 올라갔다가 새 깊이로 다시 내려옴
        back = self.cur["down_qs"][::-1] + [self.cur["q_approach"]]
        self.steps = [{"qs": back, "T": 2.0, "gap": None, "msg": "접근점으로 복귀"}]
        self.k, self.t = 0, 0.0
        self.q_from, self.gap_from = self.q.copy(), self.gap

    def _check_contact(self) -> None:
        g, cmd = self.task.finger_gap(), self.gap
        if g - cmd > CONTACT_MIN:
            self._say(f"  쥠 확인: 실제 손끝 간격 {g:.3f} m (명령 {cmd:.3f}) → 봉투에 막힘 = 접촉")
        else:
            self._fail(f"손가락이 끝까지 닫힘 (실제 {g:.3f} / 명령 {cmd:.3f}) → 봉투를 못 쥠")

    def _mark_bag_z_and_check(self) -> None:
        name = self.cur["name"]
        z_now = self.task.bag_bottom_z(name)
        rise = z_now - self.cur.get("z0", z_now)
        tcp_rise = float(self._tcp_actual()[2]) - self.cur.get("tcp_z0", 0.0)
        self._say(f"  시험 들기: 손끝 실제 상승 {tcp_rise * 100:.1f} cm / 봉투 상승 {rise * 100:.1f} cm / "
                  f"손끝 간격 {self.task.finger_gap():.3f} m")
        # 5 kg 을 들면 팔 자체가 조금 처지므로, 명령값(3 cm)이 아니라 '손끝이 실제로 올라간 양' 과 비교
        need = max(0.01, tcp_rise) * CHECK_RISE_RATIO
        if tcp_rise >= 0.01 and rise >= need:
            self._say(f"  시험 들기 성공: 손끝 {tcp_rise * 100:.1f} cm 상승에 봉투 {rise * 100:.1f} cm 따라옴")
        else:
            self._fail(f"시험 들기 실패: 손끝 {tcp_rise * 100:.1f} cm 상승, 봉투 {rise * 100:.1f} cm (필요 {need * 100:.1f} cm)")

    def _check_holding(self, when: str) -> None:
        """손끝(실제) 높이에서 자른 봉투 단면의 중심 ↔ 손끝 수평 거리로 아직 쥐고 있는지 판단
        (봉투가 떨어졌으면 그 높이에 단면이 없어 '놓침')."""
        name = self.cur["name"]
        hull = self.task.bag_hull(name)
        tcp = self._tcp_actual()
        d = 1e9
        if hull is not None:
            w, c = self.task.hull_section(hull, tcp[2], np.array([1.0, 0.0, 0.0]))
            if w > 0.0:
                d = float(np.linalg.norm(c[:2] - tcp[:2]))
        if d <= HOLD_DIST_MAX:
            self._say(f"  {when} 봉투 유지 확인 (손끝 ↔ 봉투 목 {d:.3f} m)")
        else:
            self._fail(f"{when} 봉투를 놓침 (손끝 ↔ 봉투 목 {d:.3f} m)", lost=True)

    def _check_in_bin(self) -> None:
        name = self.cur["name"]
        c = self.task.bag_center(name)
        ix0, ix1, iy0, iy1, rim = self.task.bin_inner()
        ok = ix0 <= c[0] <= ix1 and iy0 <= c[1] <= iy1 and c[2] < rim
        self.results[name] = "투입 성공" if ok else "투입 실패 (쓰레기통 밖)"
        self._say(f"  {name}: {'쓰레기통 안에 들어감' if ok else '쓰레기통 밖'} (봉투 중심 {np.round(c, 3).tolist()})")

    def _fail(self, why: str, lost: bool = False) -> None:
        name = self.cur["name"]
        self._say(f"  {name} 실패: {why}")
        if lost:   # 운반 중 놓침: 손가락 열고 원위치 → (봉투 위치를 다시 읽어) 재시도
            self.steps = [
                {"qs": [self.q.copy()], "T": 0.8, "gap": FINGER_OPEN_GAP, "msg": "손가락 열기 (복구)"},
                {"qs": [np.zeros(6)], "T": JOINT_MOVE_TIME, "gap": None, "msg": "팔 원위치 (복구)"},
                {"qs": [np.zeros(6)], "T": 1.5, "gap": None, "msg": "봉투 안정 대기"},
            ]
        else:      # 바구니 안에서 실패: 손가락 열고 내려온 경로를 거꾸로 올라감
            back = self.cur["down_qs"][::-1] + [self.cur["q_approach"]]
            self.steps = [
                {"qs": [self.q.copy()], "T": 1.0, "gap": FINGER_OPEN_GAP, "msg": "손가락 열기 (복구)"},
                {"qs": back, "T": 2.5, "gap": None, "msg": "위로 빠지기 (복구)"},
            ]
        self.k, self.t = 0, 0.0
        self.q_from, self.gap_from = self.q.copy(), self.gap
        if self.retry < MAX_RETRY:
            self.retry += 1
            self.cur["retry_depth"] = self.cur.get("extra", 0.0) + RETRY_SHALLOWER   # 이번보다 조금 얕게
        else:
            self.results[name] = "파지 실패 (건너뜀)"
            self.cur["retry_depth"] = None

    # ----- 다음 봉투 -----
    def _next(self) -> None:
        if self.cur is not None and self.cur.get("replan_extra") is not None:
            extra = self.cur.pop("replan_extra")
            if self._plan_bag(self.cur["name"], extra):
                return
        if self.cur is not None and self.cur.get("retry_depth") is not None:
            depth = self.cur.pop("retry_depth")
            self._say(f"{self.cur['name']}: 재시도 ({self.retry}/{MAX_RETRY})")
            if self._plan_bag(self.cur["name"], depth):
                return
        self.cur = None
        self.retry = 0
        # 남은 봉투 중 어깨에서 가까운 것부터
        sh = self.kin.sh
        dist = lambda n: float(np.linalg.norm(self.task.bag_center(n)[:2] - sh[:2]))
        self.queue.sort(key=dist)
        if self.queue and dist(self.queue[0]) > FAR_BAG_DIST and self.turned < 2:
            # 가장 가까운 봉투도 멀다 → tray 를 180° 돌려 먼 쪽을 팔 쪽으로 (팔은 원위치 상태)
            self._say(f"{self.queue[0]} 이(가) 어깨에서 {dist(self.queue[0]):.2f} m → tray_amr 180° 회전 요청")
            self.request_turn = True
            self.turned += 1
            self.steps, self.k = [], 0
            return
        while self.queue:
            name = self.queue.pop(0)
            if self._plan_bag(name):
                return
            self.results[name] = "계획 실패 (건너뜀)"
        self.steps = []
        self.done = True
        self._say(f"로봇팔 작업 종료: {self.results}")

    # ----- 매 프레임 -----
    def update(self, dt: float) -> None:
        if self.done or self.request_turn:
            return
        if self.k >= len(self.steps):
            self._next()
            if self.done:
                return
        st = self.steps[self.k]
        if self.t == 0.0 and st["msg"].startswith("3 cm"):
            self.cur["z0"] = self.task.bag_bottom_z(self.cur["name"])
            self.cur["tcp_z0"] = float(self._tcp_actual()[2])
        self.t += dt
        u = min(1.0, self.t / st["T"])
        s = u * u * (3.0 - 2.0 * u)                            # smoothstep
        chain = [self.q_from] + list(st["qs"])                  # 현재 → 웨이포인트들 순서대로 통과
        f = s * (len(chain) - 1)
        i = min(int(f), len(chain) - 2)
        self.q = chain[i] + (chain[i + 1] - chain[i]) * (f - i)
        self.task.set_arm_targets(self.q)
        if st.get("carry") and self._bag_over_bin():
            self._release_now()
            return
        if st["gap"] is not None:
            self.gap = self.gap_from + (st["gap"] - self.gap_from) * s
            self.task.set_finger_gap(self.gap)
        if u >= 1.0:
            self.q_from = st["qs"][-1].copy()
            self.gap_from = self.gap
            self.t = 0.0
            self.k += 1
            end = st.get("end")
            if end:
                end()                                           # 실패 시 steps 가 복구 단계로 교체됨
            if self.k < len(self.steps):
                self._say(f"  → {self.steps[self.k]['msg']}")


# ============================================================
# 전체 Controller
# ============================================================
class Nov30B1Controller:
    def __init__(self, task: Nov30B1Task, skip_convoy: bool, hold_poses: Optional[Dict] = None):
        self.task = task
        self.hold_poses = hold_poses     # 팔 작업 중 차체 위치 유지 목표 {"arm": (x, y, z, yaw), "tray": ...}
        self.turn_active = False
        self.turn_settle = 0.0
        self.state = "SETTLE"
        self.timer = 0.0
        self.door_cmd = 0.0
        self.skip_convoy = skip_convoy
        self.arm_seq: Optional[ArmPickPlace] = None

        # 로봇별 경로: 엘리베이터 안 → 문 앞으로 -y 직진 → 자기 차선(y)에서 꺾어 +x → 최종 좌표
        #   arm 은 y=ARM_FINAL, tray 는 y=TRAY_FINAL 차선. 꺾은 뒤 yaw 180° → 최종 yaw 로 회전
        (ax, ay), (tx, ty), arm_yaw, tray_yaw = task.lineup_goals()
        self.goal = {"arm": (ax, ay, arm_yaw), "tray": (tx, ty, tray_yaw)}
        self.paths = {
            "arm": ConvoyPath([(ARM_IN_CAR[0], ARM_IN_CAR[1]), (ELEV_X_CENTER, ay), (ax, ay)],
                              corner_idx=1, yaw_start=math.radians(ARM_IN_CAR[2]), yaw_goal=arm_yaw),
            "tray": ConvoyPath([(TRAY_IN_CAR[0], TRAY_IN_CAR[1]), (ELEV_X_CENTER, ty), (tx, ty)],
                               corner_idx=1, yaw_start=math.radians(TRAY_IN_CAR[2]), yaw_goal=tray_yaw),
        }
        self.s_ref = {"arm": 0.0, "tray": 0.0}
        self.done_flag = {"arm": False, "tray": False}
        if not skip_convoy:
            print(f"[Nov30] 정차 목표: arm ({ax:.3f}, {ay:.3f}, {math.degrees(arm_yaw):.0f}°) / "
                  f"tray ({tx:.3f}, {ty:.3f}, {math.degrees(tray_yaw):.0f}°) ← {task.target_bin}")

    def _go(self, s):
        print(f"[Nov30] {self.state} -> {s}")
        self.state, self.timer = s, 0.0

    def _turn_tray(self, tray, dt: float) -> None:
        """tray_amr 제자리 180° 회전: 유지 목표 방향을 한 번 뒤집고, 도달·안정되면 팔 작업 재개."""
        if not self.turn_active:
            gx, gy, gz, gyaw = self.hold_poses["tray"]
            self.hold_poses["tray"] = (gx, gy, gz, _wrap(gyaw + math.pi))
            self.turn_active, self.turn_settle = True, 0.0
            print("[Nov30] tray_amr 180° 회전 시작")
        self._hold("tray", tray, w_max=TRAY_TURN_W)
        gx, gy, _, gyaw = self.hold_poses["tray"]
        ok = (abs(_wrap(gyaw - tray[3])) < math.radians(TRAY_TURN_TOL_DEG)
              and math.hypot(gx - tray[0], gy - tray[1]) < 0.01)
        self.turn_settle = self.turn_settle + dt if ok else 0.0
        if self.turn_settle >= TRAY_TURN_SETTLE:
            self.turn_active = False
            self.arm_seq.request_turn = False
            self.arm_seq._say("tray_amr 180° 회전 완료 → 봉투 위치 다시 읽고 이어서 집기")

    def _hold(self, key, pose, w_max: float = HOLD_W) -> None:
        """위치 유지: 목표 자세와의 오차를 작은 속도로 보정 (오차가 아주 작으면 정지 명령)."""
        gx, gy, _, gyaw = self.hold_poses[key]
        x, y, _, yaw = pose
        ex, ey, eyaw = gx - x, gy - y, _wrap(gyaw - yaw)
        if math.hypot(ex, ey) < HOLD_DEADBAND and abs(eyaw) < math.radians(0.5):
            self.task.stop(key)
            return
        vx, vy = HOLD_K * ex, HOLD_K * ey
        n = math.hypot(vx, vy)
        if n > HOLD_V:
            vx, vy = vx * HOLD_V / n, vy * HOLD_V / n
        self.task.send_world_vel(key, vx, vy, max(-w_max, min(w_max, HOLD_K * eyaw)), yaw)

    def _track(self, key, pose, s_ref, final) -> bool:
        path = self.paths[key]
        x, y, _, yaw = pose
        gx, gy = path.point(s_ref)
        ex, ey, eyaw = gx - x, gy - y, _wrap(path.yaw(s_ref) - yaw)
        if final and math.hypot(ex, ey) < POS_TOL and abs(eyaw) < YAW_TOL:
            self.task.stop(key)
            return True
        vx, vy = K_POS * ex, K_POS * ey
        n = math.hypot(vx, vy)
        if n > DRIVE_V:
            vx, vy = vx * DRIVE_V / n, vy * DRIVE_V / n
        self.task.send_world_vel(key, vx, vy, max(-DRIVE_W, min(DRIVE_W, K_YAW * eyaw)), yaw)
        return False

    def forward(self, obs: Dict, dt: float) -> None:
        dt = max(0.0, min(dt, 0.05))
        self.timer += dt
        if not self.skip_convoy:
            if self.state != "SETTLE":
                self.door_cmd = min(ELEV_OPEN_SLIDE, self.door_cmd + DOOR_SPEED_MPS * dt)
            self.task.hold_elevator(self.door_cmd)
        arm, tray = obs["arm"], obs["tray"]

        if self.state == "SETTLE":
            self.task.stop("arm"); self.task.stop("tray")
            if self.timer > 1.0:
                if self.skip_convoy:
                    self._go("SETTLE_END")
                elif abs(obs["car_floor_z"] - B1_FLOOR_Z) > 0.03:
                    print(f"[Nov30] 경고: 카 바닥 z={obs['car_floor_z']:.3f} (B1 아님) → 중단")
                    self._go("ABORT")
                else:
                    self._go("OPEN_DOOR")

        elif self.state == "OPEN_DOOR":
            self.task.stop("arm"); self.task.stop("tray")
            if obs["door_lower_open"] >= DOOR_OPEN_OK:
                set_camera_view(eye=[-7.4, -0.6, -0.6], target=[-4.6, 2.6, -3.0])
                self._go("CONVOY")

        elif self.state == "CONVOY":
            pa, pt = self.paths["arm"], self.paths["tray"]
            # arm (선두): 기준점을 일정 속도로 전진 (실제 위치보다 CARROT_MAX 이상 앞서지 않게)
            s_arm_act = pa.project(arm[0], arm[1])
            self.s_ref["arm"] = min(pa.length, self.s_ref["arm"] + LEAD_V * dt, s_arm_act + CARROT_MAX)
            # tray (후미): 같은 속도로 따라가되, 엘리베이터 앞 세로 구간에서는 arm 과 y 간격을 확보
            s_tray_act = pt.project(tray[0], tray[1])
            s_lim = pt.length
            if arm[0] < ELEV_X_CENTER + COLUMN_CLEAR_X:                 # arm 이 아직 세로 구간 근처
                arm_turned = s_arm_act > pa.s_corner - 0.05
                y_min = arm[1] + (LANE_MIN_SEP if arm_turned else GAP_TRAVEL)
                if y_min > self.goal["tray"][1]:                        # tray 를 y_min 위에 붙잡아 둠
                    s_lim = max(0.0, TRAY_IN_CAR[1] - y_min)
            self.s_ref["tray"] = min(pt.length, s_lim, self.s_ref["tray"] + LEAD_V * dt, s_tray_act + CARROT_MAX)
            self.s_ref["tray"] = max(0.0, self.s_ref["tray"])
            for key, pose in (("arm", arm), ("tray", tray)):
                if self.done_flag[key]:
                    self.task.stop(key)
                    continue
                at_end = self.s_ref[key] >= self.paths[key].length - 1e-6
                self.done_flag[key] = self._track(key, pose, self.s_ref[key], final=at_end)
            if self.done_flag["arm"] and self.done_flag["tray"]:
                print(f"[Nov30] 정차 완료: arm {tuple(round(v, 3) for v in arm)} / "
                      f"tray {tuple(round(v, 3) for v in tray)}")
                self._go("SETTLE_END")
            elif self.timer > CONVOY_TIMEOUT:
                print("[Nov30] 경고: 주행 시간 초과 → 정지")
                self._go("ABORT")

        elif self.state == "SETTLE_END":
            # 도착 후 정확한 정차 좌표로 미세 보정 → 7 mm·1° 안으로 맞춰지면(또는 8 초 뒤) 팔 작업 시작
            #   (로봇팔 IK 는 시작 순간의 베이스 위치로 계산하므로, 그 전에 차체를 최종 좌표에 맞춘다)
            if self.hold_poses is None:      # elevator 모드: 최종 정차 좌표를 유지 목표로
                self.hold_poses = {k: (gl[0], gl[1], 0.0, gl[2]) for k, gl in self.goal.items()}
            self._hold("arm", arm)
            self._hold("tray", tray)
            ok = all(math.hypot(self.hold_poses[k][0] - p[0], self.hold_poses[k][1] - p[1]) < HOLD_DEADBAND + 0.002
                     and abs(_wrap(self.hold_poses[k][3] - p[3])) < math.radians(1.0)
                     for k, p in (("arm", arm), ("tray", tray)))
            if (ok and self.timer > 1.0) or self.timer > 8.0:
                self.task.stop("arm"); self.task.stop("tray")
                set_camera_view(eye=[-4.9, 0.2, -1.5], target=[-4.0, 1.85, -2.6])
                self.arm_seq = ArmPickPlace(self.task)
                self._go("PICK_PLACE")

        elif self.state == "PICK_PLACE":
            # 로봇팔 반동으로 차체가 밀리지 않게, 두 차체를 정렬 위치에 계속 붙잡아 둔다
            self._hold("arm", arm)
            if self.arm_seq.request_turn:
                self._turn_tray(tray, dt)
            else:
                self._hold("tray", tray)
                self.arm_seq.update(dt)
            if self.arm_seq.done:
                self._go("DONE")

        else:
            self.task.stop("arm"); self.task.stop("tray")


# ============================================================
# 엔트리포인트
# ============================================================
def _start(stage, tl, robot_poses):
    task = Nov30B1Task(stage)
    if robot_poses == "as_is":
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        robot_poses = {}
        for key, path in (("arm", ARM_PATH), ("tray", TRAY_PATH)):
            m = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{path}/base_link"))
            t, r = m.ExtractTranslation(), m.ExtractRotationMatrix()
            robot_poses[key] = (float(t[0]), float(t[1]), math.degrees(math.atan2(float(r[0][1]), float(r[0][0]))))
        task.reset_scene(None, keep_layout=True)
        print(f"[Nov30] 현재 배치 그대로 시작: {robot_poses}")
    elif robot_poses == "lineup":
        # 정해진 정렬 위치 (쓰레기통 기준 계산) → 실행할 때마다 같은 위치에서 시작
        task.reset_scene(None)                                  # 차체 치수 측정 (정렬 위치 계산에 필요)
        robot_poses = {"arm": ARM_FINAL, "tray": TRAY_FINAL}
        task.reset_scene(robot_poses)
        print(f"[Nov30] 정차 좌표에서 시작: arm {ARM_FINAL} / tray {TRAY_FINAL}")
    else:
        task.reset_scene(robot_poses)
    task.setup_ros()
    hold = None
    if robot_poses is not None:
        hold = {k: (v[0], v[1], 0.0, math.radians(v[2])) for k, v in robot_poses.items()}
    ctrl = Nov30B1Controller(task, skip_convoy=robot_poses is not None, hold_poses=hold)

    def _on_update(evt):
        if tl.is_playing():
            ctrl.forward(task.get_observations(), float(evt.payload.get("dt", 1.0 / 60.0)))

    builtins._nov30_b1_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
        _on_update, name="nov_30_b1_pick_fsm")
    builtins.nov30_task = task
    builtins.nov30_ctrl = ctrl
    if robot_poses is None:
        set_camera_view(eye=[-5.97, 1.2, -1.6], target=[-5.97, 4.8, -2.6])
    tl.play()
    print(f"[Nov30] 시작 (모드: {START_MODE})")


def run_nov30_b1_pick():
    for k in SUB_KEYS:
        sub = getattr(builtins, k, None)
        if sub is not None:
            try:
                sub.unsubscribe()
            except Exception:
                pass
            setattr(builtins, k, None)

    tl = omni.timeline.get_timeline_interface()
    stage = omni.usd.get_context().get_stage()

    # here 모드: 로봇을 '정해진 정렬 위치' 에 두고 팔 작업만 (밀린 위치를 이어받지 않음)
    # as_is 모드: 정지 상태에서 사용자가 놓아 둔 로봇·봉투 배치를 그대로 쓰고 팔 작업만
    robot_poses = {"here": "lineup", "as_is": "as_is"}.get(START_MODE)

    # 항상 Stop → 몇 프레임 대기 → 리셋·Play (같은 프레임에 Stop/Play 하면 로봇이 cmd_vel 에 반응하지 않는 경우가 있었음)
    tl.stop()

    async def _deferred():
        for _ in range(3):
            await omni.kit.app.get_app().next_update_async()
        _start(stage, tl, robot_poses)

    asyncio.ensure_future(_deferred())
    print("[Nov30] Stop 후 다음 프레임에 시작합니다 (진행 로그는 Isaac Sim 콘솔의 [Nov30])")


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    run_nov30_b1_pick()
