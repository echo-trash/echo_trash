"""모듈 간 통신용 공통 자료구조 (설계서 3장 준수).

모든 모듈(M1~M6)은 이 파일에 정의된 자료구조로만 데이터를 주고받는다.
좌표계 기본 기준: AMR `base_link` (단위: m, rad, s).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class VoxelState(IntEnum):
    """복셀 점유 상태 (unknown과 free를 명확히 구분)."""

    UNKNOWN = 0
    FREE = 1
    OCCUPIED_OBJ = 2
    OCCUPIED_ENV = 3


class GraspType(str, Enum):
    """파지 유형: 감싸기 기본, 꼬집기 폴백."""

    ENVELOPE = "envelope"
    PINCH = "pinch"


class FailureType(str, Enum):
    """M6 실패 분류 (각 유형별 RECOVER 경로 분기)."""

    NONE = "none"
    NO_CANDIDATE = "no_candidate"
    IK_INFEASIBLE = "ik_infeasible"
    CLOSE_FAILED = "close_failed"
    LIFT_SLIP = "lift_slip"
    UNEXPECTED_CONTACT = "unexpected_contact"
    OBJECT_MOVED = "object_moved"


class ExecStage(str, Enum):
    """M6 폐루프 실행기 상태머신 단계."""

    DETECT = "DETECT"
    COARSE_APPROACH = "COARSE_APPROACH"
    BASE_ALIGN = "BASE_ALIGN"
    OBSERVE = "OBSERVE"
    PLAN = "PLAN"
    PREGRASP_MOVE = "PREGRASP_MOVE"
    COMMIT = "COMMIT"
    CLOSE = "CLOSE"
    VERIFY = "VERIFY"
    LIFT = "LIFT"
    RECOVER = "RECOVER"
    DONE = "DONE"
    ABORT = "ABORT"


@dataclass
class CameraIntrinsicsData:
    """핀홀 카메라 내부 파라미터."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass
class Observation:
    """M1 입력: 단일 시점 RGB-D + 마스크 + 동기화된 TF/관절 상태."""

    timestamp_s: float
    depth_m: np.ndarray  # (H, W) float32/float64, 미터
    mask: np.ndarray  # (H, W) bool, 대상 쓰레기 봉투 마스크 (Mock 또는 YOLO seg)
    intrinsics: CameraIntrinsicsData
    T_base_cam: np.ndarray  # (4, 4) 이미지 시각에 동기화된 base_link <- camera_optical_frame
    joint_positions: np.ndarray  # (6,) rad, M0609 관절 상태
    rgb: Optional[np.ndarray] = None  # (H, W, 3) uint8 (선택)
    tf_timestamp_s: Optional[float] = None  # 동기화 오차 검증용
    T_world_base: Optional[np.ndarray] = None  # AMR 전역 포즈 (선택, 이동 감지/재배치용)
    valid_pixel_ratio: float = 1.0  # 검은 비닐 등 depth 유효율 로깅용


@dataclass
class FloorPlane:
    """바닥 평면 ax + by + cz + d = 0 (법선 n=[a,b,c], ||n||=1, c>0)."""

    normal: np.ndarray  # (3,)
    d: float  # n . p + d = 0
    inlier_count: int = 0

    def signed_height(self, pts: np.ndarray) -> np.ndarray:
        """점들(N, 3)의 바닥 평면으로부터의 수직 높이(m)."""
        return pts @ self.normal + self.d


@dataclass
class HeightMap2D:
    """바닥 기준 2D 높이맵 (M1 -> M2)."""

    origin_xy: np.ndarray  # (2,) 최소 x, y
    res_m: float
    max_height: np.ndarray  # (nx, ny) float32, 미관측은 NaN
    obs_count: np.ndarray  # (nx, ny) int32
    last_seen_s: np.ndarray  # (nx, ny) float64
    # 셀 상태: 0=UNKNOWN, 1=FREE(바닥만 관측), 2=OCCUPIED_OBJ
    cell_state: np.ndarray  # (nx, ny) int8


@dataclass
class WorldModelSnapshot:
    """M1 출력: 복셀 점유 맵 + 바닥 평면 + 2D 높이맵 + 환경 충돌 레이어."""

    timestamp_s: float
    voxel_size_m: float
    origin: np.ndarray  # (3,) 복셀 격자 원점(base_link)
    grid_shape: Tuple[int, int, int]
    # 물체 레이어와 환경 레이어를 분리 유지
    obj_state: np.ndarray  # (nx, ny, nz) int8 (VoxelState)
    obj_last_seen: np.ndarray  # (nx, ny, nz) float64
    env_state: np.ndarray  # (nx, ny, nz) int8 (VoxelState)
    floor_plane: FloorPlane
    heightmap: HeightMap2D
    last_view_dir_base: np.ndarray  # (3,) 마지막 카메라 시선 단위벡터 (cam -> obj)
    obj_points_base: np.ndarray  # (N, 3) 현재 유효 물체 점유 복셀 중심들
    num_frames_fused: int = 0
    mean_overlap_err_m: float = 0.0


@dataclass
class ObjectHypothesis:
    """M2 출력: 부분 관측만으로 추정한 파지용 물체 가설 (전체 복원 금지)."""

    timestamp_s: float
    silhouette_xy: np.ndarray  # (M, 2) 바닥 투영 관측 점들
    center_xy: np.ndarray  # (2,) 추정 중심 (x, y)
    center_cov_xy: np.ndarray  # (2, 2) 중심 공분산 (시선 방향 불확실성 반영)
    height_m: float  # 바닥 대비 최상단 높이
    floor_z_m: float  # 중심 위치에서의 바닥 z 좌표
    thetas_rad: np.ndarray  # (B,) 닫는 방향 각도 격자 [0, pi)
    width_lo_m: np.ndarray  # (B,) 각 θ별 관측 폭 하한 w_lo
    width_hi_m: np.ndarray  # (B,) 각 θ별 대칭 prior + 마진 상한 w_hi
    observed_ratio: float  # [0, 1] 실루엣 주변 free/관측 비율
    dir_uncertainty: np.ndarray  # (B,) 각 θ별 불확실성 (w_hi - w_lo)
    needs_more_observation: bool = False
    stiffness_class: str = "unknown"  # 선택: "firm" / "soft" / "unknown"


@dataclass
class GraspTolerance:
    """M5 허용 오차 IK용 허용 영역."""

    roll_rad: float
    tilt_rad: float
    pos_m: float


@dataclass
class Grasp:
    """M3 출력: 단일 파지 후보."""

    grasp_id: int
    grasp_type: GraspType
    T_grasp_base: np.ndarray  # (4, 4) Housing 프레임 기준 파지 포즈 (base_link)
    T_pre_base: np.ndarray  # (4, 4) Pre-grasp 포즈 (base_link)
    tcp_grasp_base: np.ndarray  # (3,) 파지 중심 TCP 위치
    approach_dir: np.ndarray  # (3,) 접근 방향 단위벡터 (+X of Housing)
    closing_axis: np.ndarray  # (3,) 닫는 축 단위벡터 (Y of Housing)
    closing_theta_rad: float  # 바닥 평면 기준 닫는 방향 θ
    pre_open_width_m: float  # 사전 개구 폭 (m)
    pre_slide_m: float  # 2FGP20 슬라이드 오프셋 (m)
    entry_depth_frac: float  # 물체 높이 대비 진입 깊이 비율
    tolerance: GraspTolerance
    symmetry_group_id: int  # 180° 대칭 동치 후보 묶음 ID


@dataclass
class ScoredGrasp:
    """M4 출력: 하드/소프트 평가 완료 후보 (설명 가능성 보장)."""

    grasp: Grasp
    hard_reject_reason: Optional[str]  # 통과 시 None
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    total_score: float = -1e9
    uncertainty_mean: float = 0.0
    uncertainty_std: float = 0.0
    uncertainty_worst: float = 0.0
    # M5 운동학 검증 후 채워지는 필드
    ik_feasible: Optional[bool] = None
    q_pre: Optional[np.ndarray] = None
    q_grasp: Optional[np.ndarray] = None
    q_path: Optional[List[np.ndarray]] = None
    manipulability: float = 0.0
    kinematics_reject_reason: Optional[str] = None


@dataclass
class BaseAlignRequest:
    """M5/M6 -> Part 2 AMR 미세 재배치 요청."""

    delta_base_xy: Tuple[float, float]  # 현재 base_link 기준 이동량 (dx, dy)
    delta_yaw_rad: float  # 현재 base_link 기준 회전량
    expected_ik_pass_count: int
    expected_best_score: float
    reason: str


@dataclass
class SensorFeedback:
    """M6 닫기/검증용 센서 피드백 (시뮬 ContactForce 또는 실물 전류 추상화)."""

    gripper_width_m: float
    contact_force_n: float = 0.0
    motor_current_a: float = 0.0
    external_force_n: float = 0.0
    unexpected_contact: bool = False


@dataclass
class ExecResult:
    """M6 출력: 실행 결과 및 실패 분류."""

    stage: ExecStage
    success: bool
    failure_type: FailureType
    sensor: Optional[SensorFeedback] = None
    grasp_id: Optional[int] = None
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
