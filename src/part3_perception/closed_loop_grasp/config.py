"""파지 시스템 전체 파라미터 중앙 설정 (하드코딩 금지).

- 이미 확정된 M0609 + OnRobot 2FGP20 + Ranger Mini 스탠드 실측치는
  `demo_bag_pick/grasp_planner.py` 기준으로 반영.
- 실물/추가 튜닝이 필요한 미확정 임계값은 `# TODO(param)`으로 명시.
- 모든 길이 단위: 미터(m), 각도 단위: 라디안(rad, 예외 시 `_deg` 접미사), 시간: 초(s).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class GripperConfig:
    """그리퍼 기하 및 제어 파라미터 (기준: OnRobot 2FGP20 평행 그리퍼)."""

    name: str = "OnRobot_2FGP20"
    is_parallel: bool = True
    is_symmetric_180: bool = True
    # 실측 0.350m에서 안전 여유 2cm 제외 (grasp_planner.py 기준)
    max_open_width_m: float = 0.330
    raw_max_open_m: float = 0.350
    max_finger_slide_m: float = 0.125  # TODO(param): 닫힘 최대 슬라이드(m)
    tcp_in_housing: Tuple[float, float, float] = (0.295, 0.0, 0.0)
    # 패드 안쪽 유효 깊이 및 폭/높이 (2FGP20 실측 OBB 기반)
    pad_inner_depth_m: float = 0.145  # TODO(param): 패드 유효 감싸기 깊이
    pad_width_m: float = 0.055  # TODO(param): 패드 접촉 폭
    pad_height_m: float = 0.150  # TODO(param): 패드 높이
    # Housing / Finger 2-박스 OBB (Housing 로컬 프레임 기준, grasp_planner.py 일치)
    housing_obb_min: Tuple[float, float, float] = (-0.020, -0.205, -0.095)
    housing_obb_max: Tuple[float, float, float] = (0.140, 0.205, 0.145)
    finger_obb_min: Tuple[float, float, float] = (0.130, -0.235, -0.075)
    finger_obb_max: Tuple[float, float, float] = (0.355, 0.235, 0.075)
    # 꼬집기(pinch) 시 패드 접촉 가능 최대 기울기(수직 하향 기준)
    pinch_max_tilt_deg: float = 40.0  # TODO(param)
    # 파지력 / 접촉력 / 전류 한계 (시뮬레이션 ContactForce 또는 실물 전류)
    contact_force_thresh_n: float = 2.5  # TODO(param)
    max_grip_force_n: float = 40.0  # TODO(param)
    close_width_empty_m: float = 0.105  # TODO(param): 2FGP20 최대 슬라이드(0.125m) 시 완전 닫힘 폭(0.10m) 이하면 빈 파지
    close_width_over_margin_m: float = 0.04  # TODO(param): 예상보다 너무 넓게 멈춤


@dataclass
class CameraConfig:
    """손목 장착 RGB-D 카메라 파라미터 (기준: Intel RealSense D455 eye-in-hand)."""

    model: str = "RealSense_D455"
    min_depth_m: float = 0.20  # TODO(param): 근접 Depth 유효 최소 거리
    max_depth_m: float = 3.50
    mask_erode_px: int = 2  # 경계 flying pixel 제거용 침식 반경
    mad_sigma_thresh: float = 2.5  # 깊이 이상치 제거 MAD 배수
    max_tf_sync_dt_s: float = 0.05  # TODO(param): 이미지-TF 허용 시각차
    depth_noise_std_m: float = 0.005  # TODO(param): 1m 기준 Depth 노이즈 표준편차


@dataclass
class WorldModelConfig:
    """M1 월드 모델(복셀 점유 + 바닥 평면) 파라미터."""

    voxel_size_m: float = 0.025  # TODO(param): 복셀 해상도
    # AMR base_link 기준 로컬 볼륨 범위 (전방 작업 공간 커버)
    bounds_min: Tuple[float, float, float] = (-0.30, -0.80, -0.05)  # TODO(param)
    bounds_max: Tuple[float, float, float] = (1.60, 0.80, 0.90)  # TODO(param)
    decay_half_life_s: float = 8.0  # TODO(param): 동적 물체 복셀 감쇠 시간
    inconsistency_reset_ratio: float = 0.35  # TODO(param): 관측 불일치 시 물체 레이어 리셋 임계
    frame_consistency_min_hits: int = 1  # TODO(param): 다중 프레임 노이즈 억제 최소 히트 수
    floor_ransac_iters: int = 80
    floor_ransac_inlier_m: float = 0.015  # TODO(param)
    floor_margin_m: float = 0.025  # 바닥 위 물체 최소 높이 마진
    raycast_stride: int = 2  # TODO(param): 레이캐스팅 픽셀 스트라이드(성능/정밀도 균형)
    # AMR 차체 및 스탠드 정적 충돌 AABB (grasp_planner.py 실측치)
    chassis_aabb_min: Tuple[float, float, float] = (-0.430, -0.300, -0.050)
    chassis_aabb_max: Tuple[float, float, float] = (0.415, 0.300, 0.375)
    stand_aabb_min: Tuple[float, float, float] = (-0.235, -0.215, 0.270)
    stand_aabb_max: Tuple[float, float, float] = (0.210, 0.215, 0.670)


@dataclass
class HypothesisConfig:
    """M2 물체 가설 추정기 파라미터."""

    theta_bins: int = 18  # [0, pi) 10도 간격 닫는 방향 격자
    heightmap_res_m: float = 0.025  # TODO(param)
    w_hi_margin_m: float = 0.035  # TODO(param): 대칭 prior에 더하는 여유 마진
    symmetry_prior_weight: float = 1.0  # TODO(param): w_hi 상한 추정 시 대칭 가중치
    max_prior_width_m: float = 0.42  # TODO(param): 물리적으로 가능한 봉투 최대 폭 상한
    ray_uncertainty_scale: float = 2.5  # TODO(param): 시선 방향 공분산 확대 계수
    min_width_reduction_m: float = 0.008  # TODO(param): 갱신 시 구간 축소 판정 임계
    uncertainty_trigger_width_m: float = 0.10  # TODO(param): (w_hi - w_lo) 초과 시 추가 관측 요청
    min_observed_ratio: float = 0.45  # TODO(param): 최소 관측 비율 임계


@dataclass
class CandidateGenConfig:
    """M3 후보 생성기 파라미터 (감싸기 기본 + 꼬집기 폴백)."""

    # 감싸기(envelope) 거친 격자
    coarse_theta_step_deg: float = 20.0  # TODO(param)
    coarse_tilt_deg: Tuple[float, ...] = (15.0, 30.0, 45.0)  # 수직 하향 기준 기울기
    coarse_roll_deg: Tuple[float, ...] = (0.0,)
    coarse_depth_fracs: Tuple[float, ...] = (0.35, 0.55)  # 물체 높이 대비 진입 깊이 비율
    # Coarse-to-fine 정밀화
    refine_top_k: int = 6  # TODO(param)
    refine_theta_offsets_deg: Tuple[float, ...] = (-10.0, 0.0, 10.0)
    refine_tilt_offsets_deg: Tuple[float, ...] = (-7.5, 0.0, 7.5)
    # 공통 기하
    pre_standoff_m: float = 0.150
    grasp_penetration_m: float = 0.015
    width_hard_margin_m: float = 0.015  # TODO(param): 개구 >= w_hi + 마진
    floor_clearance_grasp_m: float = 0.005
    floor_clearance_pre_m: float = 0.020
    # 꼬집기(pinch) 폴백
    pinch_max_seeds: int = 8  # TODO(param)
    pinch_local_radius_m: float = 0.06  # TODO(param)
    pinch_depth_below_peak_m: float = 0.04  # TODO(param)
    # 후보 수 상한
    max_candidates: int = 160  # TODO(param)
    # 허용 오차 영역(M5 허용 오차 IK용)
    tol_roll_deg: float = 12.0  # TODO(param)
    tol_tilt_deg: float = 8.0  # TODO(param)
    tol_pos_m: float = 0.015  # TODO(param)


@dataclass
class EvaluatorConfig:
    """M4 충돌 및 불확실성 점수 평가기 파라미터."""

    uncertainty_samples_k: int = 7  # TODO(param): 폭/중심 불확실성 몬테카를로 샘플 수 K
    risk_aversion_beta: float = 1.0  # TODO(param): score = mean - beta * std
    approach_collision_margin_m: float = 0.010  # TODO(param)
    closing_collision_margin_m: float = 0.005  # TODO(param)
    body_clearance_min_m: float = 0.015
    # 소프트 점수 가중치 (모두 config 분리)
    w_wrap_ratio: float = 1.8  # TODO(param): 감싸기 깊이 비율
    w_center_align: float = 1.2  # TODO(param): 중심 일치
    w_obs_confidence: float = 0.8  # TODO(param): 관측 신뢰도
    w_approach_ease: float = 0.6  # TODO(param): 접근 용이성(수직성/여유)
    w_manipulability: float = 0.5  # TODO(param): 조작성(Reachability 사전 점수)
    w_unknown_approach_pen: float = 1.5  # TODO(param): 접근 경로 미지 영역 벌점
    w_unknown_close_pen: float = 0.5  # TODO(param): 닫힘 영역 미지 벌점
    pinch_type_penalty: float = 0.85  # TODO(param): 감싸기 대비 꼬집기 유형 패널티


@dataclass
class KinematicsConfig:
    """M5 운동학 검증 및 Reachability Map 파라미터 (M0609 기준)."""

    ik_iters: int = 70
    ik_pos_tol_m: float = 0.002
    ik_rot_tol_rad: float = 0.02
    ik_damping: float = 1e-3
    min_manipulability: float = 0.02  # TODO(param)
    wrist_singularity_deg: float = 8.0  # joint_5 특이점 최소각
    path_steps: int = 4  # pre-grasp -> grasp 직선 검증 스텝 수
    max_joint_jump_deg: float = 35.0  # 직선 구간 스텝당 최대 관절 점프(뒤집힘 방지)
    # 허용 오차 IK 샘플링
    tol_ik_samples: int = 5  # TODO(param)
    # 오프라인 Reachability Map 해상도
    rmap_x_range: Tuple[float, float] = (0.35, 1.05)  # TODO(param)
    rmap_y_range: Tuple[float, float] = (-0.55, 0.55)  # TODO(param)
    rmap_z_range: Tuple[float, float] = (0.05, 0.55)  # TODO(param)
    rmap_pos_step_m: float = 0.08  # TODO(param)
    rmap_tilt_bins_deg: Tuple[float, ...] = (0.0, 20.0, 40.0, 60.0)
    # AMR 가상 베이스 재배치 후보 오프셋 (dx, dy, dyaw_deg)
    base_align_min_ik_candidates: int = 2  # TODO(param)
    base_align_min_score: float = 0.4  # TODO(param)
    optimal_amr_dist_m: float = 0.72  # TODO(param): M0609 바닥 파지 스윗스팟


@dataclass
class ExecutorConfig:
    """M6 폐루프 실행기 및 실패 복구 파라미터."""

    replan_interval_s: float = 0.35  # TODO(param): 이동 중 실시간 재계획 주기 (~3Hz)
    hysteresis_margin: float = 0.25  # TODO(param): 새 1등 후보 교체 최소 점수차
    commit_distance_m: float = 0.30  # TODO(param): 카메라 최소거리 근접 COMMIT 시점
    verify_lift_m: float = 0.08  # TODO(param): VERIFY 소량 리프트 높이
    final_lift_m: float = 0.28  # TODO(param): 최종 리프트 높이
    max_retries: Optional[int] = None  # TODO(param): None=잡힐 때까지 계속 추적·재시도 (데모 시 필요하면 정수 상한 지정)
    blacklist_ttl_s: float = 20.0  # TODO(param): 실패 후보 블랙리스트 유지 시간
    blacklist_pos_radius_m: float = 0.06  # TODO(param)
    blacklist_theta_rad: float = 0.35  # TODO(param)
    nbv_scan_dist_m: float = 0.55  # TODO(param): 능동 관측 스캔 거리
    nbv_scan_elev_deg: float = 45.0  # TODO(param): 능동 관측 고각


@dataclass
class GraspSystemConfig:
    """전체 파지 시스템 통합 설정."""

    gripper: GripperConfig = field(default_factory=GripperConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    world: WorldModelConfig = field(default_factory=WorldModelConfig)
    hypothesis: HypothesisConfig = field(default_factory=HypothesisConfig)
    candidate: CandidateGenConfig = field(default_factory=CandidateGenConfig)
    evaluator: EvaluatorConfig = field(default_factory=EvaluatorConfig)
    kinematics: KinematicsConfig = field(default_factory=KinematicsConfig)
    executor: ExecutorConfig = field(default_factory=ExecutorConfig)
