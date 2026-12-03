"""M3: grasp_pose_estimator — 3D 변환, 월드 XY 2D PCA, Z 클램핑, 다중 프레임 융합 (Algo 2).

핵심 알고리즘 (파지_알고리즘_포함.md Algo 2):
1. 좌표 변환 체인:
   - P_world = T_world_cam_opt @ P_opt (단, T_world_cam_opt = T_world_cam_usd @ R_usd_from_opt)
   - P_base  = inv(T_world_base) @ P_world
2. 파지 위치 (x_g, y_g, z_g):
   - x_g, y_g = median(P_world[:, :2])
   - z_surface = percentile(P_world[:, 2], 75%)
   - z_g = max(z_surface - d_insert, z_floor + d_finger_clearance)
3. 월드 XY 평면 투영 2D PCA:
   - 최소 고유값 고유벡터 v_minor = 단축(2FGP20 평행 그리퍼 조 닫힘 방향)
   - yaw = atan2(v_minor_y, v_minor_x), [-pi/2, pi/2] 정규화
   - 2FGP20 Housing 로컬 축 매핑:
     * +X_housing = 접근축 = [0, 0, -1]^T (월드 바닥 방향)
     * +Y_housing = 조 닫힘축 = [cos(yaw), sin(yaw), 0]^T
     * +Z_housing = X_housing x Y_housing (오른손 좌표계 완성)
4. 다중 프레임 시간 융합 (N=5):
   - 위치: 축별 중앙값 (np.median), 표준편차 > max_pos_std_m(0.015m)이면 실패 반환
   - pi-주기 Yaw: 원형 평균 0.5 * atan2(mean(sin(2*yaws)), mean(cos(2*yaws)))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from .config import EstimatorConfig, RobotGeometryConfig
from .perception_yolo import SegmentationResult
from .sensor_interface import SensorFrame
from .transforms import invert_se3, rotmat_to_quat_wxyz, transform_points


@dataclass
class GraspEstimate:
    """M3 출력 스키마: 6-DoF Top-Down 파지 추정 결과 (프레임·쿼터니언 순서 명시)."""

    pos_world_m: np.ndarray        # (3,) float64 월드 기준 파지 중심(TCP) [x_g, y_g, z_g] (m)
    pos_base_m: np.ndarray         # (3,) float64 AMR base_link 기준 파지 중심(TCP) (m)
    pos_arm_m: np.ndarray          # (3,) float64 arm_base_link 기준 파지 중심(TCP) (m)
    yaw_world_rad: float           # 월드 XY 평면 단축(조 닫힘 방향) 각도, [-pi/2, pi/2] (rad)
    quat_wxyz_world: np.ndarray    # (4,) float64 [w, x, y, z] 월드 기준 2FGP20 Housing 자세
    T_world_tcp: np.ndarray        # (4, 4) float64 월드 기준 TCP 포즈 (회전=Housing, 위치=TCP)
    T_base_tcp: np.ndarray         # (4, 4) float64 AMR base_link 기준 TCP 포즈
    T_arm_tcp: np.ndarray          # (4, 4) float64 arm_base_link 기준 TCP 포즈
    z_surface_m: float             # 추정 물체 윗면 높이 (75 백분위수, m)
    width_minor_m: float           # 단축 추정 폭 (m)
    length_major_m: float          # 장축 추정 길이 (m)
    num_valid_pts: int             # 추정에 사용된 3D 점 개수
    std_pos_world_m: np.ndarray    # (3,) float64 다중 프레임 위치 표준편차 (단일 프레임은 0)
    is_stable: bool                # 표준편차 임계치(<= max_pos_std_m) 통과 여부


def normalize_pi_yaw(yaw_rad: float) -> float:
    """대칭 평행 그리퍼용 pi-주기 각도를 [-pi/2, pi/2] 범위로 정규화."""
    y = (float(yaw_rad) + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    return float(y)


def circular_mean_pi_yaw(yaws_rad: List[float]) -> float:
    """pi-주기 각도들의 원형 평균: 0.5 * atan2(mean(sin(2*y)), mean(cos(2*y)))."""
    arr = np.asarray(yaws_rad, dtype=np.float64)
    s = float(np.mean(np.sin(2.0 * arr)))
    c = float(np.mean(np.cos(2.0 * arr)))
    return normalize_pi_yaw(0.5 * float(np.arctan2(s, c)))


def build_topdown_2fgp20_rotation(yaw_world_rad: float) -> np.ndarray:
    """2FGP20 Housing 기준 Top-Down 회전 행렬 구성.

    2FGP20 Housing 로컬 축 규약:
    - +X_housing: 핑거 끝 전방 (접근축) -> 월드 [0, 0, -1] (바닥 수직 하향)
    - +Y_housing: 핑거 슬라이드 닫힘축 -> 월드 [cos(yaw), sin(yaw), 0] (물체 단축)
    - +Z_housing: X_housing x Y_housing (오른손 좌표계 완성, det = +1)
    """
    x_ax = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    y_ax = np.array([np.cos(yaw_world_rad), np.sin(yaw_world_rad), 0.0], dtype=np.float64)
    y_ax /= max(float(np.linalg.norm(y_ax)), 1e-12)
    z_ax = np.cross(x_ax, y_ax)
    z_ax /= max(float(np.linalg.norm(z_ax)), 1e-12)
    R = np.column_stack([x_ax, y_ax, z_ax])
    return R


def build_pitched_2fgp20_rotation(
    approach_dir: np.ndarray,
    closing_hint_xy: np.ndarray,
) -> Optional[np.ndarray]:
    """임의 경사 접근축(+X)과 닫힘 방향 힌트(Y)로 D455(+Z)가 위를 향하는 Housing 회전행렬 생성."""
    ax = np.asarray(approach_dir, dtype=np.float64).reshape(3)
    an = float(np.linalg.norm(ax))
    if an < 1e-8:
        return None
    x_ax = ax / an

    ch = np.asarray(closing_hint_xy, dtype=np.float64).reshape(3)
    y_ax = ch - float(np.dot(ch, x_ax)) * x_ax
    yn = float(np.linalg.norm(y_ax))
    if yn < 1e-4:
        return None
    y_ax = y_ax / yn
    z_ax = np.cross(x_ax, y_ax)
    zn = float(np.linalg.norm(z_ax))
    if zn < 1e-6:
        return None
    z_ax = z_ax / zn
    # 2FGP20 180° 대칭성 활용: 손목 D455(+Z)가 항상 위쪽 반구(z >= 0)를 향하도록 부호 고정
    if z_ax[2] < 0.0:
        y_ax = -y_ax
        z_ax = -z_ax
    return np.column_stack([x_ax, y_ax, z_ax])


def compute_world_xy_pca(pts_world: np.ndarray) -> Tuple[float, float, float]:
    """월드 XY 평면 투영 2D PCA -> (단축 yaw_rad [-pi/2, pi/2], 단축 폭 m, 장축 길이 m)."""
    xy = pts_world[:, :2]
    center = np.mean(xy, axis=0)
    centered = xy - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh는 오름차순 반환 -> index 0 = 최소 고유값(단축), index 1 = 최대 고유값(장축)
    v_minor = eigvecs[:, 0]
    v_major = eigvecs[:, 1]
    yaw = normalize_pi_yaw(float(np.arctan2(v_minor[1], v_minor[0])))

    proj_minor = centered @ v_minor
    proj_major = centered @ v_major
    width_minor = float(np.percentile(proj_minor, 95.0) - np.percentile(proj_minor, 5.0))
    length_major = float(np.percentile(proj_major, 95.0) - np.percentile(proj_major, 5.0))
    return yaw, width_minor, length_major


def filter_out_robot_self_points(
    pts_base: np.ndarray,
    robot_cfg: RobotGeometryConfig,
    margin_m: float = 0.025,
) -> np.ndarray:
    """3D Self-Body Filter: base_link 기준 AMR 차체·2-박스 상판(+여유) 내부 점군을 자동 제거.

    YOLO가 검은색 AMR 앞 범퍼/바퀴를 쓰레기봉투로 오탐해도 3D 공간에서 100% 차단한다.
    """
    if len(pts_base) == 0:
        return np.zeros((0,), dtype=bool)

    boxes = (
        (robot_cfg.chassis_aabb_min, robot_cfg.chassis_aabb_max),
        (robot_cfg.stand_box1_min, robot_cfg.stand_box1_max),
        (robot_cfg.stand_box2_min, robot_cfg.stand_box2_max),
    )
    in_robot = np.zeros(len(pts_base), dtype=bool)
    for lo, hi in boxes:
        in_box = (
            (pts_base[:, 0] >= lo[0] - margin_m) & (pts_base[:, 0] <= hi[0] + margin_m) &
            (pts_base[:, 1] >= lo[1] - margin_m) & (pts_base[:, 1] <= hi[1] + margin_m) &
            (pts_base[:, 2] >= lo[2] - margin_m) & (pts_base[:, 2] <= hi[2] + margin_m)
        )
        in_robot |= in_box
    return ~in_robot


def estimate_grasp_single_frame(
    frame: SensorFrame,
    seg: SegmentationResult,
    T_world_arm_base: np.ndarray,
    cfg: EstimatorConfig,
    robot_cfg: Optional[RobotGeometryConfig] = None,
) -> Optional[GraspEstimate]:
    """단일 정지 프레임의 SegmentationResult -> 6-DoF Top-Down 파지 추정."""
    pts_world = transform_points(frame.T_world_cam_opt, seg.pts_opt)
    # 1) 3D Self-Body Filter (로봇 차체/상판 오탐 점군 제거)
    if robot_cfg is not None:
        pts_base_all = transform_points(frame.T_base_cam_opt, seg.pts_opt)
        keep_non_robot = filter_out_robot_self_points(pts_base_all, robot_cfg)
        pts_world = pts_world[keep_non_robot]

    # 2) 바닥면 노이즈 점 제거
    above_floor = pts_world[:, 2] >= (cfg.floor_z_m + cfg.floor_point_margin_m)
    pts_obj = pts_world[above_floor]
    if len(pts_obj) < cfg.min_valid_points:
        return None

    # 월드 Z 기준 IQR 2차 정제
    z_vals = pts_obj[:, 2]
    q1, q3 = np.percentile(z_vals, [25.0, 75.0])
    iqr = max(float(q3 - q1), 1e-4)
    keep = (z_vals >= q1 - 1.5 * iqr) & (z_vals <= q3 + 1.5 * iqr)
    if int(np.sum(keep)) >= cfg.min_valid_points:
        pts_obj = pts_obj[keep]

    # Algo 2-2: 파지 위치 (x_g, y_g, z_g)
    if cfg.use_min_area_rect_center and len(pts_obj) >= 10:
        import cv2
        xy32 = (pts_obj[:, :2] * 1000.0).astype(np.float32)  # mm 스케일로 minAreaRect 수치 안정화
        rect = cv2.minAreaRect(xy32)
        x_g = float(rect[0][0]) / 1000.0
        y_g = float(rect[0][1]) / 1000.0
    else:
        x_g = float(np.median(pts_obj[:, 0]))
        y_g = float(np.median(pts_obj[:, 1]))
    z_surface = float(np.percentile(pts_obj[:, 2], cfg.z_surface_percentile))
    z_g = max(z_surface - cfg.d_insert_m, cfg.floor_z_m + cfg.finger_floor_clearance_m)
    pos_world = np.array([x_g, y_g, z_g], dtype=np.float64)

    # Algo 2-3: 월드 XY 2D PCA -> 단축 Yaw 및 2FGP20 Top-Down 자세
    yaw_world, width_minor, length_major = compute_world_xy_pca(pts_obj)
    width_minor = float(width_minor * cfg.width_occlusion_scale)
    R_world_housing = build_topdown_2fgp20_rotation(yaw_world)

    T_world_tcp = np.eye(4, dtype=np.float64)
    T_world_tcp[:3, :3] = R_world_housing
    T_world_tcp[:3, 3] = pos_world

    T_base_tcp = invert_se3(frame.T_world_base) @ T_world_tcp
    T_arm_tcp = invert_se3(T_world_arm_base) @ T_world_tcp

    return GraspEstimate(
        pos_world_m=pos_world,
        pos_base_m=T_base_tcp[:3, 3].copy(),
        pos_arm_m=T_arm_tcp[:3, 3].copy(),
        yaw_world_rad=yaw_world,
        quat_wxyz_world=rotmat_to_quat_wxyz(R_world_housing),
        T_world_tcp=T_world_tcp,
        T_base_tcp=T_base_tcp,
        T_arm_tcp=T_arm_tcp,
        z_surface_m=z_surface,
        width_minor_m=width_minor,
        length_major_m=length_major,
        num_valid_pts=int(len(pts_obj)),
        std_pos_world_m=np.zeros(3, dtype=np.float64),
        is_stable=True,
    )


def fuse_multiframe_estimates(
    estimates: List[GraspEstimate],
    T_world_base: np.ndarray,
    T_world_arm_base: np.ndarray,
    cfg: EstimatorConfig,
) -> Optional[GraspEstimate]:
    """Algo 2-4: 다중 프레임(N=3~5) 중앙값 위치 + pi-주기 원형 평균 Yaw 융합 및 분산 검사."""
    if not estimates:
        return None

    positions = np.stack([e.pos_world_m for e in estimates], axis=0)
    pos_med = np.median(positions, axis=0)
    pos_std = np.std(positions, axis=0)
    is_stable = bool(np.max(pos_std) <= cfg.max_pos_std_m)

    yaw_final = circular_mean_pi_yaw([e.yaw_world_rad for e in estimates])
    R_world_housing = build_topdown_2fgp20_rotation(yaw_final)

    T_world_tcp = np.eye(4, dtype=np.float64)
    T_world_tcp[:3, :3] = R_world_housing
    T_world_tcp[:3, 3] = pos_med

    T_base_tcp = invert_se3(T_world_base) @ T_world_tcp
    T_arm_tcp = invert_se3(T_world_arm_base) @ T_world_tcp

    return GraspEstimate(
        pos_world_m=pos_med,
        pos_base_m=T_base_tcp[:3, 3].copy(),
        pos_arm_m=T_arm_tcp[:3, 3].copy(),
        yaw_world_rad=yaw_final,
        quat_wxyz_world=rotmat_to_quat_wxyz(R_world_housing),
        T_world_tcp=T_world_tcp,
        T_base_tcp=T_base_tcp,
        T_arm_tcp=T_arm_tcp,
        z_surface_m=float(np.median([e.z_surface_m for e in estimates])),
        width_minor_m=float(np.median([e.width_minor_m for e in estimates])),
        length_major_m=float(np.median([e.length_major_m for e in estimates])),
        num_valid_pts=int(np.median([e.num_valid_pts for e in estimates])),
        std_pos_world_m=pos_std,
        is_stable=is_stable,
    )
