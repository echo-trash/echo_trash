"""ROS 2 표준 조작 제어 유틸리티 (PointCloud2 언팩, JointTrajectory 빌더, TF 변환, 점군→파지 포즈).

Isaac Sim 내부 API(`omni.*`)에 전혀 의존하지 않으며, Isaac Sim 표준 브리지와
실기 두산 M0609 (`dsr_robot2` / `ros2_control`) 양쪽에서 동일하게 동작합니다.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import JointState, PointCloud2
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from echo_trash_manipulation.vision_pick.config import VisionPickConfig
from echo_trash_manipulation.vision_pick.grasp_pose_estimator import (
    build_topdown_2fgp20_rotation,
    compute_world_xy_pca,
)

# 기본 토픽·서비스 이름 상수 (ICD 표준)
TOPIC_JOINT_STATES = "/arm_robot/joint_states"
TOPIC_CONTACT_FORCES = "/arm_robot/gripper/contact_forces"
TOPIC_ARM_TRAJ = "/arm_robot/arm_controller/joint_trajectory"
TOPIC_GRIPPER_CMD = "/arm_robot/gripper_controller/commands"

TOPIC_DETECTIONS_3D = "/echo_trash/detections_3d"
TOPIC_TARGET_CLOUD = "/echo_trash/target_cloud"
SRV_PERCEPTION_TRIGGER = "/echo_trash/perception/trigger"

SRV_DETECT_TRASH = "/echo_trash/detect_trash"
SRV_PICK_AND_LOAD = "/echo_trash/pick_and_load"
SRV_STOW_ARM = "/echo_trash/stow_arm"

DEFAULT_ARM_JOINTS: Tuple[str, ...] = (
    "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"
)
DEFAULT_GRIPPER_JOINTS: Tuple[str, ...] = (
    "FingerNegativeSlide", "FingerPositiveSlide"
)


def quat_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """단위 쿼터니언 (x, y, z, w) → 3x3 회전 행렬."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def transform_stamped_to_matrix(tf_msg: TransformStamped) -> np.ndarray:
    """geometry_msgs/TransformStamped → 4x4 동차 변환 행렬."""
    t = tf_msg.transform.translation
    q = tf_msg.transform.rotation
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_rotmat(q.x, q.y, q.z, q.w)
    T[:3, 3] = [float(t.x), float(t.y), float(t.z)]
    return T


def transform_points(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    """(N, 3) 점군에 4x4 동차 변환 행렬 적용."""
    if pts.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    pts64 = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return (pts64 @ T[:3, :3].T) + T[:3, 3]


def unpack_pointcloud2_xyz(msg: PointCloud2) -> np.ndarray:
    """sensor_msgs/PointCloud2에서 (N, 3) float64 XYZ 점군 추출."""
    n_pts = int(msg.width) * int(msg.height)
    if n_pts == 0 or not msg.data:
        return np.empty((0, 3), dtype=np.float64)

    offsets: Dict[str, int] = {f.name: int(f.offset) for f in msg.fields}
    if not all(k in offsets for k in ("x", "y", "z")):
        return np.empty((0, 3), dtype=np.float64)

    step = int(msg.point_step)
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if buf.size < n_pts * step:
        n_pts = buf.size // max(step, 1)
    if n_pts == 0:
        return np.empty((0, 3), dtype=np.float64)

    raw = buf[: n_pts * step].reshape(n_pts, step)
    dt = np.dtype(">f4" if msg.is_bigendian else "<f4")
    ox, oy, oz = offsets["x"], offsets["y"], offsets["z"]
    xs = np.frombuffer(raw[:, ox : ox + 4].tobytes(), dtype=dt)
    ys = np.frombuffer(raw[:, oy : oy + 4].tobytes(), dtype=dt)
    zs = np.frombuffer(raw[:, oz : oz + 4].tobytes(), dtype=dt)
    pts = np.column_stack([xs, ys, zs]).astype(np.float64)
    valid = np.all(np.isfinite(pts), axis=1)
    return pts[valid]


def extract_joint_positions(
    msg: JointState,
    joint_names: Sequence[str],
) -> Optional[np.ndarray]:
    """JointState 메시지에서 지정된 관절 순서대로 위치 배열(rad/m) 추출."""
    name_to_idx = {name: i for i, name in enumerate(msg.name)}
    out = np.zeros(len(joint_names), dtype=np.float64)
    for k, jn in enumerate(joint_names):
        idx = name_to_idx.get(jn)
        if idx is None or idx >= len(msg.position):
            return None
        out[k] = float(msg.position[idx])
    return out


def _sec_to_duration(sec: float) -> DurationMsg:
    s = max(0.0, float(sec))
    whole = int(s)
    nsec = int(round((s - whole) * 1e9))
    if nsec >= 1_000_000_000:
        whole += 1
        nsec -= 1_000_000_000
    return DurationMsg(sec=whole, nanosec=nsec)


def build_joint_trajectory_msg(
    joint_names: Sequence[str],
    waypoints_rad: Sequence[Sequence[float]],
    vmax_rad_s: float = 0.85,
    q_start: Optional[Sequence[float]] = None,
    min_seg_s: float = 0.15,
) -> JointTrajectory:
    """관절 웨이포인트 시퀀스 → trajectory_msgs/JointTrajectory 생성."""
    traj = JointTrajectory()
    traj.joint_names = list(joint_names)
    vmax = max(0.05, float(vmax_rad_s))

    prev = np.asarray(q_start, dtype=np.float64) if q_start is not None else None
    t_acc = 0.0
    for wp in waypoints_rad:
        q = np.asarray(wp, dtype=np.float64).reshape(-1)
        if prev is not None:
            dt = max(min_seg_s, float(np.max(np.abs(q - prev))) / vmax)
        else:
            dt = min_seg_s
        t_acc += dt
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        pt.time_from_start = _sec_to_duration(t_acc)
        traj.points.append(pt)
        prev = q
    return traj


def estimate_grasp_pose_from_cloud(
    pts_base: np.ndarray,
    cfg: VisionPickConfig,
) -> Optional[Tuple[np.ndarray, float, float, np.ndarray]]:
    """base_link 기준 순수 타깃 점군에서 파지 포즈(T_grasp_in_base, yaw, width, center) 계산.

    Phase 2 원칙에 따라 인지 노드가 보낸 순수 3D 점군을 받아,
    바닥 노이즈 제거·2D PCA 주축·삽입 깊이 클램핑 등 파지 전용 연산은 조작 모듈 내부에서 수행합니다.
    """
    if pts_base.shape[0] < cfg.estimator.min_valid_points:
        return None

    # 바닥 근처 노이즈 점 제거
    z_floor_cut = cfg.estimator.floor_z_m + cfg.estimator.floor_point_margin_m
    pts = pts_base[pts_base[:, 2] >= z_floor_cut]
    if pts.shape[0] < cfg.estimator.min_valid_points:
        pts = pts_base

    # IQR 이상치 제거 (Z 기준)
    q1, q3 = np.percentile(pts[:, 2], [25.0, 75.0])
    iqr = max(1e-4, float(q3 - q1))
    inliers = (pts[:, 2] >= q1 - cfg.perception.iqr_multiplier * iqr) & (
        pts[:, 2] <= q3 + cfg.perception.iqr_multiplier * iqr
    )
    if int(np.sum(inliers)) >= cfg.estimator.min_valid_points:
        pts = pts[inliers]

    yaw_rad, w_minor_m, _l_major_m = compute_world_xy_pca(pts)
    width_m = min(
        cfg.estimator.max_gripper_open_m,
        float(w_minor_m) * cfg.estimator.width_occlusion_scale,
    )

    cx = float(np.median(pts[:, 0]))
    cy = float(np.median(pts[:, 1]))
    z_surf = float(np.percentile(pts[:, 2], cfg.estimator.z_surface_percentile))
    z_grasp = max(
        cfg.estimator.floor_z_m + cfg.estimator.finger_floor_clearance_m,
        z_surf - cfg.estimator.d_insert_m,
    )
    center = np.array([cx, cy, z_grasp], dtype=np.float64)

    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = build_topdown_2fgp20_rotation(yaw_rad)
    T_grasp[:3, 3] = center
    return T_grasp, float(yaw_rad), float(width_m), center
