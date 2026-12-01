"""좌표계 및 쿼터니언 변환 유틸리티.

규약 (전 모듈 공통):
- 길이 단위: m, 각도 단위: rad
- 표준 동차 변환 행렬: 4x4 float64, 열벡터 기준 (p_A = T_A_B @ p_B)
- 표준 쿼터니언 순서: `quat_wxyz` = [w, x, y, z] (Isaac Sim USD Gf.Quatd와 동일)
  * PhysX Tensor API (`get_transforms`, `get_link_transforms`) 및 scipy는 `quat_xyzw` = [x, y, z, w]이므로
    반드시 `quat_xyzw_to_wxyz()` / `quat_wxyz_to_xyzw()`로 경계에서 명시 변환한다.
- 카메라 프레임 규약:
  * USD Camera Frame (`cam_usd`): +X 우측, +Y 상단, -Z 전방 (광축 = -Z)
  * OpenCV / ROS Optical Frame (`cam_opt`): +X 우측, +Y 하단, +Z 전방 (광축 = +Z)
  * 변환 관계: `R_usd_from_opt = diag(+1, -1, -1)` (자기 자신이 역행렬, det = +1)
"""

from __future__ import annotations

from typing import Tuple
import numpy as np

# USD Camera(+X right, +Y up, -Z forward) <-> Optical(+X right, +Y down, +Z forward)
R_USD_FROM_OPT: np.ndarray = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def quat_xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    """[x, y, z, w] -> [w, x, y, z] 변환."""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def quat_wxyz_to_xyzw(quat_wxyz: np.ndarray) -> np.ndarray:
    """[w, x, y, z] -> [x, y, z, w] 변환."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """정규화된 쿼터니언 [w, x, y, z] -> 3x3 회전 행렬."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """3x3 회전 행렬 -> 정규화된 쿼터니언 [w, x, y, z] (w >= 0 부호 통일)."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    if q[0] < 0.0:
        q = -q
    return q


def pose_wxyz_to_mat(pos_m: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    """(위치 [x,y,z] m, 쿼터니언 [w,x,y,z]) -> 4x4 동차 변환 행렬."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_wxyz_to_rotmat(quat_wxyz)
    T[:3, 3] = np.asarray(pos_m, dtype=np.float64).reshape(3)
    return T


def physx_pose7_xyzw_to_mat(pose7_xyzw: np.ndarray) -> np.ndarray:
    """PhysX Tensor pose [x, y, z, qx, qy, qz, qw] -> 4x4 동차 변환 행렬."""
    p = np.asarray(pose7_xyzw, dtype=np.float64).reshape(7)
    return pose_wxyz_to_mat(p[:3], quat_xyzw_to_wxyz(p[3:7]))


def gf_matrix4d_to_np(gf_mat) -> np.ndarray:
    """USD Gf.Matrix4d (행벡터 기준) -> 열벡터 기준 4x4 동차 변환 행렬."""
    return np.array(gf_mat, dtype=np.float64).T


def usd_cam_pose_to_optical(T_parent_cam_usd: np.ndarray) -> np.ndarray:
    """USD 카메라 포즈(T_parent_cam_usd) -> OpenCV/ROS Optical 포즈(T_parent_cam_opt)."""
    T = np.asarray(T_parent_cam_usd, dtype=np.float64).copy()
    T[:3, :3] = T[:3, :3] @ R_USD_FROM_OPT
    return T


def optical_cam_pose_to_usd(T_parent_cam_opt: np.ndarray) -> np.ndarray:
    """OpenCV/ROS Optical 포즈(T_parent_cam_opt) -> USD 카메라 포즈(T_parent_cam_usd)."""
    T = np.asarray(T_parent_cam_opt, dtype=np.float64).copy()
    T[:3, :3] = T[:3, :3] @ R_USD_FROM_OPT
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    """4x4 강체 변환 행렬의 고속·수치안정 역행렬."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ t
    return inv


def transform_points(T_dst_src: np.ndarray, pts_src: np.ndarray) -> np.ndarray:
    """3D 점군 (N, 3)을 src 프레임에서 dst 프레임으로 변환."""
    pts = np.asarray(pts_src, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return pts.copy()
    R = T_dst_src[:3, :3]
    t = T_dst_src[:3, 3]
    return (pts @ R.T) + t


def intrinsics_from_usd_camera(
    focal_length_mm: float,
    horiz_aperture_mm: float,
    vert_aperture_mm: float,
    width_px: int,
    height_px: int,
) -> np.ndarray:
    """USD Camera 속성(mm) + 해상도(px) -> 핀홀 내부 파라미터 행렬 K (3x3)."""
    fx = float(focal_length_mm) / float(horiz_aperture_mm) * float(width_px)
    # Isaac Sim Replicator는 horizontal aperture와 이미지 종횡비로 수직 화각을 맞추므로
    # 정사각 픽셀(fx == fy)과 vert_aperture 비율이 일치하는지 확인하되 표준 핀홀 공식 사용
    fy = float(focal_length_mm) / float(vert_aperture_mm) * float(height_px)
    # Isaac Sim 기본(horizontal aperture 기준 aspect fit) 정합:
    # horizontal_aperture * (H/W)가 실제 유효 vertical_aperture로 렌더됨
    eff_v_ap = float(horiz_aperture_mm) * (float(height_px) / float(width_px))
    fy = float(focal_length_mm) / eff_v_ap * float(height_px)
    cx = float(width_px) * 0.5
    cy = float(height_px) * 0.5
    return np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def backproject_depth_to_optical(
    depth_m: np.ndarray,
    K: np.ndarray,
    mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aligned Depth 맵(H, W) + K(3, 3) -> Optical 프레임 3D 점군 (N, 3) + (u, v) 인덱스.

    Optical 프레임 규약: +X 우측, +Y 하단, +Z 전방 (depth_m == Z).
    """
    H, W = depth_m.shape
    if mask is None:
        vs, us = np.nonzero(np.isfinite(depth_m) & (depth_m > 0.0))
    else:
        vs, us = np.nonzero(mask & np.isfinite(depth_m) & (depth_m > 0.0))

    if len(us) == 0:
        return np.zeros((0, 3), dtype=np.float64), us, vs

    z = depth_m[vs, us].astype(np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (us.astype(np.float64) - cx) * z / fx
    y = (vs.astype(np.float64) - cy) * z / fy
    pts_opt = np.stack([x, y, z], axis=-1)
    return pts_opt, us, vs
