"""RGB-D 동기화 링 버퍼 · 순수 3D 역투영 · ROS 2 표준 메시지 빌더.

모듈 경계 원칙:
- 인지 모듈(`echo_trash_perception`)은 순수 세그멘테이션 + 1:1 Depth 역투영 + TF 변환 +
  표준 ROS 2 메시지(`vision_msgs/Detection3DArray`, `sensor_msgs/PointCloud2`) 생성까지만 담당한다.
- 파지 전용 정제(차체 3D 필터 · 바닥 제거 · Z-IQR · minAreaRect · 2D PCA · P75 깊이)는
  `echo_trash_manipulation`에서 수행하도록 경계를 엄격히 분리한다.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class SyncedFrame:
    """동일 타임스탬프로 동기화된 단일 RGB-D + CameraInfo 스냅샷."""

    stamp: object               # builtin_interfaces.msg.Time
    stamp_ns: int
    frame_id: str
    bgr: np.ndarray             # (H, W, 3) uint8 BGR
    depth_m: np.ndarray         # (H, W) float32 meters
    K: Tuple[float, float, float, float]  # (fx, fy, cx, cy)
    recv_monotonic_s: float = 0.0


class SyncedFrameBuffer:
    """스레드 안전 동기화 RGB-D 링 버퍼."""

    def __init__(self, maxlen: int = 10) -> None:
        self._lock = threading.Lock()
        self._buf: deque[SyncedFrame] = deque(maxlen=max(1, int(maxlen)))

    def push(self, frame: SyncedFrame) -> None:
        with self._lock:
            self._buf.append(frame)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def latest(self, require_after_s: Optional[float] = None) -> Optional[SyncedFrame]:
        with self._lock:
            if not self._buf:
                return None
            f = self._buf[-1]
            if require_after_s is not None and f.recv_monotonic_s < require_after_s:
                return None
            return f

    def latest_n(self, n: int = 3) -> List[SyncedFrame]:
        with self._lock:
            if not self._buf:
                return []
            k = max(1, min(int(n), len(self._buf)))
            return list(self._buf)[-k:]


def stamp_to_ns(stamp) -> int:
    """`builtin_interfaces/Time` → 정수 나노초."""
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def quat_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """단위 쿼터니언 `(x, y, z, w)` → 3×3 회전 행렬."""
    n = float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def transform_stamped_to_matrix(tf_msg) -> np.ndarray:
    """`geometry_msgs/TransformStamped` → 4×4 동차 변환 행렬 `T_target_source`."""
    t = tf_msg.transform.translation
    q = tf_msg.transform.rotation
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_rotmat(q.x, q.y, q.z, q.w)
    T[:3, 3] = [float(t.x), float(t.y), float(t.z)]
    return T


def mask_depth_to_points_3d(
    mask_bin: np.ndarray,
    depth_m: np.ndarray,
    K: Tuple[float, float, float, float],
    T_target_cam: Optional[np.ndarray] = None,
    min_depth_m: float = 0.05,
    max_depth_m: float = 5.0,
) -> np.ndarray:
    """2D 이진 마스크 + 1:1 정렬 Depth → 표준 광학 좌표계(+Z 전방) 3D 역투영 & 선택적 TF 변환.

    파지 전용 보정(BIAS_CORR_M, complete_back, 차체 필터 등)은 일절 적용하지 않는다.
    """
    vs, us = np.nonzero(mask_bin)
    if len(vs) == 0:
        return np.empty((0, 3), dtype=np.float32)

    d = depth_m[vs, us].astype(np.float64)
    valid = np.isfinite(d) & (d >= min_depth_m) & (d <= max_depth_m)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32)

    fx, fy, cx, cy = K
    z = d[valid]
    u = us[valid].astype(np.float64)
    v = vs[valid].astype(np.float64)
    # 표준 ROS optical frame: +X right, +Y down, +Z forward
    pts_cam = np.column_stack([(u - cx) / fx * z, (v - cy) / fy * z, z])

    if T_target_cam is not None:
        T = np.asarray(T_target_cam, dtype=np.float64).reshape(4, 4)
        pts_out = (pts_cam @ T[:3, :3].T) + T[:3, 3]
    else:
        pts_out = pts_cam
    return pts_out.astype(np.float32)


def build_pointcloud2(points_xyz: np.ndarray, header) -> "PointCloud2":
    """(N, 3) float32 점군 → ROS 2 표준 `sensor_msgs/msg/PointCloud2`."""
    from sensor_msgs.msg import PointCloud2, PointField

    pts = np.ascontiguousarray(np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3))
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.is_dense = True
    msg.is_bigendian = False
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.point_step = 12
    msg.row_step = 12 * int(pts.shape[0])
    msg.data = pts.tobytes()
    return msg


def build_detection3d(
    class_name: str,
    score: float,
    points_xyz: np.ndarray,
    header,
    det_id: str = "0",
) -> "Detection3D":
    """순수 3D 점군 요약(중앙값 중심 + 외곽 크기) → `vision_msgs/msg/Detection3D`."""
    from vision_msgs.msg import Detection3D, ObjectHypothesisWithPose

    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    det = Detection3D()
    det.header = header
    det.id = str(det_id)

    hyp = ObjectHypothesisWithPose()
    hyp.hypothesis.class_id = str(class_name)
    hyp.hypothesis.score = float(score)
    det.results.append(hyp)

    if len(pts) > 0:
        center = np.median(pts, axis=0)
        span = np.max(pts, axis=0) - np.min(pts, axis=0)
        det.bbox.center.position.x = float(center[0])
        det.bbox.center.position.y = float(center[1])
        det.bbox.center.position.z = float(center[2])
        det.bbox.center.orientation.w = 1.0
        det.bbox.size.x = float(span[0])
        det.bbox.size.y = float(span[1])
        det.bbox.size.z = float(span[2])
    return det


def build_detection3d_array(detections: Sequence["Detection3D"], header) -> "Detection3DArray":
    """`Detection3D` 리스트 → `vision_msgs/msg/Detection3DArray`."""
    from vision_msgs.msg import Detection3DArray

    arr = Detection3DArray()
    arr.header = header
    arr.detections = list(detections)
    return arr
