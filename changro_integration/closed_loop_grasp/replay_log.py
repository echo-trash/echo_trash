"""1단계: Observation 및 시도(Attempt) 로그 기록/재생 파이프라인.

- 실제 Isaac Sim / ROS 2 데모에서 RGB-D, 마스크, 동기화 TF, 관절 상태를 디스크에 기록하고
  오프라인에서 100% 결정론적으로 재생(Replay)할 수 있다.
- seg 모델 미완성 단계에서도 합성(Mock) 깊이와 마스크로 동일 포맷 로그를 생성해
  M1~M6 전체 파이프라인을 검증할 수 있다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .interfaces import ObservationSource
from .types import CameraIntrinsicsData, Observation


class ObservationRecorder:
    """Observation 스트림을 디렉터리(.npz + meta.json)로 기록."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._frames_meta: List[Dict[str, Any]] = []

    def record(self, obs: Observation) -> int:
        idx = len(self._frames_meta)
        npz_name = f"frame_{idx:04d}.npz"
        payload: Dict[str, Any] = {
            "depth_m": obs.depth_m.astype(np.float32),
            "mask": obs.mask.astype(np.bool_),
            "T_base_cam": obs.T_base_cam.astype(np.float64),
            "joint_positions": obs.joint_positions.astype(np.float64),
        }
        if obs.rgb is not None:
            payload["rgb"] = obs.rgb.astype(np.uint8)
        if obs.T_world_base is not None:
            payload["T_world_base"] = obs.T_world_base.astype(np.float64)
        np.savez_compressed(self.output_dir / npz_name, **payload)

        self._frames_meta.append(
            {
                "index": idx,
                "file": npz_name,
                "timestamp_s": float(obs.timestamp_s),
                "tf_timestamp_s": float(obs.tf_timestamp_s) if obs.tf_timestamp_s is not None else float(obs.timestamp_s),
                "valid_pixel_ratio": float(obs.valid_pixel_ratio),
                "intrinsics": {
                    "fx": obs.intrinsics.fx,
                    "fy": obs.intrinsics.fy,
                    "cx": obs.intrinsics.cx,
                    "cy": obs.intrinsics.cy,
                    "width": obs.intrinsics.width,
                    "height": obs.intrinsics.height,
                },
            }
        )
        return idx

    def finalize(self, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        meta_path = self.output_dir / "meta.json"
        meta = {"num_frames": len(self._frames_meta), "frames": self._frames_meta}
        if extra_meta:
            meta["extra"] = extra_meta
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta_path


class ReplayObservationSource(ObservationSource):
    """디스크에 기록된 Observation 로그를 순차 재생하는 ObservationSource."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = Path(log_dir)
        meta = json.loads((self.log_dir / "meta.json").read_text(encoding="utf-8"))
        self._frames_meta: List[Dict[str, Any]] = meta["frames"]
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._frames_meta)

    def reset(self) -> None:
        self._cursor = 0

    def get_observation(self) -> Optional[Observation]:
        if self._cursor >= len(self._frames_meta):
            return None
        fm = self._frames_meta[self._cursor]
        self._cursor += 1
        data = np.load(self.log_dir / fm["file"])
        intr_d = fm["intrinsics"]
        intr = CameraIntrinsicsData(
            fx=float(intr_d["fx"]),
            fy=float(intr_d["fy"]),
            cx=float(intr_d["cx"]),
            cy=float(intr_d["cy"]),
            width=int(intr_d["width"]),
            height=int(intr_d["height"]),
        )
        return Observation(
            timestamp_s=float(fm["timestamp_s"]),
            depth_m=data["depth_m"].astype(np.float64),
            mask=data["mask"].astype(bool),
            intrinsics=intr,
            T_base_cam=data["T_base_cam"].astype(np.float64),
            joint_positions=data["joint_positions"].astype(np.float64),
            rgb=data["rgb"] if "rgb" in data else None,
            tf_timestamp_s=float(fm.get("tf_timestamp_s", fm["timestamp_s"])),
            T_world_base=data["T_world_base"].astype(np.float64) if "T_world_base" in data else None,
            valid_pixel_ratio=float(fm.get("valid_pixel_ratio", 1.0)),
        )


class AttemptLogger:
    """설계서 7장: 모든 파지 시도(가설, 후보 점수, 선택, 실패 분류)를 JSONL로 기록."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: Dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)


# ---------------------------------------------------------------------------
# 오프라인 Mock RGB-D + Mask 합성 렌더러 (seg 모델 미완성 단계용)
# ---------------------------------------------------------------------------
def look_at_optical_T(cam_pos_base: np.ndarray, target_pos_base: np.ndarray) -> np.ndarray:
    """camera_optical_frame(+Z 정면, +X 오른쪽, +Y 아래쪽)의 T_base_cam 생성."""
    z_ax = target_pos_base - cam_pos_base
    z_ax = z_ax / max(1e-8, float(np.linalg.norm(z_ax)))
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(z_ax, up))) > 0.99:
        up = np.array([1.0, 0.0, 0.0], dtype=float)
    x_ax = np.cross(z_ax, up)
    x_ax = x_ax / max(1e-8, float(np.linalg.norm(x_ax)))
    y_ax = np.cross(z_ax, x_ax)
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
    T[:3, 3] = cam_pos_base
    return T


def render_synthetic_ellipsoid_observation(
    center_base: np.ndarray,
    radii_xyz: Tuple[float, float, float],
    cam_pos_base: np.ndarray,
    timestamp_s: float,
    intrinsics: Optional[CameraIntrinsicsData] = None,
    yaw_rad: float = 0.0,
    floor_z: float = 0.0,
    noise_std_m: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Observation:
    """바닥(z=floor_z) 위에 놓인 타원체 봉투를 핀홀 Depth + Mask로 레이트레이싱 렌더링.

    - 실제 카메라와 동일하게 카메라 쪽 앞면 표면만 관측(자기 가림 완벽 모사).
    - 마스크 밖 픽셀은 바닥 평면 깊이로 채워 바닥 RANSAC까지 함께 검증 가능.
    """
    if intrinsics is None:
        intrinsics = CameraIntrinsicsData(fx=240.0, fy=240.0, cx=80.0, cy=60.0, width=160, height=120)
    H, W = intrinsics.height, intrinsics.width
    T_base_cam = look_at_optical_T(cam_pos_base, center_base)
    R_bc = T_base_cam[:3, :3]
    o_b = T_base_cam[:3, 3]

    us, vs = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    dirs_cam = np.stack([(us - intrinsics.cx) / intrinsics.fx, (vs - intrinsics.cy) / intrinsics.fy, np.ones_like(us)], axis=-1)
    # 광선 방향(base_link) — z_cam == 1 이므로 t_ray == depth_z_cam
    dirs_b = dirs_cam @ R_bc.T

    # 1) 바닥 평면(z = floor_z) 교차
    denom_f = dirs_b[..., 2]
    t_floor = np.where(denom_f < -1e-5, (floor_z - o_b[2]) / np.where(np.abs(denom_f) < 1e-5, -1.0, denom_f), np.inf)
    t_floor = np.where(t_floor > 0.05, t_floor, np.inf)

    # 2) 회전된 타원체 교차: || S^-1 R_yaw^T (o_b + t*d - c) ||^2 = 1
    cy, sy = np.cos(-yaw_rad), np.sin(-yaw_rad)
    Rz_inv = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    inv_r = np.array([1.0 / radii_xyz[0], 1.0 / radii_xyz[1], 1.0 / radii_xyz[2]], dtype=float)
    o_loc = ((o_b - center_base) @ Rz_inv.T) * inv_r
    d_loc = (dirs_b @ Rz_inv.T) * inv_r

    A = np.sum(d_loc * d_loc, axis=-1)
    B = 2.0 * np.sum(o_loc * d_loc, axis=-1)
    C = float(np.sum(o_loc * o_loc) - 1.0)
    disc = B * B - 4.0 * A * C
    hit = disc >= 0.0
    sqrt_d = np.sqrt(np.maximum(disc, 0.0))
    t_obj = np.where(hit, (-B - sqrt_d) / (2.0 * np.maximum(A, 1e-12)), np.inf)
    t_obj = np.where(t_obj > 0.05, t_obj, np.inf)

    # 앞면 z-버퍼 비교
    obj_front = t_obj < t_floor
    depth_m = np.where(obj_front, t_obj, t_floor)
    mask = obj_front & np.isfinite(depth_m)

    if noise_std_m > 0.0:
        g = rng if rng is not None else np.random.default_rng(0)
        valid = np.isfinite(depth_m)
        depth_m = depth_m.copy()
        depth_m[valid] += g.normal(0.0, noise_std_m, size=int(np.sum(valid)))

    valid_ratio = float(np.mean(np.isfinite(depth_m[mask]))) if np.any(mask) else 0.0
    return Observation(
        timestamp_s=timestamp_s,
        depth_m=depth_m,
        mask=mask,
        intrinsics=intrinsics,
        T_base_cam=T_base_cam,
        joint_positions=np.zeros(6, dtype=float),
        tf_timestamp_s=timestamp_s,
        valid_pixel_ratio=valid_ratio,
    )
