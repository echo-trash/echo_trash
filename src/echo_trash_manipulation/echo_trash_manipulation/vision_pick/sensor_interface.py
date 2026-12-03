"""M1: sensor_interface — 손목 D455 RGB + Aligned Depth + 정지 촬영 + 카메라 TF 취득.

핵심 설계:
1. RGB-Depth 1:1 정합(Aligned Depth):
   - Isaac Sim의 `Camera_OmniVision_OV9782_Color` 단일 RenderProduct에
     `rgb` + `distance_to_image_plane` 어노테이터를 동시 바인딩하여 시차(Parallax) 오차 0 px 확보.
2. 유효 깊이 필터링:
   - `NaN`, `Inf`, `depth <= min_depth_m (0.52m)`, `depth >= max_depth_m (4.0m)` 모두 무효 처리.
3. 정지 촬영(Stop-and-Capture):
   - 베이스 및 로봇팔 관절 속도가 0으로 안정화된 시점에만 프레임을 취득.
4. 정합 시각화 검증:
   - RGB Canny 엣지(초록) + Depth Canny 엣지(빨강) 오버레이 이미지 저장 유틸리티 제공.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from .config import CameraConfig, RobotGeometryConfig
from .transforms import (
    gf_matrix4d_to_np,
    intrinsics_from_usd_camera,
    invert_se3,
    physx_pose7_xyzw_to_mat,
    usd_cam_pose_to_optical,
)


@dataclass
class SensorFrame:
    """M1 출력 스키마: 정지 시점에 동기화된 RGB + Aligned Depth + 카메라 TF."""

    rgb_u8: np.ndarray            # (H, W, 3) uint8 RGB
    depth_m: np.ndarray           # (H, W) float32 Aligned Depth (m, 무효 픽셀은 NaN)
    valid_mask: np.ndarray        # (H, W) bool 유효 깊이 마스크 (min_depth_m < d < max_depth_m)
    valid_ratio: float            # 전체 픽셀 중 유효 깊이 비율 [0.0, 1.0]
    K: np.ndarray                 # (3, 3) float64 핀홀 내부 파라미터
    T_world_cam_opt: np.ndarray   # (4, 4) float64 월드 기준 Optical 카메라 포즈
    T_base_cam_opt: np.ndarray    # (4, 4) float64 AMR base_link 기준 Optical 카메라 포즈
    T_world_base: np.ndarray      # (4, 4) float64 월드 기준 AMR base_link 포즈
    timestamp_s: float            # 시뮬레이션 타임스탬프 (s)


def filter_valid_depth(
    raw_depth_m: np.ndarray,
    min_depth_m: float = 0.52,
    max_depth_m: float = 4.00,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """D455 유효 깊이 필터링: NaN/Inf/Min-Z 이하/Max-Z 이상을 모두 무효(NaN) 처리."""
    d = np.asarray(raw_depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > float(min_depth_m)) & (d < float(max_depth_m))
    filtered = np.where(valid, d, np.nan).astype(np.float32)
    valid_ratio = float(np.mean(valid)) if valid.size > 0 else 0.0
    return filtered, valid, valid_ratio


def make_alignment_overlay_image(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    save_path: Optional[str | Path] = None,
) -> np.ndarray:
    """RGB 엣지(초록)와 Depth 엣지(빨강)를 원본 RGB 위에 오버레이해 정합 오차 육안 검증.

    겹치는 엣지는 노란색으로 표시된다.
    """
    import cv2

    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    rgb_edges = cv2.Canny(gray, 60, 150)

    # 유효 깊이 구간을 [0, 255]로 정규화해 Depth 불연속 엣지 추출
    d_vis = np.zeros(depth_m.shape, dtype=np.uint8)
    if np.any(valid_mask):
        vals = depth_m[valid_mask]
        lo = float(np.percentile(vals, 2.0))
        hi = float(np.percentile(vals, 98.0))
        span = max(hi - lo, 1e-3)
        norm = np.clip((depth_m - lo) / span, 0.0, 1.0)
        d_vis[valid_mask] = (norm[valid_mask] * 255.0).astype(np.uint8)
    depth_edges = cv2.Canny(d_vis, 35, 100)

    overlay = (rgb_u8.astype(np.float32) * 0.65).astype(np.uint8)
    # RGB edge -> Green, Depth edge -> Red, Both -> Yellow
    overlay[rgb_edges > 0, 1] = 255
    overlay[depth_edges > 0, 0] = 255

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return overlay


class IsaacD455SensorInterface:
    """Isaac Sim Replicator 기반 손목 D455 Aligned RGB-D 취득기."""

    def __init__(
        self,
        cam_cfg: CameraConfig,
        robot_cfg: RobotGeometryConfig,
    ) -> None:
        self.cam_cfg = cam_cfg
        self.robot_cfg = robot_cfg
        self._rp = None
        self._rgb_annot = None
        self._depth_annot = None
        self._K: Optional[np.ndarray] = None

    def initialize(self) -> np.ndarray:
        """RenderProduct 및 rgb + distance_to_image_plane 어노테이터 초기화, K 반환."""
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom

        st = omni.usd.get_context().get_stage()
        cam_prim = st.GetPrimAtPath(self.cam_cfg.color_prim_path)
        if not cam_prim.IsValid():
            raise RuntimeError(f"D455 Color Prim을 찾을 수 없습니다: {self.cam_cfg.color_prim_path}")

        cam = UsdGeom.Camera(cam_prim)
        focal = float(cam.GetFocalLengthAttr().Get())
        h_ap = float(cam.GetHorizontalApertureAttr().Get())
        v_ap = float(cam.GetVerticalApertureAttr().Get())
        w, h = self.cam_cfg.resolution
        self._K = intrinsics_from_usd_camera(focal, h_ap, v_ap, w, h)

        self._rp = rep.create.render_product(self.cam_cfg.color_prim_path, (w, h))
        self._rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self._depth_annot = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        self._rgb_annot.attach([self._rp])
        self._depth_annot.attach([self._rp])
        return self._K.copy()

    def is_robot_stationary(self, articulation_view) -> Tuple[bool, float, float]:
        """로봇 베이스 선속도와 팔 조인트 최대 각속도가 정지 기준 이하인지 검사."""
        dof_vel = np.asarray(articulation_view.get_dof_velocities(), dtype=np.float64).reshape(-1)
        dofs = list(articulation_view.shared_metatype.dof_names)
        arm_idx = [dofs.index(j) for j in self.robot_cfg.arm_joints if j in dofs]
        max_jvel = float(np.max(np.abs(dof_vel[arm_idx]))) if arm_idx else 0.0

        root_vel = np.asarray(articulation_view.get_root_velocities(), dtype=np.float64).reshape(-1)
        base_lin = float(np.linalg.norm(root_vel[:3])) if len(root_vel) >= 3 else 0.0
        base_ang = float(np.linalg.norm(root_vel[3:6])) if len(root_vel) >= 6 else 0.0
        base_speed = max(base_lin, base_ang)

        ok = (
            max_jvel <= self.cam_cfg.max_joint_vel_for_capture_rad_s
            and base_speed <= self.cam_cfg.max_base_vel_for_capture_m_s
        )
        return ok, max_jvel, base_speed

    def capture(self, articulation_view=None) -> SensorFrame:
        """현재 정지 시점의 RGB + Aligned Depth + Optical TF를 취득."""
        import omni.timeline
        import omni.usd
        from pxr import UsdGeom

        if self._rgb_annot is None or self._depth_annot is None or self._K is None:
            self.initialize()

        rgba = np.asarray(self._rgb_annot.get_data())
        raw_depth = np.asarray(self._depth_annot.get_data())
        if rgba.size == 0 or raw_depth.size == 0:
            raise RuntimeError("Replicator 프레임 데이터가 비어 있습니다 (렌더 스텝 부족).")

        rgb_u8 = rgba[:, :, :3].astype(np.uint8)
        depth_m, valid_mask, valid_ratio = filter_valid_depth(
            raw_depth, self.cam_cfg.min_depth_m, self.cam_cfg.max_depth_m
        )

        st = omni.usd.get_context().get_stage()
        cam_prim = st.GetPrimAtPath(self.cam_cfg.color_prim_path)
        T_world_cam_usd = gf_matrix4d_to_np(
            UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(0)
        )
        T_world_cam_opt = usd_cam_pose_to_optical(T_world_cam_usd)

        if articulation_view is not None:
            lnks = list(articulation_view.shared_metatype.link_names)
            Tl = np.asarray(articulation_view.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
            T_world_base = physx_pose7_xyzw_to_mat(Tl[lnks.index("base_link")])
        else:
            base_prim = st.GetPrimAtPath(self.robot_cfg.base_link_path)
            T_world_base = gf_matrix4d_to_np(
                UsdGeom.Xformable(base_prim).ComputeLocalToWorldTransform(0)
            )

        T_base_cam_opt = invert_se3(T_world_base) @ T_world_cam_opt
        ts = float(omni.timeline.get_timeline_interface().get_current_time())

        return SensorFrame(
            rgb_u8=rgb_u8,
            depth_m=depth_m,
            valid_mask=valid_mask,
            valid_ratio=valid_ratio,
            K=self._K.copy(),
            T_world_cam_opt=T_world_cam_opt,
            T_base_cam_opt=T_base_cam_opt,
            T_world_base=T_world_base,
            timestamp_s=ts,
        )

    def close(self) -> None:
        if self._rgb_annot is not None and self._rp is not None:
            try:
                self._rgb_annot.detach([self._rp])
            except Exception:
                pass
        if self._depth_annot is not None and self._rp is not None:
            try:
                self._depth_annot.detach([self._rp])
            except Exception:
                pass
        self._rp = None
        self._rgb_annot = None
        self._depth_annot = None
