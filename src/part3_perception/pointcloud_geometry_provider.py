"""Part 4 파지 플래너(`demo_bag_pick`)에 바로 꽂을 수 있는 RGB-D 기반 TargetGeometryProvider.

- `assets/robot/mobile_manipulator/demo_bag_pick/target_geometry.py`의
  `UsdMeshGeometryProvider`(정답 USD 메쉬)와 완전히 동일한 인터페이스를 제공합니다:
    `get_points_in_base_link(target_name: str, T_world_base: np.ndarray) -> np.ndarray`
- 로봇이 접근하면서 찍은 여러 시점(원거리 수평 + 근접 60~85°)의 RGB-D 점군을
  월드(또는 odom) 좌표계에 누적한 뒤, 플래너가 호출할 때 현재 `base_link` 기준으로 반환합니다.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from depth_to_pointcloud import (
    FLOOR_MARGIN_M,
    MAX_SAMPLE_POINTS,
    VOXEL_SIZE_M,
    CameraIntrinsics,
    extract_bag_pointcloud_in_base_link,
    fuse_multiview_pointclouds,
    transform_points,
)


class PointCloudGeometryProvider:
    """TargetGeometryProvider 호환 실제 RGB-D 다중 시점 점군 어댑터."""

    def __init__(
        self,
        floor_margin_m: float = FLOOR_MARGIN_M,
        voxel_size_m: float = VOXEL_SIZE_M,
        max_points: int = MAX_SAMPLE_POINTS,
    ) -> None:
        self._floor_margin_m = floor_margin_m
        self._voxel_size_m = voxel_size_m
        self._max_points = max_points
        # target_name -> list of (pts_world, cam_pos_world)
        self._views_world: Dict[str, List[tuple[np.ndarray, np.ndarray]]] = {}

    def clear(self, target_name: str | None = None) -> None:
        if target_name is None:
            self._views_world.clear()
        else:
            self._views_world.pop(target_name, None)

    def update_from_rgbd(
        self,
        target_name: str,
        depth_m: np.ndarray,
        mask: np.ndarray,
        intrinsics: CameraIntrinsics,
        T_base_cam: np.ndarray,
        T_world_base: np.ndarray | None = None,
        *,
        reset: bool = False,
        single_view_symmetry: bool = False,
    ) -> int:
        """RGB-D 프레임 1장을 역투영해 월드 좌표계 버퍼에 누적합니다. 누적된 시점 수를 반환."""
        if reset:
            self._views_world[target_name] = []

        pts_base = extract_bag_pointcloud_in_base_link(
            depth_m=depth_m,
            mask=mask,
            intrinsics=intrinsics,
            T_base_cam=T_base_cam,
            floor_margin_m=self._floor_margin_m,
            voxel_size_m=self._voxel_size_m,
            max_points=self._max_points,
            complete_back_symmetry=single_view_symmetry,
        )
        if len(pts_base) == 0:
            return len(self._views_world.get(target_name, []))

        T_wb = np.eye(4, dtype=np.float64) if T_world_base is None else np.asarray(T_world_base, dtype=np.float64)
        pts_world = transform_points(pts_base, T_wb)
        cam_pos_world = (T_wb[:3, :3] @ np.asarray(T_base_cam, dtype=np.float64)[:3, 3]) + T_wb[:3, 3]

        self._views_world.setdefault(target_name, []).append((pts_world, cam_pos_world))
        return len(self._views_world[target_name])

    def update_from_npz(
        self,
        target_name: str,
        npz_path: str,
        T_world_base: np.ndarray | None = None,
        *,
        reset: bool = False,
    ) -> int:
        """저장된 Isaac Sim 캡처(.npz)를 로드해 버퍼에 누적합니다."""
        d = np.load(npz_path)
        intr = CameraIntrinsics.from_camera_info_k(d["K"], int(d["width"]), int(d["height"]))
        return self.update_from_rgbd(
            target_name=target_name,
            depth_m=d["depth_m"],
            mask=d["mask"],
            intrinsics=intr,
            T_base_cam=d["T_base_cam"],
            T_world_base=T_world_base,
            reset=reset,
            single_view_symmetry=False,
        )

    def get_points_in_base_link(self, target_name: str, T_world_base: np.ndarray) -> np.ndarray:
        """TargetGeometryProvider 표준 인터페이스: 현재 base_link 기준 (N, 3) 점군 반환."""
        views = self._views_world.get(target_name, [])
        if not views:
            return np.zeros((0, 3), dtype=np.float64)

        T_bw = np.linalg.inv(np.asarray(T_world_base, dtype=np.float64))
        clouds_base = [transform_points(pts_w, T_bw) for pts_w, _ in views]
        cam_positions_base = [(T_bw[:3, :3] @ cam_w) + T_bw[:3, 3] for _, cam_w in views]

        if len(clouds_base) == 1:
            # 단일 시점만 있으면 시선 분기 + 원 피팅/바닥 접지 보완 적용
            from depth_to_pointcloud import complete_partial_cloud_by_view_symmetry, voxel_downsample

            comp = complete_partial_cloud_by_view_symmetry(clouds_base[0], cam_positions_base[0])
            comp = comp[comp[:, 2] >= self._floor_margin_m]
            return voxel_downsample(comp, voxel_size_m=self._voxel_size_m, max_points=self._max_points)

        return fuse_multiview_pointclouds(
            clouds_base,
            cam_positions_base=cam_positions_base,
            floor_margin_m=self._floor_margin_m,
            voxel_size_m=self._voxel_size_m,
            max_points=self._max_points,
        )
