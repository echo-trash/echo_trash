"""TSDF 융합 + Antipodal 파지 + NBV 를 묶은 세션과 Part 4 플래너용 어댑터.

사용 흐름 (Isaac / 실로봇 공통):
    sess = TsdfGraspSession()
    sess.add_view(DepthView(...))                 # 원거리 Pre-Stop 시점
    while not sess.is_confident() and n < budget:
        cand = sess.next_best_view(K, W, H)       # 다음에 손목 카메라를 둘 포즈
        ... 팔을 cand.T_base_cam 로 이동, 촬영 ...
        sess.add_view(DepthView(...))
    best = sess.best_grasp()                      # AntipodalGrasp
    target = best.to_planner_target()             # grasp_planner targets 형식

Part 4 코드를 고치지 않고 붙이는 경로:
    TsdfGeometryProvider.get_points_in_base_link() 가 TSDF 표면(관측 + hull 가설) 점군을
    기존 TargetGeometryProvider 규격(≤ 400점, 0.025 m 복셀)으로 돌려준다.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from antipodal import AntipodalGrasp, AntipodalParams, sample_antipodal_grasps
from gripper import ParallelGripper
from nbv import NBVParams, ViewCandidate, generate_candidates, select_next_best_view
from tsdf import DepthView, TSDFVolume, bounds_from_view

CONFIDENT_SIGMA_M = 0.010       # 최선 후보의 닫힘 축 중심 불확실성이 이 이하이면 추가 촬영 중지
CONFIDENT_OBS_FRAC = 1.0        # 두 접점 모두 실제 관측


class TsdfGraspSession:
    def __init__(self, voxel_size: float = 0.005, trunc_m: float = 0.015,
                 gripper: Optional[ParallelGripper] = None,
                 ap_params: Optional[AntipodalParams] = None,
                 nbv_params: Optional[NBVParams] = None,
                 robot_xy: Optional[np.ndarray] = None):
        self.voxel, self.trunc = voxel_size, trunc_m
        self.gripper = gripper or ParallelGripper()
        self.ap_params = ap_params or AntipodalParams()
        self.nbv_params = nbv_params or NBVParams()
        self.robot_xy = np.zeros(2) if robot_xy is None else np.asarray(robot_xy, float)
        self.vol: Optional[TSDFVolume] = None
        self.views_T: List[np.ndarray] = []
        self._grasps: Optional[List[AntipodalGrasp]] = None
        self.log: List[Dict] = []

    # ------------------------------------------------------------------
    def add_view(self, view: DepthView, name: str = "") -> Dict:
        if self.vol is None:
            bmin, bmax = bounds_from_view(view)
            self.vol = TSDFVolume(bmin, bmax, self.voxel, self.trunc)
        info = self.vol.integrate(view)
        self.views_T.append(np.asarray(view.T_world_cam, float))
        self._grasps = None
        best = self.best_grasp()
        entry = {"view": name or f"v{len(self.views_T)}", **info,
                 "n_grasps": len(self.grasps()), "best": best.as_dict() if best else None}
        self.log.append(entry)
        return entry

    def grasps(self) -> List[AntipodalGrasp]:
        if self.vol is None:
            return []
        if self._grasps is None:
            self._grasps = sample_antipodal_grasps(self.vol, self.gripper, self.ap_params, self.robot_xy)
        return self._grasps

    def best_grasp(self) -> Optional[AntipodalGrasp]:
        g = self.grasps()
        return g[0] if g else None

    def is_confident(self) -> bool:
        b = self.best_grasp()
        return b is not None and b.sigma_center_m <= CONFIDENT_SIGMA_M and b.observed_frac >= CONFIDENT_OBS_FRAC

    def object_center(self) -> np.ndarray:
        occ = self.vol.object_mask()
        return self.vol.centers[occ].mean(0)

    def next_best_view(self, K: np.ndarray, W: int, H: int,
                       candidates: Optional[List[ViewCandidate]] = None):
        """반환: (ViewCandidate 또는 None, 점수표)."""
        if candidates is None:
            candidates = generate_candidates(self.object_center())
        return select_next_best_view(self.vol, candidates, np.asarray(K, float).reshape(-1), W, H,
                                     grasps=self.grasps(), current_T=self.views_T[-1],
                                     taken_T=self.views_T, params=self.nbv_params)

    # ------------------------------------------------------------------
    def surface_points(self, voxel_size_m: float = 0.025, max_points: int = 400,
                       floor_margin_m: float = 0.025) -> np.ndarray:
        """플래너 입력용 표면 점군 (관측 표면 + hull 가설 표면), 복셀 다운샘플."""
        if self.vol is None:
            return np.zeros((0, 3))
        pts, _, _ = self.vol.completed_surface()
        pts = pts[pts[:, 2] >= floor_margin_m]
        return voxel_downsample(pts, voxel_size_m, max_points)


def voxel_downsample(pts: np.ndarray, voxel_size_m: float, max_points: int) -> np.ndarray:
    if len(pts) == 0:
        return pts
    key = np.floor(pts / voxel_size_m).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cnt = np.bincount(inv)
    out = np.stack([np.bincount(inv, weights=pts[:, i]) / cnt for i in range(3)], 1)
    if len(out) > max_points:
        idx = np.random.default_rng(0).choice(len(out), max_points, replace=False)
        out = out[idx]
    return out


class TsdfGeometryProvider:
    """TargetGeometryProvider 호환 어댑터 (get_points_in_base_link). 세션은 world(odom) 기준으로 누적."""

    def __init__(self, **session_kwargs):
        self._kw = session_kwargs
        self.sessions: Dict[str, TsdfGraspSession] = {}

    def session(self, target_name: str) -> TsdfGraspSession:
        if target_name not in self.sessions:
            self.sessions[target_name] = TsdfGraspSession(**self._kw)
        return self.sessions[target_name]

    def clear(self, target_name: Optional[str] = None) -> None:
        if target_name is None:
            self.sessions.clear()
        else:
            self.sessions.pop(target_name, None)

    def update_from_rgbd(self, target_name: str, depth_m: np.ndarray, mask: np.ndarray, K: np.ndarray,
                         T_base_cam: np.ndarray, T_world_base: Optional[np.ndarray] = None) -> Dict:
        Kf = np.asarray(K, float).reshape(-1)
        T_wb = np.eye(4) if T_world_base is None else np.asarray(T_world_base, float)
        view = DepthView(depth=np.asarray(depth_m, np.float32), fx=Kf[0], fy=Kf[4], cx=Kf[2], cy=Kf[5],
                         T_world_cam=T_wb @ np.asarray(T_base_cam, float), convention="opencv",
                         mask=np.asarray(mask, bool))
        return self.session(target_name).add_view(view)

    def get_points_in_base_link(self, target_name: str, T_world_base: np.ndarray) -> np.ndarray:
        s = self.sessions.get(target_name)
        if s is None or s.vol is None:
            return np.zeros((0, 3))
        pts_w = s.surface_points()
        T_bw = np.linalg.inv(np.asarray(T_world_base, float))
        return pts_w @ T_bw[:3, :3].T + T_bw[:3, 3]
