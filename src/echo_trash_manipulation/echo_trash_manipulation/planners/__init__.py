"""Echo Trash 파지 플래너 통합 레지스트리 및 팩토리.

지원 플래너:
  - "vision_pick"        : [최종 프로덕션] 2D PCA + M0609 다중시드 IK + 3단계 pitch_fallback + M4 재배치
  - "depth_3d_pca"       : [주말 3D PCA] 다중 파지 후보 생성 + Pre-IK 2-박스 OBB 충돌 필터
  - "pointcloud_surface" : [changro 점군 표면 분석] 높이 슬라이스 × 각도 스코어링
"""
from __future__ import annotations

import math
import time
from typing import Dict, Type

import numpy as np

from .base import BaseGraspPlanner, GraspPlanResult
from . import depth_3d_pca as _d3p
from .pointcloud_surface import PointCloudSurfacePlanner
from ..vision_pick.config import VisionPickConfig
from ..vision_pick.grasp_pose_estimator import (
    build_topdown_2fgp20_rotation,
    compute_world_xy_pca,
)
from ..vision_pick.kinematics_ik import CollisionChecker, M0609Kinematics


class VisionPick2DPcaPlanner(BaseGraspPlanner):
    """최종 프로덕션 2D PCA + M0609 IK/충돌 검증 파지 플래너 어댑터."""

    name = "vision_pick"

    def __init__(self) -> None:
        self.cfg = VisionPickConfig()
        self.kin = M0609Kinematics(self.cfg.robot)
        self.col = CollisionChecker(self.cfg.robot)
        self.T_base_arm0 = np.eye(4, dtype=np.float64)
        self.T_base_arm0[:3, 3] = np.array([0.0, 0.0, self.cfg.robot.arm_base_z_m], dtype=np.float64)
        self.q_ref = np.deg2rad([0.0, -30.0, 95.0, 0.0, 25.0, 180.0])

    def plan(self, pts_base: np.ndarray) -> GraspPlanResult:
        t0 = time.perf_counter()
        pts = np.asarray(pts_base, dtype=np.float64)
        yaw_rad, width_minor, length_major = compute_world_xy_pca(pts)
        cx, cy = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
        cz = max(0.18, float(np.percentile(pts[:, 2], 70.0)))
        T_tcp = np.eye(4, dtype=np.float64)
        T_tcp[:3, :3] = build_topdown_2fgp20_rotation(yaw_rad)
        T_tcp[:3, 3] = [cx, cy, cz]
        q_sol, clr_m = self.kin.solve_ik_tcp_multiseed(
            self.T_base_arm0, T_tcp, self.q_ref, col_checker=self.col
        )
        ms = round(1000.0 * (time.perf_counter() - t0), 2)
        return GraspPlanResult(
            planner_name=self.name,
            ok=q_sol is not None,
            grasp_xyz_base=[round(cx, 4), round(cy, 4), round(cz, 4)],
            closing_yaw_deg=round(math.degrees(yaw_rad), 2),
            width_m=round(float(width_minor), 4),
            n_candidates=1,
            n_valid=1 if q_sol is not None else 0,
            elapsed_ms=ms,
            detail={
                "length_major_m": round(float(length_major), 4),
                "min_clearance_cm": round(float(clr_m) * 100.0, 2) if q_sol is not None else 0.0,
            },
        )


class Depth3DPcaPlanner(BaseGraspPlanner):
    """주말 3D PCA 다중 파지 후보 생성 + Pre-IK 2-박스 OBB 충돌 필터 어댑터."""

    name = "depth_3d_pca"

    def plan(self, pts_base: np.ndarray) -> GraspPlanResult:
        t0 = time.perf_counter()
        pts = np.asarray(pts_base, dtype=np.float64)
        cands, geom = _d3p.generate_grasp_candidates(pts)
        valid, filt_info = _d3p.pre_ik_safety_filter(cands)
        ms = round(1000.0 * (time.perf_counter() - t0), 2)
        if not valid:
            return GraspPlanResult(
                planner_name=self.name,
                ok=False,
                n_candidates=len(cands),
                n_valid=0,
                elapsed_ms=ms,
                detail={"shape": geom.get("shape", "?"), "filter": filt_info},
            )
        best = valid[0]
        p = best.get("tcp_grasp", [0.0, 0.0, 0.0])
        T_g = best.get("T_grasp")
        close_ax = T_g[:3, 1] if T_g is not None else [1.0, 0.0, 0.0]
        yaw_deg = math.degrees(math.atan2(float(close_ax[1]), float(close_ax[0])))
        # 2FGP20 개구폭(0.35m) - 2*pre_slide_m 또는 geom 추정 폭
        width_est = max(0.0, 0.35 - 2.0 * float(best.get("pre_slide_m", 0.08)))
        return GraspPlanResult(
            planner_name=self.name,
            ok=True,
            grasp_xyz_base=[round(float(v), 4) for v in p[:3]],
            closing_yaw_deg=round(yaw_deg, 2),
            width_m=round(width_est, 4),
            n_candidates=len(cands),
            n_valid=len(valid),
            elapsed_ms=ms,
            detail={
                "shape": geom.get("shape", "?"),
                "pitch_deg": best.get("pitch_deg"),
                "pre_ik_clearance_cm": round(float(best.get("pre_ik_clr", 0.0)) * 100.0, 2),
            },
        )


GRASP_PLANNERS: Dict[str, Type[BaseGraspPlanner]] = {
    "vision_pick": VisionPick2DPcaPlanner,
    "depth_3d_pca": Depth3DPcaPlanner,
    "pointcloud_surface": PointCloudSurfacePlanner,
}


def create_grasp_planner(name: str) -> BaseGraspPlanner:
    key = name.strip().lower()
    if key not in GRASP_PLANNERS:
        raise ValueError(f"Unknown grasp planner: {name!r} (available: {list(GRASP_PLANNERS)})")
    return GRASP_PLANNERS[key]()


__all__ = [
    "BaseGraspPlanner",
    "GraspPlanResult",
    "VisionPick2DPcaPlanner",
    "Depth3DPcaPlanner",
    "PointCloudSurfacePlanner",
    "GRASP_PLANNERS",
    "create_grasp_planner",
]
