"""changro 3-시점 점군 표면 분석 파지 플래너 어댑터 (`PointCloudSurfacePlanner`)."""
from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parents[5] / "scripts"
if _SCRIPTS_DIR.is_dir() and str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from ..base import BaseGraspPlanner, GraspPlanResult
from .closed_loop_grasp import wrist_surface_grasp as _wsg


class PointCloudSurfacePlanner(BaseGraspPlanner):
    """높이 슬라이스(2 cm) × 각도(15°) 단면 폭·접촉면 스코어링 기반 파지 플래너."""

    name = "pointcloud_surface"

    def plan(self, pts_base: np.ndarray) -> GraspPlanResult:
        t0 = time.perf_counter()
        cands, top_z, body_top = _wsg.analyze(np.asarray(pts_base, dtype=np.float64))
        ms = round(1000.0 * (time.perf_counter() - t0), 2)
        if not cands:
            return GraspPlanResult(
                planner_name=self.name,
                ok=False,
                elapsed_ms=ms,
                detail={"top_z_m": round(top_z, 3), "body_top_m": round(body_top, 3)},
            )
        best = cands[0]
        return GraspPlanResult(
            planner_name=self.name,
            ok=True,
            grasp_xyz_base=[round(best["center"][0], 4), round(best["center"][1], 4), round(best["z"], 4)],
            closing_yaw_deg=round(float(best["theta"]), 2),
            width_m=round(float(best["width"]), 4),
            n_candidates=len(cands),
            n_valid=len(cands),
            elapsed_ms=ms,
            detail={
                "score": round(float(best["score"]), 3),
                "rel_height": round(float(best["rel"]), 3),
                "contact_pts": int(best["seen"]),
                "top_z_m": round(top_z, 3),
            },
        )


__all__ = ["PointCloudSurfacePlanner"]
