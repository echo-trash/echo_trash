"""파지 플래너 공통 추상 인터페이스 (`BaseGraspPlanner`).

`echo_trash_perception`의 `BaseSegPerceptor`와 동일한 어댑터 패턴으로,
3가지 파지 알고리즘(2D PCA vision_pick / 3D PCA depth_3d_pca / 3-시점 점군 표면 분석 pointcloud_surface)을
동일한 입력(`pts_base: (N, 3)`)과 출력(`GraspPlanResult`)으로 통일한다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np


@dataclass
class GraspPlanResult:
    """모든 파지 플래너의 통일 출력 스키마 (AMR base_link 기준, SI 단위)."""

    planner_name: str
    ok: bool
    grasp_xyz_base: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    closing_yaw_deg: float = 0.0
    width_m: float = 0.0
    n_candidates: int = 0
    n_valid: int = 0
    elapsed_ms: float = 0.0
    detail: Dict[str, Any] = field(default_factory=dict)


class BaseGraspPlanner(ABC):
    """모든 쓰레기봉투 파지 플래너의 공통 베이스 클래스."""

    name: str = "base"

    @abstractmethod
    def plan(self, pts_base: np.ndarray) -> GraspPlanResult:
        """AMR base_link 기준 3D 표면 점군 (N, 3)에서 최적 파지 자세 산출."""
