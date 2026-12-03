"""M6: pick_state_machine — Look-then-Move 파지 상태머신 및 예외 복구 (Algo 5).

상태 전이:
    SCAN_FLOOR -> APPROACH_AMR (cmd_vel) -> OBSERVE_REFINE (N=5 Lock)
    -> PRE_GRASP -> [DRY_RUN 종료] / DESCEND -> GRASP -> LIFT -> HOME

실패 복구 (`SAFE_RETREAT`):
- 인식 실패/분산 초과 시 최대 max_retries(2회) 재관측
- IK/충돌 실패 또는 허공 파지 감지 시 즉시 수직 +0.15m 상승 -> HOME 복귀 및 사유 로깅
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
import numpy as np


class PickState(str, Enum):
    INIT = "INIT"
    SCAN_FLOOR = "SCAN_FLOOR"
    APPROACH_AMR = "APPROACH_AMR"
    OBSERVE_REFINE = "OBSERVE_REFINE"
    PRE_GRASP = "PRE_GRASP"
    DESCEND = "DESCEND"
    GRASP = "GRASP"
    LIFT = "LIFT"
    HOME = "HOME"
    SAFE_RETREAT = "SAFE_RETREAT"
    DONE = "DONE"
    FAILED = "FAILED"


@dataclass
class PickSessionResult:
    """M6 전체 실행 결과 요약 (ExperimentLogger 저장용)."""

    success: bool
    final_state: str
    dry_run: bool
    bag_name: str
    model_tag: str
    reason: str = "ok"
    retries_used: int = 0
    amr_moved_m: float = 0.0
    est_pos_world_m: Optional[List[float]] = None
    est_yaw_deg: Optional[float] = None
    est_width_cm: Optional[float] = None
    est_std_cm: Optional[float] = None
    min_clearance_cm: Optional[float] = None
    grasp_pad_forces_n: Optional[List[float]] = None
    grasp_slides_m: Optional[List[float]] = None
    bag_lift_dz_cm: Optional[float] = None
    state_history: List[str] = field(default_factory=list)
    timings_s: Dict[str, float] = field(default_factory=dict)
