"""쓰레기 봉투 폐루프 파지 시스템 패키지 (M1~M6).

- 부분 관측(RGB-D + Mask)만으로 감싸기(envelope) 기본 + 꼬집기(pinch) 폴백 파지 수행
- 모든 모듈은 `types.py`의 공통 자료구조와 `interfaces.py`의 추상 인터페이스로만 통신
- ROS 2 / Isaac Sim / 오프라인 Mock 환경에서 동일한 파이프라인을 교체·실행 가능
"""

from .config import GraspSystemConfig
from .types import (
    BaseAlignRequest,
    ExecResult,
    FailureType,
    Grasp,
    GraspType,
    ObjectHypothesis,
    Observation,
    ScoredGrasp,
    VoxelState,
    WorldModelSnapshot,
)

__all__ = [
    "GraspSystemConfig",
    "Observation",
    "VoxelState",
    "WorldModelSnapshot",
    "ObjectHypothesis",
    "GraspType",
    "Grasp",
    "ScoredGrasp",
    "FailureType",
    "ExecResult",
    "BaseAlignRequest",
]
