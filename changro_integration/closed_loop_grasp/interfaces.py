"""모듈 교체·ROS 2/Isaac Sim/Mock 통합을 위한 추상 인터페이스(ABC).

- 인식(YOLO seg vs Mock GT 마스크), 기구학(순수 NumPy vs Isaac USD vs MoveIt/cuRobo),
  팔 제어(Isaac Articulation vs ROS 2 JointTrajectory), AMR 재배치(Part 2 cmd_vel/Nav2 vs Mock),
  접촉 피드백(PhysX ContactView vs 실물 전류)을 인터페이스로 분리한다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import numpy as np

from .types import BaseAlignRequest, Observation, SensorFeedback


class MaskProvider(ABC):
    """RGB/Depth에서 쓰레기 봉투 이진 마스크를 제공하는 인터페이스.

    - 현재: Mock/Replicator GT 마스크
    - 추후: YOLOv8-seg 추론 모델로 그대로 교체
    """

    @abstractmethod
    def predict_mask(self, rgb: Optional[np.ndarray], depth_m: np.ndarray) -> np.ndarray:
        """(H, W) bool 마스크 반환."""


class ObservationSource(ABC):
    """M1에 Observation 스트림을 공급하는 인터페이스 (ReplayLog / Isaac Sim / ROS 2)."""

    @abstractmethod
    def get_observation(self) -> Optional[Observation]:
        """최신 동기화된 Observation 반환 (종료 시 None)."""


class KinematicsBackend(ABC):
    """M5가 사용하는 M0609 6-DOF 기구학 백엔드 (오프라인 NumPy / Isaac USD / ROS 2)."""

    @property
    @abstractmethod
    def joint_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        """(lower_rad, upper_rad) 6-DOF 관절 한계."""

    @property
    @abstractmethod
    def T_base_arm(self) -> np.ndarray:
        """AMR base_link -> M0609 base_link 고정 변환 (4, 4)."""

    @abstractmethod
    def fk(self, q: np.ndarray) -> List[np.ndarray]:
        """관절각 q(6,) -> base_link 기준 링크 변환 리스트 [arm_base, link_1..6, tool0, Housing]."""

    @abstractmethod
    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Housing 기준 (6, 6) 기하 야코비안."""

    @abstractmethod
    def ik(
        self,
        T_housing_base: np.ndarray,
        q_seed: np.ndarray,
        iters: int = 70,
    ) -> Tuple[np.ndarray, bool, float]:
        """수치 IK: (q_sol, converged, pos_err_m) 반환."""


class ArmActuator(ABC):
    """M6가 로봇팔과 그리퍼를 구동하는 인터페이스 (Mock / Isaac Sim / ROS 2 Part 4)."""

    @abstractmethod
    def get_joint_positions(self) -> np.ndarray:
        """현재 6-DOF 관절각 (rad)."""

    @abstractmethod
    def move_joints(self, q_target: np.ndarray, speed_scale: float = 1.0) -> bool:
        """관절 목표 이동 (도달까지 대기). 예기치 않은 접촉 등으로 중단되면 False."""

    def step_toward_joints(
        self,
        q_target: np.ndarray,
        speed_scale: float = 1.0,
        dt_s: float = 0.25,
    ) -> Tuple[bool, bool]:
        """비블로킹 1스텝 서보 이동: (ok, reached) 반환.

        - 이동 중 실시간 재계획(PREGRASP_MOVE)에서 호출.
        - 기본 구현은 `move_joints`로 폴백해 기존 Mock 구현체와 100% 호환.
        """
        ok = self.move_joints(q_target, speed_scale=speed_scale)
        return ok, ok

    @abstractmethod
    def move_joint_path(self, q_path: List[np.ndarray], speed_scale: float = 1.0) -> bool:
        """경유 관절 경로 추종."""

    @abstractmethod
    def set_gripper_width(self, width_m: float, compliant: bool = False) -> SensorFeedback:
        """그리퍼 개구 폭 제어 후 센서 피드백 반환."""

    @abstractmethod
    def read_sensor_feedback(self) -> SensorFeedback:
        """현재 그리퍼 폭/접촉력/전류 상태 조회."""


class AmrBaseController(ABC):
    """M6가 Part 2 AMR에 미세 재배치(BASE_ALIGN)를 요청하는 인터페이스."""

    @abstractmethod
    def align_base(self, request: BaseAlignRequest) -> bool:
        """상대 이동(dx, dy, dyaw) 요청 실행. 성공 여부 반환."""
