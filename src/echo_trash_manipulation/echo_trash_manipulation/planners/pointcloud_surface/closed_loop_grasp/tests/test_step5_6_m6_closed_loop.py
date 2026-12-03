"""5~6단계 DoD 검증: M6 폐루프 실행기 + 실패 분류별 RECOVER 시나리오 + AMR 재배치 & 능동 관측."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from closed_loop_grasp.config import GraspSystemConfig
from closed_loop_grasp.executor import ClosedLoopGraspExecutor
from closed_loop_grasp.interfaces import AmrBaseController, ArmActuator, ObservationSource
from closed_loop_grasp.kinematics import KinematicsVerifier, M0609AnalyticBackend, ReachabilityMap
from closed_loop_grasp.replay_log import AttemptLogger, render_synthetic_ellipsoid_observation
from closed_loop_grasp.types import BaseAlignRequest, ExecStage, FailureType, Observation, SensorFeedback


class MockDynamicObsSource(ObservationSource):
    """AMR 이동이나 물체 이동 이벤트를 반영해 합성 Observation을 공급하는 Mock 센서."""

    def __init__(self, bag_xy: tuple[float, float], radii=(0.10, 0.095, 0.14)) -> None:
        self.bag_xy = np.array(bag_xy, dtype=float)
        self.radii = radii
        self._step = 0
        self._cam_offsets = [
            np.array([-0.55, 0.00, 0.50]),
            np.array([-0.35, 0.28, 0.58]),
            np.array([-0.32, -0.25, 0.62]),
        ]

    def shift_base(self, dx: float, dy: float) -> None:
        self.bag_xy -= np.array([dx, dy], dtype=float)

    def get_observation(self) -> Optional[Observation]:
        off = self._cam_offsets[self._step % len(self._cam_offsets)]
        ts = self._step * 0.6
        self._step += 1
        bag_c = np.array([self.bag_xy[0], self.bag_xy[1], self.radii[2]], dtype=float)
        return render_synthetic_ellipsoid_observation(bag_c, self.radii, bag_c + off, ts)


class MockArm(ArmActuator):
    """실패 시나리오를 인위적으로 주입할 수 있는 Mock 팔/그리퍼."""

    def __init__(self, inject_failures: Optional[List[FailureType]] = None) -> None:
        self.q = np.radians([0.0, 35.0, 95.0, 0.0, 50.0, 0.0])
        self.width = 0.33
        self._inject = list(inject_failures or [])
        self._closed_once = False

    def get_joint_positions(self) -> np.ndarray:
        return self.q.copy()

    def move_joints(self, q_target: np.ndarray, speed_scale: float = 1.0) -> bool:
        if self._inject and self._inject[0] == FailureType.UNEXPECTED_CONTACT:
            self._inject.pop(0)
            return False
        self.q = q_target.copy()
        return True

    def move_joint_path(self, q_path: List[np.ndarray], speed_scale: float = 1.0) -> bool:
        if q_path:
            self.q = q_path[-1].copy()
        return True

    def set_gripper_width(self, width_m: float, compliant: bool = False) -> SensorFeedback:
        self.width = width_m
        if width_m == 0.0:
            self._closed_once = True
            if self._inject and self._inject[0] == FailureType.CLOSE_FAILED:
                self._inject.pop(0)
                return SensorFeedback(gripper_width_m=0.01, contact_force_n=0.2)
            return SensorFeedback(gripper_width_m=0.14, contact_force_n=8.0)
        return SensorFeedback(gripper_width_m=width_m, contact_force_n=0.0)

    def read_sensor_feedback(self) -> SensorFeedback:
        if self._inject and self._inject[0] == FailureType.LIFT_SLIP:
            self._inject.pop(0)
            return SensorFeedback(gripper_width_m=0.01, contact_force_n=0.1)
        return SensorFeedback(gripper_width_m=0.14, contact_force_n=8.0)


class MockAmr(AmrBaseController):
    def __init__(self, obs_source: MockDynamicObsSource) -> None:
        self.obs_source = obs_source
        self.requests: List[BaseAlignRequest] = []

    def align_base(self, request: BaseAlignRequest) -> bool:
        self.requests.append(request)
        self.obs_source.shift_base(request.delta_base_xy[0], request.delta_base_xy[1])
        return True


def run_step5_6_dod() -> None:
    cfg = GraspSystemConfig()
    backend = M0609AnalyticBackend(cfg)
    rmap = ReachabilityMap.build(backend, cfg)
    verifier = KinematicsVerifier(backend, cfg, rmap=rmap)

    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "attempts.jsonl"
        logger = AttemptLogger(log_path)

        # 시나리오 1: Dry-run (실제 파지 없이 접근 + COMMIT 검증)
        obs1 = MockDynamicObsSource((0.72, 0.05))
        ex1 = ClosedLoopGraspExecutor(cfg, obs1, MockArm(), MockAmr(obs1), verifier, logger)
        res1 = ex1.run_cycle(dry_run=True)
        assert res1.success and res1.stage == ExecStage.DONE, res1

        # 시나리오 2: 실패 주입 (CLOSE_FAILED -> 블랙리스트 + RECOVER -> LIFT_SLIP -> RECOVER -> 최종 성공)
        obs2 = MockDynamicObsSource((0.72, 0.05))
        arm2 = MockArm(inject_failures=[FailureType.CLOSE_FAILED, FailureType.LIFT_SLIP])
        ex2 = ClosedLoopGraspExecutor(cfg, obs2, arm2, MockAmr(obs2), verifier, logger)
        res2 = ex2.run_cycle(dry_run=False)
        recover_types2 = [e["failure_type"] for e in ex2.trace if e["event"] == "recover_triggered"]
        assert res2.success, f"Expected recovery to succeed: {res2}, trace={recover_types2}"
        assert FailureType.CLOSE_FAILED.value in recover_types2 and FailureType.LIFT_SLIP.value in recover_types2

        # 시나리오 3: UNEXPECTED_CONTACT 주입 -> 물체 레이어 초기화 후 복구 성공
        obs3 = MockDynamicObsSource((0.72, 0.05))
        arm3 = MockArm(inject_failures=[FailureType.UNEXPECTED_CONTACT])
        ex3 = ClosedLoopGraspExecutor(cfg, obs3, arm3, MockAmr(obs3), verifier, logger)
        res3 = ex3.run_cycle(dry_run=False)
        recover_types3 = [e["failure_type"] for e in ex3.trace if e["event"] == "recover_triggered"]
        assert res3.success and FailureType.UNEXPECTED_CONTACT.value in recover_types3

        # 시나리오 4 (6단계): 리치 초과(x=1.25m) -> IK_INFEASIBLE -> AMR BASE_ALIGN 실행 -> 월드 리셋 -> 최종 파지 성공!
        obs4 = MockDynamicObsSource((1.25, 0.12))
        amr4 = MockAmr(obs4)
        ex4 = ClosedLoopGraspExecutor(cfg, obs4, MockArm(), amr4, verifier, logger)
        res4 = ex4.run_cycle(dry_run=False)
        recover_types4 = [e["failure_type"] for e in ex4.trace if e["event"] == "recover_triggered"]
        nbv_events = [e for e in ex4.trace if e["event"] == "nbv_scan_selected"]
        assert res4.success, f"Expected BASE_ALIGN recovery to succeed: {res4}"
        assert FailureType.IK_INFEASIBLE.value in recover_types4 and len(amr4.requests) >= 1
        assert log_path.exists() and len(log_path.read_text(encoding="utf-8").splitlines()) >= 10

        print("[Step 5 & 6 DoD PASS] M6 Closed-Loop Executor, Recovery & Base Align")
        print(f"  - Scenario 1 (Dry-run)           : PASS (grasp_id={res1.grasp_id})")
        print(f"  - Scenario 2 (CLOSE+SLIP recover): PASS (recovered={recover_types2}, final_id={res2.grasp_id})")
        print(f"  - Scenario 3 (CONTACT recover)   : PASS (recovered={recover_types3}, final_id={res3.grasp_id})")
        print(f"  - Scenario 4 (BASE_ALIGN 1.25m)  : PASS (recovered={recover_types4}, amr_shift={amr4.requests[0].delta_base_xy}, nbv_scans={len(nbv_events)})")
        print(f"  - Attempt JSONL log lines        : {len(log_path.read_text(encoding='utf-8').splitlines())}")


if __name__ == "__main__":
    run_step5_6_dod()
