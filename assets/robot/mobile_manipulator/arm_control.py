"""로봇팔 제어 모듈 (수업 L7~L9 구조: Task 는 관측, Controller 는 계산) — 주행 모듈과 독립.

- ArmKinematics : LulaKinematicsSolver 래퍼. 매 호출 전에 '움직이는 팔 base 자세'를 갱신한 뒤 FK/IK 계산
- ArmController : 관절공간 보간 + IK 목표 + 그리퍼 열기/닫기 + 주행 인터록(차체가 움직이면 접힘 자세 유지)

추후 ROS 2 Action Server 는 ArmController 의 request_*() 와 status/done 만 감싸면 된다.
"""

import numpy as np
from isaacsim.core.api.controllers import BaseController
from isaacsim.core.utils.numpy.rotations import rot_matrices_to_quats
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver

import mm_config as C


class ArmKinematics:
    def __init__(self, spec=C.ARM):
        self.spec = spec
        self.solver = LulaKinematicsSolver(robot_description_path=str(spec.descriptor), urdf_path=str(spec.urdf))
        names = list(self.solver.get_joint_names())
        if names != spec.arm_joints:
            raise RuntimeError(f"IK 관절 순서 불일치: {names} != {spec.arm_joints}")

    def set_base_pose(self, pos, quat_wxyz):
        """AMR 이 움직이면 팔 base 도 움직이므로 IK/FK 전에 매번 갱신 (고정형 L9 와 다른 점)"""
        self.solver.set_robot_base_pose(np.asarray(pos, dtype=float), np.asarray(quat_wxyz, dtype=float))

    def fk(self, q, frame=None):
        pos, rot = self.solver.compute_forward_kinematics(frame or self.spec.tcp_frame, np.asarray(q, dtype=float))
        return np.asarray(pos), rot_matrices_to_quats(rot)

    def ik(self, pos, quat_wxyz, warm_start, frame=None):
        q, ok = self.solver.compute_inverse_kinematics(frame or self.spec.tcp_frame, np.asarray(pos, dtype=float),
                                                       np.asarray(quat_wxyz, dtype=float), warm_start=np.asarray(warm_start))
        return (np.asarray(q, dtype=float) if q is not None else None), bool(ok)


class ArmController(BaseController):
    """status: idle / moving / reached / interlock_fold / folded_by_interlock.
    차체가 움직이는 동안은 FOLD 목표만 허용하고, 진행 중 동작은 취소 후 접힘."""

    def __init__(self, name, arm_indices, gripper, kinematics: ArmKinematics, dt=C.PHYSICS_DT):
        super().__init__(name=name)
        self._idx = np.asarray(arm_indices)
        self._gripper = gripper
        self.kin = kinematics
        self._dt = dt
        self.fold = np.radians(C.ARM_FOLD_DEG)
        self.home = np.radians(C.ARM_HOME_DEG)
        self.reset()

    # -------- 상태 --------
    def reset(self):
        self._goal = self.fold.copy()
        self._cmd = None              # 보간 중인 현재 명령 (첫 forward 에서 현재 자세로 초기화)
        self._gripper_cmd = "open"
        self.status = "idle"
        self.last_reject = ""

    @property
    def done(self):
        return self.status in ("idle", "reached")

    def request_joints(self, q, base_stationary):
        """관절공간 목표 (rad). 차체가 움직이는 중이면 거부 → 접힘 자세 유지"""
        if not base_stationary and not np.allclose(q, self.fold):
            self.last_reject = "차체 이동 중: 팔 동작 거부 (접힘 자세 유지)"
            return False
        self._goal = np.asarray(q, dtype=float).copy()
        self.status = "moving"
        return True

    def request_pose(self, pos, quat_wxyz, current_q, base_stationary, max_jump=C.IK_MAX_JUMP, extra_seeds=()):
        """TCP 월드 목표 → IK → 관절 목표.
        여러 시드(현재 자세, 홈, extra_seeds)로 IK 를 풀고 현재 자세에 가장 가까운 해를 고른다.
        max_jump(rad): 추종(tracking)용 급변 해 거부 기준. 원거리 점대점 이동은 None 으로 해제."""
        if not base_stationary:
            self.last_reject = "차체 이동 중: IK 목표 거부"
            return False
        current_q = np.asarray(current_q, dtype=float)
        best = None
        for seed in [current_q, self.home, *extra_seeds]:
            q, ok = self.kin.ik(pos, quat_wxyz, warm_start=seed)
            if not ok or q is None or not np.all(np.isfinite(q)):
                continue
            # 관절 한계 안으로 2pi 접기 (joint_1,2,4,5,6 은 ±360deg, joint_3 은 ±150deg)
            q = current_q + (q - current_q + np.pi) % (2 * np.pi) - np.pi
            cost = np.max(np.abs(q - current_q))
            if best is None or cost < best[0]:
                best = (cost, q)
        if best is None:
            self.last_reject = "IK 해 없음"
            return False
        cost, q = best
        if max_jump is not None and cost > max_jump:
            self.last_reject = f"현재 자세에서 너무 먼 IK 해 ({np.degrees(cost):.0f}deg)"
            return False
        return self.request_joints(q, base_stationary)

    def request_gripper(self, action):
        assert action in ("open", "close")
        self._gripper_cmd = action

    # -------- 매 물리 스텝 --------
    def forward(self, current_q, base_stationary):
        """반환: [팔 ArticulationAction, 그리퍼 ArticulationAction]"""
        current_q = np.asarray(current_q, dtype=float)
        if self._cmd is None:
            self._cmd = current_q.copy()
            self._vel = np.zeros_like(current_q)
        if not base_stationary and not np.allclose(self._goal, self.fold):
            # 이동 중 안전: 진행 중이던 동작을 접힘 자세로 전환
            self._goal = self.fold.copy()
            self.status = "interlock_fold"      # 요청한 동작이 아니라 안전 접힘 → 호출측이 '도달'로 오인하지 않게 구분
            self.last_reject = "차체 이동 감지: 진행 중 동작 취소, 접힘 자세로 복귀"
        # 관절공간 사다리꼴 보간 (속도·가속도 제한): 계단 입력은 반작용 토크로 차체를 밀어낸다 (joint_1 실측)
        err = self._goal - self._cmd
        vmax = np.asarray(C.ARM_MAX_JOINT_SPEED, dtype=float)
        amax = np.asarray(C.ARM_MAX_JOINT_ACC, dtype=float)
        v_des = np.sign(err) * np.minimum(vmax, np.sqrt(2.0 * amax * np.abs(err)))
        dv = amax * self._dt
        self._vel = np.clip(v_des, self._vel - dv, self._vel + dv)
        step = self._vel * self._dt
        # 목표를 지나치지 않게
        overshoot = np.abs(step) > np.abs(err)
        step[overshoot] = err[overshoot]
        self._vel[overshoot] = 0.0
        self._cmd = self._cmd + step
        if np.max(np.abs(current_q - self._goal)) < C.ARM_JOINT_TOL:
            if self.status == "moving":
                self.status = "reached"
            elif self.status == "interlock_fold":
                self.status = "folded_by_interlock"
        arm_action = ArticulationAction(joint_positions=self._cmd.copy(), joint_indices=self._idx)
        grip_action = self._gripper.forward(action=self._gripper_cmd)
        return [arm_action, grip_action]
