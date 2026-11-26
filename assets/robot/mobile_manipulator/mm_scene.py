"""모바일 매니퓰레이터 씬 구성 Task (테스트 스크립트 공용).

Task 역할 (L7~L9 와 동일): 씬 구성, 초기 자세(post_reset), 관측값(get_observations) 제공.
계산/명령은 arm_control.ArmController, drive_control.* 가 담당한다.
SimulationApp 생성 + 필요한 extension 활성화 이후에 import 해야 한다.
"""

import numpy as np
from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.prims import SingleRigidPrim
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.robot.manipulators.manipulators import SingleManipulator

import mm_config as C

ROBOT_PATH = f"/World/{C.ROBOT_ROOT_NAME}"


def enable_required_extensions():
    from isaacsim.core.utils.extensions import enable_extension

    for ext in ("isaacsim.ros2.bridge", "isaacsim.sensors.rtx", "isaacsim.core.nodes", "omni.graph.scriptnode",
                "isaacsim.robot_motion.motion_generation"):
        enable_extension(ext)


class MobileManipulatorTask(BaseTask):
    def __init__(self, name="mobile_manipulator_task", robot_path=ROBOT_PATH, position=(0.0, 0.0, 0.0),
                 extra_scene=None):
        super().__init__(name=name)
        self.robot_path = robot_path
        self._position = np.asarray(position, dtype=float)
        self._extra_scene = extra_scene   # callable(scene) : 장애물 등 추가

    def set_up_scene(self, scene):
        super().set_up_scene(scene)
        scene.add_default_ground_plane()
        add_reference_to_stage(usd_path=str(C.OUTPUT_USD), prim_path=self.robot_path)
        arm = f"{self.robot_path}/{C.ARM.prim_name}"
        gripper = ParallelGripper(
            end_effector_prim_path=f"{arm}/{C.ARM.ee_prim}",
            joint_prim_names=C.ARM.gripper_joints,
            joint_opened_positions=np.array(C.ARM.gripper_open),
            joint_closed_positions=np.array(C.ARM.gripper_closed),
            use_mimic_joints=C.ARM.use_mimic_joints,
        )
        # Articulation Root 는 로봇 루트(/World/mobile_manipulator) 하나 → 바퀴 8 + 팔 6 + 그리퍼 6 DOF
        self.robot = scene.add(SingleManipulator(prim_path=self.robot_path, name="mobile_manipulator",
                                                 end_effector_prim_path=f"{arm}/{C.ARM.ee_prim}",
                                                 gripper=gripper, position=self._position))
        # 링크 자세는 물리 엔진 값을 읽는다 (USD xform 은 시뮬 중 갱신되지 않을 수 있음)
        self.base_body = SingleRigidPrim(f"{self.robot_path}/{C.BASE_LINK}", name="base_body")
        self.mount_body = SingleRigidPrim(f"{self.robot_path}/{C.FRAME_ARM_MOUNT}", name="mount_body")
        self.arm_base_body = SingleRigidPrim(f"{arm}/{C.ARM.base_link}", name="arm_base_body")
        self.tcp_body = SingleRigidPrim(f"{arm}/{C.ARM.ee_prim}", name="ee_body")
        # 관절 링크라 scene.add 하면 reset 때 자세를 쓰려다 경고가 남 → post_reset 에서 initialize 만 한다
        self._probes = [self.base_body, self.mount_body, self.arm_base_body, self.tcp_body]
        self._task_objects[self.robot.name] = self.robot
        if self._extra_scene:
            self._extra_scene(scene)

    def arm_indices(self):
        return [self.robot.get_dof_index(n) for n in C.ARM.arm_joints]

    def apply_gain_overrides(self):
        """mm_config.ARM_GAIN_OVERRIDES 적용 (물리 뷰가 재생성되는 reset 마다 다시 적용해야 함)"""
        if not C.ARM_GAIN_OVERRIDES:
            return
        ctrl = self.robot.get_articulation_controller()
        kps, kds = [np.array(x, dtype=float) for x in ctrl.get_gains()]
        for name, (kp, kd) in C.ARM_GAIN_OVERRIDES.items():
            i = self.robot.get_dof_index(name)
            kps[i], kds[i] = kp, kd
        ctrl.set_gains(kps=kps, kds=kds)

    def post_reset(self):
        """Stop→Play / world.reset() 마다: 팔은 접힘 자세, 그리퍼 열림, 바퀴 관절은 USD 초기값"""
        for b in self._probes:
            b.initialize()
        self.apply_gain_overrides()
        idx = self.arm_indices()
        q = self.robot.get_joint_positions()
        q[idx] = np.radians(C.ARM_FOLD_DEG)
        self.robot.set_joint_positions(q)
        self.robot.set_joint_velocities(np.zeros_like(q))
        self.robot.apply_action(ArticulationAction(joint_positions=np.radians(C.ARM_FOLD_DEG), joint_indices=idx))
        self.robot.gripper.set_joint_positions(self.robot.gripper.joint_opened_positions)
        self.robot.apply_action(self.robot.gripper.forward(action="open"))

    def get_observations(self):
        base_p, base_q = self.base_body.get_world_pose()
        arm_p, arm_q = self.arm_base_body.get_world_pose()
        return {
            "joint_positions": self.robot.get_joint_positions(),
            "arm_q": self.robot.get_joint_positions()[self.arm_indices()],
            "base_pose": (base_p, base_q),
            "base_lin_vel": self.base_body.get_linear_velocity(),
            "base_ang_vel": self.base_body.get_angular_velocity(),
            "mount_pose": self.mount_body.get_world_pose(),
            "arm_base_pose": (arm_p, arm_q),
            "ee_pose": self.tcp_body.get_world_pose(),
        }

    def get_params(self):
        return {"robot_name": {"value": self.robot.name}}


# ---------------------------------------------------------------------------
# 테스트 공용 유틸
# ---------------------------------------------------------------------------
def quat_to_rpy(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rotate(q, v):
    return quat_mul(quat_mul(q, np.r_[0.0, v]), quat_conj(q))[1:]


def relative_pose(parent, child):
    """parent 기준 child 자세 (p, q)"""
    pp, pq = parent
    cp, cq = child
    return rotate(quat_conj(pq), np.asarray(cp) - np.asarray(pp)), quat_mul(quat_conj(pq), cq)


def quat_angle(a, b):
    d = abs(float(np.dot(a, b)))
    return 2 * np.arccos(min(1.0, d))


class Recorder:
    """테스트 결과를 PASS/FAIL/NOT_TESTED 로 모아 JSON 저장"""

    def __init__(self, name):
        self.name = name
        self.items = []

    def add(self, item, ok, detail=""):
        status = "PASS" if ok is True else ("FAIL" if ok is False else str(ok))
        self.items.append({"item": item, "status": status, "detail": detail})
        print(f"[{status}] {item} :: {detail}", flush=True)

    def save(self):
        import json
        from pathlib import Path

        out = Path(C.ASSET_DIR) / "test_results" / f"{self.name}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(self.items, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"[RESULT] {out}", flush=True)
        n_fail = sum(1 for i in self.items if i["status"] == "FAIL")
        print(f"[SUMMARY] {self.name}: {len(self.items) - n_fail}/{len(self.items)} not-failed", flush=True)
        return n_fail
