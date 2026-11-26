"""[Echo Trash - Part 1/4 통합 프로토타입] 복도 현관문 앞 20L 쓰레기봉투 리본(꽁지) 파지.

구성:
  - Task (CorridorDoorPickTask, BaseTask 상속):
      복도 씬(assets/scenes/corridor_wo_roof/model.dae) + 20L 쓰레기봉투(trashbag_2k.gltf)
      + M0609·RG2 로봇팔(1.6배 스케일) + 수거 트레이 스폰 및 리셋·관측 담당
  - Controller (SmoothStepController, BaseController 상속):
      리본(꽁지) 파지 시 봉투가 흔들려 미끄러지지 않도록 관절 선형 보간으로
      접근 -> 리본 파지 -> 들어 올리기 -> 트레이 이동 -> 내려놓기 상태 머신 실행

실행 (Isaac Sim PC):
  cd ~/echo_trash
  source scripts/isaac_sim_env.sh 124
  isaac_python isaac_sim/corridor_door_pick.py
"""

import asyncio
import os
from pathlib import Path

# ============================================================
# 1. 앱 시작 (항상 Isaac 모듈보다 먼저 실행)
# ============================================================
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# ============================================================
# 2. Isaac Sim / USD 모듈 import
# ============================================================
import numpy as np
import omni.kit.asset_converter as ac
import omni.kit.commands
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.controllers import BaseController
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.api.objects import VisualCuboid
from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.prims import SingleRigidPrim
from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_rot_matrix
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.robot.manipulators.manipulators import SingleManipulator
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver
from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

# ============================================================
# 3. 상대 경로 및 작업 파라미터 상수
# ============================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
CORRIDOR_DAE = REPO_ROOT / "assets" / "scenes" / "corridor_wo_roof" / "model.dae"
TRASHBAG_GLTF = REPO_ROOT / "assets" / "props" / "trashbag_2k.gltf" / "trashbag_2k.gltf"
CACHE_DIR = Path("/tmp/echo_trash_usd_cache")
CORRIDOR_USD = CACHE_DIR / "corridor_wo_roof.usd"
TRASHBAG_USD = CACHE_DIR / "trashbag_2k.usd"


def _find_m0609_dir() -> Path:
    """환경변수(M0609_DIR) 또는 표준 워크스페이스 위치에서 M0609 로봇 폴더를 찾는다."""
    candidates = []
    if os.environ.get("M0609_DIR"):
        candidates.append(Path(os.environ["M0609_DIR"]))
    candidates.extend(
        [
            REPO_ROOT / "assets" / "robot" / "M0609",
            Path.home() / "cobot3_ws" / "isaacpjt" / "M0609",
        ]
    )
    for c in candidates:
        if (c / "robot" / "m0609_rg2_d455.usd").exists():
            return c
    raise FileNotFoundError(
        "M0609 로봇 에셋(m0609_rg2_d455.usd)을 찾을 수 없습니다. "
        "M0609_DIR 환경변수를 지정하거나 ~/cobot3_ws/isaacpjt/M0609 경로를 확인하세요."
    )


M0609_DIR = _find_m0609_dir()
ROBOT_USD = str(M0609_DIR / "robot" / "m0609_rg2_d455.usd")
URDF_PATH = str(M0609_DIR / "robot" / "m0609_rg2.urdf")
DESCRIPTION_PATH = str(M0609_DIR / "descriptor" / "m0609_robot_description.yaml")

ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
HOME_DEG = [0, 0, 90, 0, 90, 0]
TCP_FRAME = "gripper_center"
TARGET_ORIENT_LOCAL = euler_angles_to_quat(np.radians([180, 0, 180]))

# 복도 현관문(Door #2: x=-5.97, 벽 y=3.66, 문 y=3.92) 앞 배치 파라미터
BAG_SCALE = 0.65       # 20L 종량제 봉투 크기 (~34cm x 30cm x 37cm)
ROBOT_SCALE = 1.6      # 복도 비율에 맞춘 1.6배 M0609 + RG2 (벌림 폭 ~17.6cm)
FLOOR_Z = 0.01

ROBOT_POS = np.array([-5.97, 2.55, FLOOR_Z])
ROBOT_YAW_DEG = 90.0   # 로봇 정면(+X)이 현관문(+Y)을 바라보게 회전
ROBOT_ORI = euler_angles_to_quat(np.radians([0.0, 0.0, ROBOT_YAW_DEG]))
ROBOT_ROT = quat_to_rot_matrix(ROBOT_ORI)

BAG_INIT_POS = np.array([-5.97, 3.33, FLOOR_Z + 0.005])
BAG_INIT_ORI = euler_angles_to_quat(np.radians([90.0, 0.0, 0.0]))
# trashbag.bin 꼭짓점 분석 기반 묶인 리본(꽁지) 로컬 오프셋 (Y-up USD 기준, 매듭 잘록한 목 부위)
KNOT_LOCAL_USD = np.array([0.038, 0.495, -0.025]) * BAG_SCALE

# 로봇 오른쪽 90도 방향 복도 수거 트레이
TRAY_POS = np.array([-5.25, 2.55, FLOOR_Z + 0.005])

TOLERANCE_DEG = 1.8
CLOSE_FRAMES = 65
OPEN_MIN_FRAMES = 35
OPEN_MAX_FRAMES = 100


def ensure_usd_asset(src_path: Path, dst_usd: Path, merge_meshes: bool = False) -> str:
    """Collada(.dae) 또는 glTF(.gltf) 에셋이 캐시 USD로 없으면 자동 변환한다."""
    dst_usd.parent.mkdir(parents=True, exist_ok=True)
    if dst_usd.exists():
        return str(dst_usd)

    ctx = ac.AssetConverterContext()
    ctx.ignore_materials = False
    ctx.ignore_animations = True
    ctx.ignore_camera = True
    ctx.ignore_light = True
    ctx.merge_all_meshes = merge_meshes
    ctx.use_meter_as_world_unit = True

    task = ac.get_instance().create_converter_task(str(src_path), str(dst_usd), None, ctx)
    loop = asyncio.get_event_loop()
    ok = loop.run_until_complete(task.wait_until_finished())
    if not ok:
        raise RuntimeError(f"에셋 USD 변환 실패 ({src_path}): {task.get_error_message()}")
    return str(dst_usd)


# ============================================================
# (가) Task: 복도 + 로봇팔 + 20L 쓰레기봉투 + 트레이 씬 구성
# ============================================================
class CorridorDoorPickTask(BaseTask):
    def __init__(self, name: str, corridor_usd: str, trashbag_usd: str):
        super().__init__(name=name)
        self._corridor_usd = corridor_usd
        self._trashbag_usd = trashbag_usd

    def set_up_scene(self, scene):
        super().set_up_scene(scene)
        # 복도 카펫 높이(z=0.01)에 맞춘 물리 바닥면
        scene.add_default_ground_plane(z_position=FLOOR_Z)
        stage = omni.usd.get_context().get_stage()

        # 1) 복도 씬 로드 및 수평·원점 정렬 (17.1m x 8.18m x 3.12m)
        corridor_path = "/World/Corridor"
        add_reference_to_stage(usd_path=self._corridor_usd, prim_path=corridor_path)
        c_prim = stage.GetPrimAtPath(corridor_path)
        c_xf = UsdGeom.Xformable(c_prim)
        for op in c_xf.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                op.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            elif op.GetOpType() == UsdGeom.XformOp.TypeRotateX:
                op.Set(0.0)
            elif op.GetOpType() == UsdGeom.XformOp.TypeScale:
                op.Set(Gf.Vec3f(1.0, 1.0, 1.0))
            elif op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                op.Set(Gf.Vec3d(8.55186, -3.3187, 0.00634))

        # 2) 복도 문 앞 로봇팔 배치 (USD Xform 기존 op 정밀도에 맞춰 위치·회전·스케일 고정)
        robot_path = "/World/m0609_rg2_d455"
        add_reference_to_stage(usd_path=ROBOT_USD, prim_path=robot_path)
        r_prim = stage.GetPrimAtPath(robot_path)
        r_xf = UsdGeom.Xformable(r_prim)
        existing_ops = {op.GetOpType(): op for op in r_xf.GetOrderedXformOps()}
        t_op = existing_ops.get(UsdGeom.XformOp.TypeTranslate) or r_xf.AddTranslateOp()
        t_op.Set(Gf.Vec3d(float(ROBOT_POS[0]), float(ROBOT_POS[1]), float(ROBOT_POS[2])))
        o_op = existing_ops.get(UsdGeom.XformOp.TypeOrient) or r_xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        if o_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble:
            o_op.Set(Gf.Quatd(float(ROBOT_ORI[0]), Gf.Vec3d(float(ROBOT_ORI[1]), float(ROBOT_ORI[2]), float(ROBOT_ORI[3]))))
        else:
            o_op.Set(Gf.Quatf(float(ROBOT_ORI[0]), Gf.Vec3f(float(ROBOT_ORI[1]), float(ROBOT_ORI[2]), float(ROBOT_ORI[3]))))
        s_op = existing_ops.get(UsdGeom.XformOp.TypeScale) or r_xf.AddScaleOp()
        if s_op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat:
            s_op.Set(Gf.Vec3f(float(ROBOT_SCALE), float(ROBOT_SCALE), float(ROBOT_SCALE)))
        else:
            s_op.Set(Gf.Vec3d(float(ROBOT_SCALE), float(ROBOT_SCALE), float(ROBOT_SCALE)))

        # 스케일 증가에 맞춰 관절 드라이브 stiffness / damping / maxForce 보정
        arm_gain_mult = ROBOT_SCALE ** 3
        grip_gain_mult = ROBOT_SCALE ** 3.5
        for p in stage.Traverse():
            ppath = str(p.GetPath())
            if not ppath.startswith(robot_path):
                continue
            is_finger = "finger" in ppath.lower() or "gripper" in ppath.lower()
            mult = grip_gain_mult if is_finger else arm_gain_mult
            for drive_type in ("angular", "linear"):
                drive = UsdPhysics.DriveAPI.Get(p, drive_type)
                if drive:
                    for getter in (drive.GetStiffnessAttr, drive.GetDampingAttr, drive.GetMaxForceAttr):
                        attr = getter()
                        if attr and attr.HasValue():
                            val = attr.Get()
                            if val is not None and np.isfinite(val) and val > 0:
                                attr.Set(float(val) * mult)

        gripper = ParallelGripper(
            end_effector_prim_path=f"{robot_path}/gripper_body",
            joint_prim_names=["finger_joint"],
            joint_opened_positions=np.array([0.0]),
            joint_closed_positions=np.array([1.0]),
            use_mimic_joints=True,
        )
        self._robot = scene.add(
            SingleManipulator(
                prim_path=robot_path,
                name="m0609",
                end_effector_prim_path=f"{robot_path}/gripper_body",
                gripper=gripper,
            )
        )

        # 3) 로봇 옆 수거 트레이 시각 표시
        scene.add(
            VisualCuboid(
                prim_path="/World/CollectionTray",
                name="collection_tray",
                position=TRAY_POS,
                scale=np.array([0.45, 0.45, 0.01]),
                size=1.0,
                color=np.array([0.1, 0.75, 0.25]),
            )
        )

        # 4) 현관문 앞 20L 쓰레기봉투 (convexDecomposition 충돌체 + 고마찰 재질)
        bag_path = "/World/TrashBag20L"
        add_reference_to_stage(usd_path=self._trashbag_usd, prim_path=bag_path)
        bag_prim = stage.GetPrimAtPath(bag_path)
        UsdPhysics.RigidBodyAPI.Apply(bag_prim)
        UsdPhysics.MassAPI.Apply(bag_prim).CreateMassAttr(0.35)

        PhysicsMaterial(
            prim_path="/World/PhysicsMaterials/DoorBagMat",
            static_friction=2.2,
            dynamic_friction=1.8,
            restitution=0.02,
        )
        mat_shade = UsdShade.Material(stage.GetPrimAtPath("/World/PhysicsMaterials/DoorBagMat"))

        for p in stage.Traverse():
            if str(p.GetPath()).startswith(bag_path) and p.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(p)
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr().Set("convexDecomposition")
                UsdShade.MaterialBindingAPI.Apply(p).Bind(
                    mat_shade, UsdShade.Tokens.weakerThanDescendants, "physics"
                )

        self._bag = scene.add(
            SingleRigidPrim(
                prim_path=bag_path,
                name="trashbag_20l",
                position=BAG_INIT_POS,
                orientation=BAG_INIT_ORI,
                scale=np.array([BAG_SCALE] * 3),
            )
        )

        self._task_objects[self._robot.name] = self._robot
        self._task_objects[self._bag.name] = self._bag

    def post_reset(self):
        self._robot.set_world_pose(position=ROBOT_POS, orientation=ROBOT_ORI)
        home = np.zeros(self._robot.num_dof)
        for name, angle in zip(ARM_JOINTS, np.radians(HOME_DEG)):
            home[self._robot.get_dof_index(name)] = angle
        self._robot.set_joint_positions(home)
        self._robot.gripper.set_joint_positions(self._robot.gripper.joint_opened_positions)
        self._bag.set_world_pose(position=BAG_INIT_POS, orientation=BAG_INIT_ORI)

    def get_observations(self):
        bpos, bori = self._bag.get_world_pose()
        knot_pos = bpos + quat_to_rot_matrix(bori) @ KNOT_LOCAL_USD
        return {
            self._robot.name: {"joint_positions": self._robot.get_joint_positions()},
            self._bag.name: {"position": bpos, "knot_position": knot_pos},
        }

    def get_params(self):
        return {
            "robot_name": {"value": self._robot.name},
            "bag_name": {"value": self._bag.name},
        }


# ============================================================
# (나) Controller: 관절 선형 보간으로 리본 파지 및 수거 실행
# ============================================================
class SmoothStepController(BaseController):
    def __init__(self, name: str, gripper, arm_indices, steps):
        super().__init__(name)
        self._gripper = gripper
        self._arm_indices = arm_indices
        self._steps = steps
        self.reset()

    def reset(self):
        self.step = 0
        self._step_frames = 0
        self._start_deg = None

    def is_done(self):
        return self.step >= len(self._steps)

    def forward(self, current_arm, finger_rad):
        if self.is_done():
            return None

        _, kind, value, duration = self._steps[self.step]
        self._step_frames += 1

        if kind == "arm":
            if self._start_deg is None:
                self._start_deg = np.degrees(current_arm).copy()
            # 부드러운 보간 이동으로 리본 파지 중 흔들림 최소화
            alpha = min(1.0, self._step_frames / float(duration))
            cmd_deg = (1.0 - alpha) * self._start_deg + alpha * np.array(value, dtype=float)
            action = ArticulationAction(joint_positions=np.radians(cmd_deg), joint_indices=self._arm_indices)
            finished = (
                alpha >= 1.0 and np.max(np.abs(np.degrees(current_arm) - value)) < TOLERANCE_DEG
            ) or (self._step_frames > duration + 90)
        else:
            action = self._gripper.forward(action=value)
            if value == "open":
                finished = (self._step_frames >= OPEN_MIN_FRAMES and finger_rad < 0.06) or (
                    self._step_frames >= OPEN_MAX_FRAMES
                )
            else:
                finished = self._step_frames >= duration

        if finished:
            self.step += 1
            self._step_frames = 0
            self._start_deg = None
        return action


def solve_world_ik(ik_solver, label: str, world_pos, warm_start_rad):
    """월드 좌표를 로봇 베이스 로컬 좌표 및 URDF 스케일(/ROBOT_SCALE)로 변환해 IK를 푼다."""
    local_pos = ROBOT_ROT.T @ (np.array(world_pos, dtype=float) - ROBOT_POS)
    urdf_pos = local_pos / ROBOT_SCALE
    joints_rad, success = ik_solver.compute_inverse_kinematics(
        TCP_FRAME,
        urdf_pos,
        TARGET_ORIENT_LOCAL,
        warm_start=warm_start_rad,
    )
    if not success:
        raise RuntimeError(f"IK 실패 ({label}): world={world_pos}, local={local_pos}, urdf={urdf_pos}")
    joints_deg = np.degrees(joints_rad)
    print(f"IK | {label} | world={np.round(world_pos, 2).tolist()} -> {np.round(joints_deg).astype(int)} deg")
    return joints_deg, joints_rad


# ============================================================
# (다) 실행 진입점
# ============================================================
corridor_usd_str = ensure_usd_asset(CORRIDOR_DAE, CORRIDOR_USD, merge_meshes=False)
trashbag_usd_str = ensure_usd_asset(TRASHBAG_GLTF, TRASHBAG_USD, merge_meshes=True)

ik_solver = LulaKinematicsSolver(
    robot_description_path=DESCRIPTION_PATH,
    urdf_path=URDF_PATH,
)

world = World(
    stage_units_in_meters=1.0,
    physics_dt=1.0 / 120.0,
    rendering_dt=1.0 / 60.0,
)
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")

task = CorridorDoorPickTask(
    name="corridor_door_pick_env",
    corridor_usd=corridor_usd_str,
    trashbag_usd=trashbag_usd_str,
)
world.add_task(task)
world.reset()

set_camera_view(
    eye=np.array([-3.75, 1.45, 1.85]),
    target=np.array([-5.75, 3.05, 0.55]),
)

params = task.get_params()
robot_name = params["robot_name"]["value"]
bag_name = params["bag_name"]["value"]
robot = world.scene.get_object(robot_name)
arm = [robot.get_dof_index(name) for name in ARM_JOINTS]
finger_idx = robot.get_dof_index("finger_joint")

# 봉투 안착 30프레임 대기 후 리본 좌표 기반 경로 계획
for _ in range(30):
    world.step(render=True)

obs0 = world.get_observations()
knot = obs0[bag_name]["knot_position"]
print(f"문 앞 봉투 꽁지(리본) 감지 위치: x={knot[0]:.2f}, y={knot[1]:.2f}, z={knot[2]:.2f} m")

home_rad = np.radians(HOME_DEG)
right_ws = np.radians([-90, 20, 70, 0, 90, -90])

p_above, p_above_r = solve_world_ik(ik_solver, "리본 위 접근", [knot[0], knot[1], knot[2] + 0.28], home_rad)
p_grasp, p_grasp_r = solve_world_ik(ik_solver, "리본 매듭 잡기", [knot[0], knot[1], knot[2]], p_above_r)
p_lift, _ = solve_world_ik(ik_solver, "리본 들어올리기", [knot[0], knot[1], knot[2] + 0.34], p_grasp_r)
p_tray_above, p_ta_r = solve_world_ik(ik_solver, "트레이 위로 이동", [TRAY_POS[0], TRAY_POS[1], knot[2] + 0.34], right_ws)
p_tray_down, _ = solve_world_ik(ik_solver, "트레이에 내려놓기", [TRAY_POS[0], TRAY_POS[1], knot[2] + 0.06], p_ta_r)

STEPS = [
    ("리본 위 접근", "arm", p_above, 45),
    ("리본으로 하강", "arm", p_grasp, 45),
    ("그리퍼 닫기(리본 파지)", "gripper", "close", CLOSE_FRAMES),
    ("리본 들어올리기", "arm", p_lift, 75),
    ("트레이로 천천히 이동", "arm", p_tray_above, 100),
    ("트레이에 내려놓기", "arm", p_tray_down, 60),
    ("그리퍼 열기", "gripper", "open", OPEN_MAX_FRAMES),
    ("복귀 올라가기", "arm", p_tray_above, 45),
]

controller = SmoothStepController("smooth_controller", robot.gripper, arm, STEPS)
reset_needed = False
last_step = 0

while simulation_app.is_running():
    world.step(render=True)

    if world.is_stopped() and not reset_needed:
        reset_needed = True

    if world.is_playing():
        if reset_needed:
            world.reset()
            controller.reset()
            last_step = 0
            reset_needed = False
            print("reset 완료: 처음부터 다시 시작")

        obs = world.get_observations()
        cur_arm = obs[robot_name]["joint_positions"][arm]
        finger_rad = obs[robot_name]["joint_positions"][finger_idx]
        action = controller.forward(cur_arm, finger_rad)
        if action is not None:
            robot.apply_action(action)

        if controller.step != last_step:
            bx, by, bz = obs[bag_name]["position"]
            print(
                f"시각 {world.current_time:5.2f} s | {STEPS[last_step][0]} 끝"
                f" | 그리퍼 {finger_rad:.2f} rad | 봉투 ({bx:.2f}, {by:.2f}, z={bz:.2f})"
            )
            last_step = controller.step
            if controller.is_done():
                print("복도 문 앞 쓰레기봉투 리본 파지 및 수거 완료!")

simulation_app.close()
