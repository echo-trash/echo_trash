"""[디버그용 ROS 2 카메라 생성, 시점 이동 및 외부 키보드 텔레옵 수신]

원격 개인 노트북(10.10.0.3)에서 cam_teleop_capture.py 로 실시간 영상을 보면서
키보드로 카메라를 움직이고 스페이스바로 캡처할 수 있도록 Isaac Sim 측 카메라와
ROS 2 브리지를 구성합니다.

1. /World/DebugCamRig/DebugCam 카메라와 OmniGraph(ROS2CameraHelper)가 없을 때만 생성합니다.
2. /debug/trash_cam/rgb 로 영상을 송출하고, /debug/trash_cam/cmd_pose (geometry_msgs/Pose)
   토픽을 구독해 외부 키보드 조종 명령을 실시간으로 카메라에 반영합니다.
"""

from typing import Optional, Tuple

import omni.graph.core as og
import omni.kit.app
import omni.timeline
import omni.usd
from isaacsim.core.utils.extensions import enable_extension
from pxr import Gf, Sdf, Usd, UsdGeom

# ============================================================
# 상단 설정 상수
# ============================================================
TARGET_PRIM_PATH = "/World/TrashBags/TrashBag_01"
FALLBACK_TARGET_POS = (20.0, 0.0, 0.12)  # 타겟 프림이 없을 때 바라볼 기본 좌표 (Zone B)

CAM_RIG_PATH = "/World/DebugCamRig"
CAM_PRIM_PATH = "/World/DebugCamRig/DebugCam"
GRAPH_PATH = "/World/DebugCamRig/DebugCamGraph"

ROS2_RGB_TOPIC = "/debug/trash_cam/rgb"
ROS2_CMD_POSE_TOPIC = "/debug/trash_cam/cmd_pose"
ROS2_FRAME_ID = "debug_trash_cam"
RENDER_RESOLUTION = (640, 360)
AUTO_PLAY = True  # OnPlaybackTick이 돌도록 Stop 상태면 자동으로 Play 시작

# 초기 카메라 상대 위치 (dx, dy, dz) [m]
CAM_OFFSET_FROM_TARGET: Tuple[float, float, float] = (-1.10, 0.85, 0.70)
TARGET_LOOK_Z_OFFSET = 0.15


def _get_prim_world_pos(stage: Usd.Stage, prim_path: str) -> Optional[Gf.Vec3d]:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return None
    mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return mat.ExtractTranslation()


def _set_camera_pose_matrix(cam_prim: Usd.Prim, mat: Gf.Matrix4d) -> None:
    """매 프레임 ClearXformOpOrder 시 렌더러가 끊기는 것을 막기 위해 기존 TransformOp 값만 갱신합니다."""
    xformable = UsdGeom.Xformable(cam_prim)
    ops = xformable.GetOrderedXformOps()
    if len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform:
        ops[0].Set(mat)
    else:
        xformable.ClearXformOpOrder()
        xformable.AddTransformOp().Set(mat)


def _set_camera_look_at(cam_prim: Usd.Prim, cam_pos: Gf.Vec3d, target_pos: Gf.Vec3d) -> None:
    """USD 카메라(-Z 전방, +Y 상방)가 target_pos를 바라보도록 Transform을 설정합니다."""
    forward = (target_pos - cam_pos).GetNormalized()
    world_up = Gf.Vec3d(0.0, 0.0, 1.0)
    if abs(Gf.Dot(forward, world_up)) > 0.99:
        world_up = Gf.Vec3d(0.0, 1.0, 0.0)
    right = Gf.Cross(forward, world_up).GetNormalized()
    up = Gf.Cross(right, forward).GetNormalized()

    rot_mat = Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        up[0], up[1], up[2], 0.0,
        -forward[0], -forward[1], -forward[2], 0.0,
        cam_pos[0], cam_pos[1], cam_pos[2], 1.0,
    )
    _set_camera_pose_matrix(cam_prim, rot_mat)


def _ensure_ros2_camera_graph(stage: Usd.Stage, force_recreate: bool = True) -> None:
    """OmniGraph Action Graph(OnTick 기반)를 생성해 Stop/Play 무관하게 RGB 토픽을 발행합니다."""
    enable_extension("isaacsim.ros2.bridge")
    if stage.GetPrimAtPath(GRAPH_PATH).IsValid():
        if not force_recreate:
            print(f"[DebugCam] 유지: 기존 OmniGraph 사용 ({GRAPH_PATH})")
            return
        stage.RemovePrim(Sdf.Path(GRAPH_PATH))

    keys = og.Controller.Keys
    og.Controller.edit(
        {
            "graph_path": GRAPH_PATH,
            "evaluator_name": "execution",
        },
        {
            keys.CREATE_NODES: [
                ("OnTick", "omni.graph.action.OnTick"),
                ("CreateRenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("ROS2CameraHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),
            ],
            keys.SET_VALUES: [
                ("CreateRenderProduct.inputs:cameraPrim", [Sdf.Path(CAM_PRIM_PATH)]),
                ("CreateRenderProduct.inputs:width", RENDER_RESOLUTION[0]),
                ("CreateRenderProduct.inputs:height", RENDER_RESOLUTION[1]),
                ("CreateRenderProduct.inputs:enabled", True),
                ("ROS2CameraHelper.inputs:topicName", ROS2_RGB_TOPIC),
                ("ROS2CameraHelper.inputs:frameId", ROS2_FRAME_ID),
                ("ROS2CameraHelper.inputs:type", "rgb"),
                ("ROS2CameraHelper.inputs:enabled", True),
            ],
            keys.CONNECT: [
                ("OnTick.outputs:tick", "CreateRenderProduct.inputs:execIn"),
                ("CreateRenderProduct.outputs:execOut", "ROS2CameraHelper.inputs:execIn"),
                (
                    "CreateRenderProduct.outputs:renderProductPath",
                    "ROS2CameraHelper.inputs:renderProductPath",
                ),
            ],
        },
    )
    print(f"[DebugCam] 생성: OmniGraph OnTick ({GRAPH_PATH}) -> 토픽 '{ROS2_RGB_TOPIC}'")


def _ensure_cmd_pose_subscriber() -> None:
    """외부 키보드 텔레옵(/debug/trash_cam/cmd_pose)을 받아 카메라 포즈를 실시간 갱신합니다."""
    import rclpy
    from geometry_msgs.msg import Pose
    from rclpy.qos import QoSProfile, ReliabilityPolicy

    if not rclpy.ok():
        rclpy.init()

    # 재실행 시 기존 핸들/노드 정리
    old_sub = globals().get("_DEBUG_CAM_UPDATE_SUB")
    if old_sub is not None:
        old_sub.unsubscribe()
        globals()["_DEBUG_CAM_UPDATE_SUB"] = None

    old_node = globals().get("_DEBUG_CAM_ROS_NODE")
    if old_node is not None:
        try:
            old_node.destroy_node()
        except Exception:
            pass

    node = rclpy.create_node("isaac_debug_cam_pose_rx")
    latest_pose = {"msg": None}

    def _on_pose(msg: Pose) -> None:
        latest_pose["msg"] = msg

    cmd_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(Pose, ROS2_CMD_POSE_TOPIC, _on_pose, cmd_qos)
    globals()["_DEBUG_CAM_ROS_NODE"] = node

    def _on_update(_event) -> None:
        try:
            if not rclpy.ok():
                return
            for _ in range(5):
                rclpy.spin_once(node, timeout_sec=0.0)
            msg = latest_pose["msg"]
            if msg is None:
                return
            latest_pose["msg"] = None

            stage = omni.usd.get_context().get_stage()
            if stage is None:
                return
            cam_prim = stage.GetPrimAtPath(CAM_PRIM_PATH)
            if not cam_prim.IsValid():
                return

            q = Gf.Quatd(msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z)
            ros_rot = Gf.Matrix3d(q)
            ros_fwd = ros_rot.GetRow(0)
            ros_left = ros_rot.GetRow(1)
            ros_up = ros_rot.GetRow(2)

            usd_right = -ros_left
            usd_up = ros_up
            usd_back = -ros_fwd
            pos = Gf.Vec3d(msg.position.x, msg.position.y, msg.position.z)

            mat = Gf.Matrix4d(
                usd_right[0], usd_right[1], usd_right[2], 0.0,
                usd_up[0], usd_up[1], usd_up[2], 0.0,
                usd_back[0], usd_back[1], usd_back[2], 0.0,
                pos[0], pos[1], pos[2], 1.0,
            )
            _set_camera_pose_matrix(cam_prim, mat)
        except Exception as exc:
            print(f"[DebugCam][WARN] cmd_pose 처리 예외 무시: {exc}")

    app = omni.kit.app.get_app()
    globals()["_DEBUG_CAM_UPDATE_SUB"] = (
        app.get_update_event_stream().create_subscription_to_pop(_on_update, name="debug_cam_pose_rx")
    )
    print(f"[DebugCam] 텔레옵 구독 대기 중: '{ROS2_CMD_POSE_TOPIC}'")


def setup_or_move_debug_cam() -> None:
    """디버그 카메라와 ROS 2 송/수신을 보장하고, 초기 상대 좌표로 카메라를 배치합니다."""
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        print("[DebugCam] 열린 Stage가 없습니다. 먼저 01_env_setup_base.py를 실행하세요.")
        return

    if not stage.GetPrimAtPath(CAM_RIG_PATH).IsValid():
        UsdGeom.Xform.Define(stage, CAM_RIG_PATH)

    cam_schema = UsdGeom.Camera.Define(stage, CAM_PRIM_PATH)
    cam_schema.CreateFocalLengthAttr(24.0)
    cam_prim = cam_schema.GetPrim()

    target_pos = _get_prim_world_pos(stage, TARGET_PRIM_PATH)
    if target_pos is None:
        target_pos = Gf.Vec3d(*FALLBACK_TARGET_POS)
        print(f"[DebugCam] '{TARGET_PRIM_PATH}' 미발견 -> 기본 좌표 {FALLBACK_TARGET_POS} 기준")

    look_at = Gf.Vec3d(target_pos[0], target_pos[1], target_pos[2] + TARGET_LOOK_Z_OFFSET)
    cam_pos = Gf.Vec3d(
        target_pos[0] + CAM_OFFSET_FROM_TARGET[0],
        target_pos[1] + CAM_OFFSET_FROM_TARGET[1],
        target_pos[2] + CAM_OFFSET_FROM_TARGET[2],
    )
    _set_camera_look_at(cam_prim, cam_pos, look_at)
    print(
        f"[DebugCam] 초기 위치: cam={tuple(round(v, 2) for v in cam_pos)} "
        f"-> look_at={tuple(round(v, 2) for v in look_at)}"
    )

    _ensure_ros2_camera_graph(stage)
    _ensure_cmd_pose_subscriber()

    tl = omni.timeline.get_timeline_interface()
    if AUTO_PLAY and not tl.is_playing():
        tl.play()
        print("[DebugCam] 시뮬레이션 Play 시작 -> ROS 2 토픽 발행 중")


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    setup_or_move_debug_cam()
