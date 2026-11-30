"""손목 RealSense D455(그리퍼 하우징 위) 영상을 ROS 2 로 발행하는 그래프 추가 (11-30 jhk).

로봇 USD 는 안 건드림: 세션 레이어에 /World/WristCamGraph 만 만듦 (씬 다시 열면 사라짐 → setup_scene 다음에 다시 실행).
  OnPlaybackTick → 렌더 프로덕트(D455 컬러 카메라) → ROS2CameraHelper(rgb, depth) + CameraInfo
토픽 (⚠ ICD 미기재, 팀장 합의 필요 — 탐색 카메라를 차체 전방 → 손목으로 바꾸는 안):
  /arm_robot/wrist_camera/rgb/image_raw, /arm_robot/wrist_camera/depth/image_rect_raw, /arm_robot/wrist_camera/camera_info
사용: python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/wrist_cam_ros.py  (Play 전/후 상관없음)
"""
import builtins

import omni.graph.core as og
import omni.usd
from pxr import Sdf, Usd

GRAPH = "/World/WristCamGraph"
CAM_PRIM_SUFFIX = "Tool_2FGP20/Housing/realsense_d455/RSD455/Camera_OmniVision_OV9782_Color"
NS = "arm_robot/wrist_camera"
FRAME_ID = "wrist_camera_color_optical_frame"
WIDTH, HEIGHT = 640, 360            # 전방 카메라와 같은 해상도 (GPU 부담 최소)
FRAME_SKIP = 3                      # 렌더 프레임 몇 장마다 1장 발행 (60 Hz → 약 15 Hz, docs/10 권장 10~15 Hz)

st = omni.usd.get_context().get_stage()
st.SetEditTarget(Usd.EditTarget(st.GetSessionLayer()))
cam = f"{getattr(builtins, '_arm_prim', '/World/arm_amr/m0609_2fgp20')}/{CAM_PRIM_SUFFIX}"
if not st.GetPrimAtPath(cam).IsValid():
    raise RuntimeError(f"손목 카메라 prim 없음: {cam}")
if st.GetPrimAtPath(GRAPH).IsValid():
    st.RemovePrim(GRAPH)

K = og.Controller.Keys
og.Controller.edit({"graph_path": GRAPH, "evaluator_name": "execution"}, {
    K.CREATE_NODES: [
        ("Tick", "omni.graph.action.OnPlaybackTick"),
        ("Ctx", "isaacsim.ros2.bridge.ROS2Context"),
        ("RP", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
        ("RGB", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ("Depth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ("Info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
    ],
    K.CONNECT: [("Tick.outputs:tick", "RP.inputs:execIn")] + [
        c for n in ("RGB", "Depth", "Info") for c in (
            ("RP.outputs:execOut", f"{n}.inputs:execIn"),
            ("RP.outputs:renderProductPath", f"{n}.inputs:renderProductPath"),
            ("Ctx.outputs:context", f"{n}.inputs:context"))],
    K.SET_VALUES: [
        ("RP.inputs:width", WIDTH), ("RP.inputs:height", HEIGHT),
        ("RGB.inputs:type", "rgb"), ("RGB.inputs:topicName", "rgb/image_raw"),
        ("Depth.inputs:type", "depth"), ("Depth.inputs:topicName", "depth/image_rect_raw"),
        ("Info.inputs:topicName", "camera_info"),
    ] + [v for n in ("RGB", "Depth", "Info") for v in (
        (f"{n}.inputs:nodeNamespace", NS), (f"{n}.inputs:frameId", FRAME_ID), (f"{n}.inputs:frameSkipCount", FRAME_SKIP))],
})
st.GetPrimAtPath(f"{GRAPH}/RP").GetRelationship("inputs:cameraPrim").SetTargets([Sdf.Path(cam)])
print(f"[wrist_cam] {cam} → /{NS}/rgb/image_raw, depth/image_rect_raw, camera_info ({WIDTH}x{HEIGHT}, {FRAME_SKIP}장마다 1장)")
