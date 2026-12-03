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
from pxr import Sdf, Semantics, Usd

GRAPH = "/World/WristCamGraph"
CAM_PRIM_SUFFIX = "Tool_2FGP20/Housing/realsense_d455/RSD455/Camera_OmniVision_OV9782_Color"
NS = "arm_robot/wrist_camera"
FRAME_ID = "wrist_camera_color_optical_frame"
WIDTH, HEIGHT = 640, 360            # 전방 카메라와 같은 해상도 (GPU 부담 최소)
FRAME_SKIP = 3                      # 렌더 프레임 몇 장마다 1장 발행 (60 Hz → 약 15 Hz, docs/10 권장 10~15 Hz)


def _tag_semantic(prim, cls_name: str) -> None:
    """세션 레이어에 Isaac Sim SemanticsAPI(class=<cls_name>) 부착 (원본 USD 미변경)."""
    if not prim or not prim.IsValid():
        return
    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem.CreateSemanticTypeAttr().Set("class")
    sem.CreateSemanticDataAttr().Set(cls_name)


def _auto_tag_scene_objects(stage) -> dict:
    """실제 시나리오 씬의 4클래스 오브젝트에 시맨틱 라벨 자동 부착 (instance_seg GT 생성용)."""
    counts = {"trash_bag": 0, "fire_extinguisher": 0, "parcel_box": 0, "bicycle": 0}
    # 1) 봉투 (/World/test_bags/*)
    tb_root = stage.GetPrimAtPath("/World/test_bags")
    if tb_root.IsValid():
        for c in tb_root.GetChildren():
            _tag_semantic(c, "trash_bag")
            counts["trash_bag"] += 1
    # 2) 복도 장애물 (/World/Corridor_All/Obstacles/*)
    obs_root = stage.GetPrimAtPath("/World/Corridor_All/Obstacles")
    if obs_root.IsValid():
        for c in obs_root.GetChildren():
            nm = c.GetName().lower()
            if "bicycle" in nm or "bike" in nm:
                _tag_semantic(c, "bicycle")
                counts["bicycle"] += 1
            elif "cardboard" in nm or "parcel" in nm:
                _tag_semantic(c, "parcel_box")
                counts["parcel_box"] += 1
            elif "extinguish" in nm:
                # FireExtinguisher_01 하위에 개별 소화기(_2_low, _2_low_01, _2_low_02)가 있으면 개별 태깅
                sub_tagged = False
                for p in Usd.PrimRange(c):
                    if p.GetName().startswith("_2_low"):
                        _tag_semantic(p, "fire_extinguisher")
                        counts["fire_extinguisher"] += 1
                        sub_tagged = True
                if not sub_tagged:
                    _tag_semantic(c, "fire_extinguisher")
                    counts["fire_extinguisher"] += 1
    return counts


st = omni.usd.get_context().get_stage()
st.SetEditTarget(Usd.EditTarget(st.GetSessionLayer()))
sem_counts = _auto_tag_scene_objects(st)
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
        ("InstSeg", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ("Info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
    ],
    K.CONNECT: [("Tick.outputs:tick", "RP.inputs:execIn")] + [
        c for n in ("RGB", "Depth", "InstSeg", "Info") for c in (
            ("RP.outputs:execOut", f"{n}.inputs:execIn"),
            ("RP.outputs:renderProductPath", f"{n}.inputs:renderProductPath"),
            ("Ctx.outputs:context", f"{n}.inputs:context"))],
    K.SET_VALUES: [
        ("RP.inputs:width", WIDTH), ("RP.inputs:height", HEIGHT),
        ("RGB.inputs:type", "rgb"), ("RGB.inputs:topicName", "rgb/image_raw"),
        ("Depth.inputs:type", "depth"), ("Depth.inputs:topicName", "depth/image_rect_raw"),
        ("InstSeg.inputs:type", "instance_segmentation"), ("InstSeg.inputs:topicName", "instance_seg"),
        ("InstSeg.inputs:enableSemanticLabels", True), ("InstSeg.inputs:semanticLabelsTopicName", "instance_seg_labels"),
        ("Info.inputs:topicName", "camera_info"),
    ] + [v for n in ("RGB", "Depth", "InstSeg", "Info") for v in (
        (f"{n}.inputs:nodeNamespace", NS), (f"{n}.inputs:frameId", FRAME_ID), (f"{n}.inputs:frameSkipCount", FRAME_SKIP))],
})
st.GetPrimAtPath(f"{GRAPH}/RP").GetRelationship("inputs:cameraPrim").SetTargets([Sdf.Path(cam)])
print(f"[wrist_cam] {cam} → /{NS}/rgb/image_raw, depth/image_rect_raw, instance_seg, instance_seg_labels, camera_info ({WIDTH}x{HEIGHT}, skip={FRAME_SKIP}, sem={sem_counts})")
