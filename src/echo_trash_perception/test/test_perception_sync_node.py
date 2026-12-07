"""Layer 1 & Layer 2 단위·노드 테스트: 동기 링버퍼 · TF2 · Detection3DArray · PointCloud2.

GPU · 가중치 파일 · Isaac Sim 없이 Mock Perceptor로 실제 EchoPerceptionNode의
ROS 2 토픽 동기화(ApproximateTimeSynchronizer), TF2 좌표 변환, Trigger 서비스,
표준 출력(Detection3DArray + PointCloud2)을 전량 검증한다.
"""
from __future__ import annotations

import time
from typing import List

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import TransformStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Header
from std_srvs.srv import Trigger
import tf2_ros
from vision_msgs.msg import Detection3DArray

from echo_trash_perception.nodes.perception_node import (
    SRV_TRIGGER,
    TOPIC_DEPTH,
    TOPIC_DETECTIONS_3D,
    TOPIC_INFO,
    TOPIC_RGB,
    TOPIC_TARGET_CLOUD,
    EchoPerceptionNode,
)
from echo_trash_perception.nodes.sync_buffer import (
    SyncedFrame,
    SyncedFrameBuffer,
    build_detection3d,
    build_detection3d_array,
    build_pointcloud2,
    mask_depth_to_points_3d,
)
from echo_trash_perception.perceptors.base import RawDetection


class _MockPerceptor:
    """GPU 없이 고정 마스크 2종(trash_bag + parcel_box)을 반환하는 테스트용 Mock."""

    def __init__(self) -> None:
        self.conf_threshold = 0.50

    def predict_raw(self, rgb_u8: np.ndarray) -> List[RawDetection]:
        H, W = rgb_u8.shape[:2]
        m_bag = np.zeros((H, W), dtype=bool)
        m_bag[20:30, 30:40] = True  # 10x10 = 100 px centered at (u=34.5, v=24.5)
        m_box = np.zeros((H, W), dtype=bool)
        m_box[5:10, 5:10] = True    # 5x5 = 25 px
        return [
            RawDetection(class_id=0, class_name="trash_bag", conf=0.96, bbox_xyxy=(30, 20, 40, 30), mask=m_bag),
            RawDetection(class_id=1, class_name="parcel_box", conf=0.88, bbox_xyxy=(5, 5, 10, 10), mask=m_box),
        ]


# ---------------------------------------------------------------------------
# Layer 1: 순수 로직 단위테스트
# ---------------------------------------------------------------------------
def test_sync_buffer_and_builders():
    buf = SyncedFrameBuffer(maxlen=3)
    for i in range(5):
        t = TimeMsg(sec=10 + i, nanosec=0)
        buf.push(SyncedFrame(t, (10 + i) * 10**9, "cam", np.zeros((8, 8, 3), np.uint8),
                             np.ones((8, 8), np.float32), (100.0, 100.0, 4.0, 4.0), float(i)))
    assert len(buf) == 3
    assert buf.latest().stamp.sec == 14
    assert [f.stamp.sec for f in buf.latest_n(2)] == [13, 14]

    mask = np.zeros((10, 10), dtype=bool)
    mask[4:6, 4:6] = True
    depth = np.full((10, 10), 1.0, dtype=np.float32)
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [1.0, 2.0, 0.0]
    pts = mask_depth_to_points_3d(mask, depth, (100.0, 100.0, 4.5, 4.5), T_target_cam=T)
    assert pts.shape == (4, 3)
    assert np.allclose(np.median(pts, axis=0), [1.0, 2.0, 1.0], atol=1e-3)

    hdr = Header(stamp=TimeMsg(sec=1, nanosec=0), frame_id="map")
    pc2 = build_pointcloud2(pts, hdr)
    assert pc2.width == 4 and len(pc2.data) == 4 * 12
    arr = build_detection3d_array([build_detection3d("trash_bag", 0.95, pts, hdr, "0")], hdr)
    assert len(arr.detections) == 1
    assert arr.detections[0].results[0].hypothesis.class_id == "trash_bag"


# ---------------------------------------------------------------------------
# Layer 2: 실제 rclpy 노드 + ApproximateTimeSynchronizer + TF2 + Trigger Mock 테스트
# ---------------------------------------------------------------------------
def test_perception_node_sync_tf2_and_standard_outputs():
    rclpy.init()
    try:
        # publish_debug_image=False 로 디버그 타이머 비활성
        node = EchoPerceptionNode(perceptor=_MockPerceptor())
        node.publish_debug_image = False

        peer = Node("mock_perception_test_peer")
        pub_rgb = peer.create_publisher(Image, TOPIC_RGB, qos_profile_sensor_data)
        pub_depth = peer.create_publisher(Image, TOPIC_DEPTH, qos_profile_sensor_data)
        pub_info = peer.create_publisher(CameraInfo, TOPIC_INFO, qos_profile_sensor_data)

        tf_br = tf2_ros.StaticTransformBroadcaster(peer)
        tf_msg = TransformStamped()
        tf_msg.header.stamp = TimeMsg(sec=100, nanosec=0)
        tf_msg.header.frame_id = "map"
        tf_msg.child_frame_id = "wrist_camera_optical_frame"
        tf_msg.transform.translation.x = 2.0
        tf_msg.transform.translation.y = -1.0
        tf_msg.transform.translation.z = 0.5
        tf_msg.transform.rotation.w = 1.0
        tf_br.sendTransform(tf_msg)

        got_det3d: List[Detection3DArray] = []
        got_cloud: List[PointCloud2] = []
        peer.create_subscription(Detection3DArray, TOPIC_DETECTIONS_3D, got_det3d.append, 10)
        peer.create_subscription(PointCloud2, TOPIC_TARGET_CLOUD, got_cloud.append, 10)
        cli = peer.create_client(Trigger, SRV_TRIGGER)

        ex = SingleThreadedExecutor()
        ex.add_node(node)
        ex.add_node(peer)

        assert cli.wait_for_service(timeout_sec=3.0)

        # 동일 타임스탬프 RGB · Depth · CameraInfo 1쌍 발행 (64x48)
        H, W = 48, 64
        stamp = TimeMsg(sec=100, nanosec=500_000_000)

        rgb_msg = Image()
        rgb_msg.header = Header(stamp=stamp, frame_id="wrist_camera_optical_frame")
        rgb_msg.height, rgb_msg.width, rgb_msg.encoding, rgb_msg.step = H, W, "bgr8", W * 3
        rgb_msg.data = np.zeros((H, W, 3), dtype=np.uint8).tobytes()

        depth_msg = Image()
        depth_msg.header = Header(stamp=stamp, frame_id="wrist_camera_optical_frame")
        depth_msg.height, depth_msg.width, depth_msg.encoding, depth_msg.step = H, W, "32FC1", W * 4
        depth_msg.data = np.full((H, W), 0.80, dtype=np.float32).tobytes()

        info_msg = CameraInfo()
        info_msg.header = Header(stamp=stamp, frame_id="wrist_camera_optical_frame")
        info_msg.height, info_msg.width = H, W
        info_msg.k = [100.0, 0.0, 34.5, 0.0, 100.0, 24.5, 0.0, 0.0, 1.0]

        t0 = time.monotonic()
        while len(node._sync_buf) == 0 and (time.monotonic() - t0) < 3.0:
            pub_rgb.publish(rgb_msg)
            pub_depth.publish(depth_msg)
            pub_info.publish(info_msg)
            ex.spin_once(timeout_sec=0.05)

        assert len(node._sync_buf) >= 1, "ApproximateTimeSynchronizer did not receive synced RGB-D"

        # Trigger 서비스 호출
        fut = cli.call_async(Trigger.Request())
        t1 = time.monotonic()
        while (not fut.done() or not got_det3d or not got_cloud) and (time.monotonic() - t1) < 3.0:
            ex.spin_once(timeout_sec=0.05)

        assert fut.done() and fut.result().success, f"Trigger failed: {fut.result()}"
        assert len(got_det3d) == 1 and len(got_cloud) == 1

        arr = got_det3d[0]
        pc2 = got_cloud[0]
        assert arr.header.frame_id == "map"
        assert pc2.header.frame_id == "map"
        assert arr.header.stamp == stamp and pc2.header.stamp == stamp
        assert len(arr.detections) == 2
        assert pc2.width == 100  # 10x10 trash_bag mask

        bag_det = [d for d in arr.detections if d.results[0].hypothesis.class_id == "trash_bag"][0]
        # Optical center (u=34.5, v=24.5, z=0.80) + TF translation (2.0, -1.0, 0.5) -> (2.0, -1.0, 1.3)
        pos = bag_det.bbox.center.position
        assert abs(pos.x - 2.0) < 0.02
        assert abs(pos.y - (-1.0)) < 0.02
        assert abs(pos.z - 1.3) < 0.02

        ex.shutdown()
        node.destroy_node()
        peer.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
