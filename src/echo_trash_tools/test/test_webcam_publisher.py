"""echo_trash_tools webcam_publisher 단위·노드 테스트 (정지 이미지 모드 + 네임스페이스 리매핑)."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

from echo_trash_tools.webcam_publisher import (
    WebcamPublisherNode,
    bgr_to_compressed_msg,
    bgr_to_raw_msg,
    make_camera_info_msg,
    make_fake_depth_msg,
)
from std_msgs.msg import Header


def test_webcam_message_builders():
    img = np.full((60, 80, 3), 120, dtype=np.uint8)
    hdr = Header(frame_id="test_cam")
    raw = bgr_to_raw_msg(img, hdr)
    assert raw.width == 80 and raw.height == 60 and raw.encoding == "bgr8"

    comp = bgr_to_compressed_msg(img, hdr, jpeg_quality=80)
    assert comp.format == "jpeg" and len(comp.data) > 0
    dec = cv2.imdecode(np.frombuffer(bytes(comp.data), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec.shape == (60, 80, 3)

    depth = make_fake_depth_msg(80, 60, 0.9, hdr)
    assert depth.encoding == "32FC1" and len(depth.data) == 80 * 60 * 4

    info = make_camera_info_msg(80, 60, hdr)
    assert info.width == 80 and info.height == 60 and info.k[0] > 0.0


def test_webcam_publisher_namespace_remapping(tmp_path: Path):
    sample_path = tmp_path / "sample.png"
    cv2.imwrite(str(sample_path), np.full((48, 64, 3), 90, dtype=np.uint8))

    rclpy.init(
        args=[
            "--ros-args",
            "-r",
            "__ns:=/arm_robot/wrist_camera",
            "-p",
            f"image_path:={sample_path}",
            "-p",
            "fps:=20.0",
        ]
    )
    try:
        pub_node = WebcamPublisherNode()
        sub_node = Node("test_webcam_sub")
        got = {"raw": None, "comp": None, "depth": None, "info": None}

        sub_node.create_subscription(
            Image, "/arm_robot/wrist_camera/rgb/image_raw",
            lambda m: got.__setitem__("raw", m), qos_profile_sensor_data,
        )
        sub_node.create_subscription(
            CompressedImage, "/arm_robot/wrist_camera/rgb/image_raw/compressed",
            lambda m: got.__setitem__("comp", m), qos_profile_sensor_data,
        )
        sub_node.create_subscription(
            Image, "/arm_robot/wrist_camera/depth/image_rect_raw",
            lambda m: got.__setitem__("depth", m), qos_profile_sensor_data,
        )
        sub_node.create_subscription(
            CameraInfo, "/arm_robot/wrist_camera/camera_info",
            lambda m: got.__setitem__("info", m), qos_profile_sensor_data,
        )

        exe = SingleThreadedExecutor()
        exe.add_node(pub_node)
        exe.add_node(sub_node)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0 and any(v is None for v in got.values()):
            exe.spin_once(timeout_sec=0.05)

        assert all(v is not None for v in got.values()), f"미수신 토픽 존재: {got}"
        assert got["raw"].header.stamp == got["comp"].header.stamp == got["depth"].header.stamp == got["info"].header.stamp
        assert got["raw"].header.frame_id == "wrist_camera_optical_frame"

        exe.remove_node(pub_node)
        exe.remove_node(sub_node)
        pub_node.destroy_node()
        sub_node.destroy_node()
    finally:
        rclpy.shutdown()
