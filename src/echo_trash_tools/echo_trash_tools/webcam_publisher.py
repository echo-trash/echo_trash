"""범용 ROS 2 웹캠(및 샘플 이미지) 카메라 퍼블리셔 테스트 노드.

상대 토픽 이름(`rgb/image_raw`, `rgb/image_raw/compressed`, `depth/image_rect_raw`, `camera_info`)을
발행하므로 실행 시 네임스페이스(`-r __ns:=/arm_robot/wrist_camera`)나 개별 토픽 리매핑(`-r ...`)만으로
프로젝트 내 어떤 비전/인지 노드에도 즉시 연결해 테스트할 수 있습니다.

실행 예시:
  # 1) 기본 실행 (/rgb/image_raw, /rgb/image_raw/compressed, /depth/image_rect_raw, /camera_info)
  ros2 run echo_trash_tools webcam_publisher

  # 2) 손목 카메라 네임스페이스로 한 번에 리매핑 (perception_node 연동)
  ros2 run echo_trash_tools webcam_publisher --ros-args -r __ns:=/arm_robot/wrist_camera

  # 3) 웹캠 대신 로컬 샘플 이미지 반복 발행
  ros2 run echo_trash_tools webcam_publisher --ros-args \
      -r __ns:=/arm_robot/wrist_camera \
      -p image_path:=/path/to/sample.jpg
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster

# 상대 토픽명 (네임스페이스 -r __ns:=... 로 일괄 리매핑 가능)
TOPIC_RGB_RAW = "rgb/image_raw"
TOPIC_RGB_COMPRESSED = "rgb/image_raw/compressed"
TOPIC_DEPTH_RECT = "depth/image_rect_raw"
TOPIC_CAMERA_INFO = "camera_info"


def bgr_to_raw_msg(bgr: np.ndarray, header: Header) -> Image:
    """OpenCV BGR 이미지를 sensor_msgs/Image(bgr8)로 변환."""
    arr = np.ascontiguousarray(bgr, dtype=np.uint8)
    msg = Image()
    msg.header = header
    msg.height, msg.width = int(arr.shape[0]), int(arr.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = int(arr.shape[1] * 3)
    msg.data = arr.tobytes()
    return msg


def bgr_to_compressed_msg(bgr: np.ndarray, header: Header, jpeg_quality: int = 85) -> CompressedImage:
    """OpenCV BGR 이미지를 JPEG sensor_msgs/CompressedImage로 인코딩."""
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("JPEG 인코딩 실패")
    msg = CompressedImage()
    msg.header = header
    msg.format = "jpeg"
    msg.data = buf.tobytes()
    return msg


def make_fake_depth_msg(width: int, height: int, depth_m: float, header: Header) -> Image:
    """RGB-D 동기화 테스트용 균일 깊이(32FC1, meter) 이미지 생성."""
    arr = np.full((height, width), float(depth_m), dtype=np.float32)
    msg = Image()
    msg.header = header
    msg.height, msg.width = int(height), int(width)
    msg.encoding = "32FC1"
    msg.is_bigendian = 0
    msg.step = int(width * 4)
    msg.data = arr.tobytes()
    return msg


def make_camera_info_msg(
    width: int,
    height: int,
    header: Header,
    fx: Optional[float] = None,
    fy: Optional[float] = None,
) -> CameraInfo:
    """핀홀 내부 파라미터(K, P)를 채운 CameraInfo 생성."""
    f = float(width) * 0.85
    fx_v = float(fx) if fx and fx > 0.0 else f
    fy_v = float(fy) if fy and fy > 0.0 else f
    cx_v = float(width) * 0.5
    cy_v = float(height) * 0.5

    msg = CameraInfo()
    msg.header = header
    msg.width, msg.height = int(width), int(height)
    msg.distortion_model = "plumb_bob"
    msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg.k = [fx_v, 0.0, cx_v, 0.0, fy_v, cy_v, 0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [fx_v, 0.0, cx_v, 0.0, 0.0, fy_v, cy_v, 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


class WebcamPublisherNode(Node):
    """웹캠(또는 정지 이미지)을 ROS 2 표준 카메라 토픽 + 정적 TF로 발행하는 노드."""

    def __init__(self) -> None:
        super().__init__("webcam_publisher")

        # 파라미터 선언
        self.declare_parameter("device_index", 0)
        self.declare_parameter("image_path", "")
        self.declare_parameter("fps", 10.0)
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 480)
        self.declare_parameter("frame_id", "wrist_camera_optical_frame")
        self.declare_parameter("parent_frame", "map")
        self.declare_parameter("publish_tf", True)
        self.declare_parameter("publish_raw", True)
        self.declare_parameter("publish_compressed", True)
        self.declare_parameter("jpeg_quality", 85)
        self.declare_parameter("publish_fake_depth", True)
        self.declare_parameter("fake_depth_m", 0.85)
        self.declare_parameter("fx", 0.0)
        self.declare_parameter("fy", 0.0)

        self.device_index = int(self.get_parameter("device_index").value)
        self.image_path = str(self.get_parameter("image_path").value).strip()
        self.fps = max(0.5, float(self.get_parameter("fps").value))
        self.req_width = int(self.get_parameter("width").value)
        self.req_height = int(self.get_parameter("height").value)
        self.frame_id = str(self.get_parameter("frame_id").value).strip() or "camera_optical_frame"
        self.parent_frame = str(self.get_parameter("parent_frame").value).strip() or "map"
        self.publish_tf = bool(self.get_parameter("publish_tf").value)
        self.publish_raw = bool(self.get_parameter("publish_raw").value)
        self.publish_compressed = bool(self.get_parameter("publish_compressed").value)
        self.jpeg_quality = max(10, min(100, int(self.get_parameter("jpeg_quality").value)))
        self.publish_fake_depth = bool(self.get_parameter("publish_fake_depth").value)
        self.fake_depth_m = float(self.get_parameter("fake_depth_m").value)
        self.fx = float(self.get_parameter("fx").value)
        self.fy = float(self.get_parameter("fy").value)

        # 입력 소스 초기화 (정지 이미지 또는 웹캠)
        self._static_frame: Optional[np.ndarray] = None
        self._cap: Optional[cv2.VideoCapture] = None
        if self.image_path:
            p = Path(self.image_path).expanduser().resolve()
            img = cv2.imread(str(p))
            if img is None:
                raise RuntimeError(f"이미지를 읽을 수 없습니다: {p}")
            self._static_frame = img
            self.get_logger().info(f"정지 이미지 모드: {p} ({img.shape[1]}x{img.shape[0]})")
        else:
            cap = cv2.VideoCapture(self.device_index)
            if not cap.isOpened():
                raise RuntimeError(
                    f"웹캠 장치(/dev/video{self.device_index})를 열 수 없습니다. "
                    "웹캠이 없다면 -p image_path:=/path/to/img.jpg 옵션을 사용하세요."
                )
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
            self._cap = cap
            self.get_logger().info(
                f"웹캠 열기 성공: /dev/video{self.device_index} "
                f"(요청 {self.req_width}x{self.req_height}, {self.fps:.1f} Hz)"
            )

        # 퍼블리셔 등록 (센서 데이터 표준 QoS: BEST_EFFORT)
        self._pub_raw = (
            self.create_publisher(Image, TOPIC_RGB_RAW, qos_profile_sensor_data)
            if self.publish_raw
            else None
        )
        self._pub_comp = (
            self.create_publisher(CompressedImage, TOPIC_RGB_COMPRESSED, qos_profile_sensor_data)
            if self.publish_compressed
            else None
        )
        self._pub_depth = (
            self.create_publisher(Image, TOPIC_DEPTH_RECT, qos_profile_sensor_data)
            if self.publish_fake_depth
            else None
        )
        self._pub_info = self.create_publisher(CameraInfo, TOPIC_CAMERA_INFO, qos_profile_sensor_data)

        # TF2 정적 변환 발행 (parent_frame -> frame_id)
        self._static_tf_broadcaster: Optional[StaticTransformBroadcaster] = None
        if self.publish_tf:
            self._static_tf_broadcaster = StaticTransformBroadcaster(self)
            tf_msg = TransformStamped()
            tf_msg.header.stamp = self.get_clock().now().to_msg()
            tf_msg.header.frame_id = self.parent_frame
            tf_msg.child_frame_id = self.frame_id
            tf_msg.transform.translation.x = 0.0
            tf_msg.transform.translation.y = 0.0
            tf_msg.transform.translation.z = 1.0
            tf_msg.transform.rotation.w = 1.0
            self._static_tf_broadcaster.sendTransform(tf_msg)

        self._frame_count = 0
        self._timer = self.create_timer(1.0 / self.fps, self._on_timer)

        ns = self.get_namespace().rstrip("/")
        prefix = f"{ns}/" if ns else "/"
        self.get_logger().info(
            f"발행 시작 — raw={self.publish_raw} ({prefix}{TOPIC_RGB_RAW}), "
            f"compressed={self.publish_compressed} ({prefix}{TOPIC_RGB_COMPRESSED}), "
            f"fake_depth={self.publish_fake_depth} ({self.fake_depth_m:.2f}m), "
            f"tf={self.publish_tf} ({self.parent_frame}->{self.frame_id})"
        )

    def _read_frame(self) -> Optional[np.ndarray]:
        if self._static_frame is not None:
            return self._static_frame
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self.get_logger().warning("웹캠 프레임 읽기 실패", throttle_duration_sec=2.0)
            return None
        return frame

    def _on_timer(self) -> None:
        frame = self._read_frame()
        if frame is None:
            return

        # RGB, Compressed, Depth, CameraInfo에 완전히 동일한 타임스탬프 부여 (동기화 보장)
        h, w = frame.shape[:2]
        hdr = Header()
        hdr.stamp = self.get_clock().now().to_msg()
        hdr.frame_id = self.frame_id

        if self._pub_raw is not None:
            self._pub_raw.publish(bgr_to_raw_msg(frame, hdr))
        if self._pub_comp is not None:
            self._pub_comp.publish(bgr_to_compressed_msg(frame, hdr, self.jpeg_quality))
        if self._pub_depth is not None:
            self._pub_depth.publish(make_fake_depth_msg(w, h, self.fake_depth_m, hdr))
        self._pub_info.publish(make_camera_info_msg(w, h, hdr, self.fx, self.fy))
        self._frame_count += 1

    def destroy_node(self) -> bool:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node: Optional[WebcamPublisherNode] = None
    try:
        node = WebcamPublisherNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
