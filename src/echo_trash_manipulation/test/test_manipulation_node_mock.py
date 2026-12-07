"""Phase 3 2계층 테스트: 외부 표준 EchoManipulationNode + Mock Sim Bridge + Mock Perception E2E.

TCP 8226 소켓과 Isaac Sim 없이 로컬에서 다음 전체 경로를 실제 rclpy로 검증합니다:
  1. Layer 1: PointCloud2 언팩, JointTrajectory 빌더, 점군→2D PCA 파지 포즈 추정
  2. Layer 2: DetectTrash → PickTrash (Pre-grasp→Descend→Grasp→Lift→Drop→Stow)
              → StowArm → 도달 불가 봉투 재배치(suggested_base_pose) 제안
"""
from __future__ import annotations

import json
import threading
import time
from typing import List

import numpy as np
import rclpy
from common_interfaces.srv import DetectTrash, PickTrash
from geometry_msgs.msg import TransformStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Float64MultiArray, Header
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster
from trajectory_msgs.msg import JointTrajectory
from vision_msgs.msg import Detection3DArray

from echo_trash_manipulation.nodes.arm_ros_interface import (
    DEFAULT_ARM_JOINTS,
    DEFAULT_GRIPPER_JOINTS,
    SRV_DETECT_TRASH,
    SRV_PERCEPTION_TRIGGER,
    SRV_PICK_AND_LOAD,
    SRV_STOW_ARM,
    TOPIC_ARM_TRAJ,
    TOPIC_CONTACT_FORCES,
    TOPIC_DETECTIONS_3D,
    TOPIC_GRIPPER_CMD,
    TOPIC_JOINT_STATES,
    TOPIC_TARGET_CLOUD,
    build_joint_trajectory_msg,
    estimate_grasp_pose_from_cloud,
    unpack_pointcloud2_xyz,
)
from echo_trash_manipulation.nodes.manipulation_node import EchoManipulationNode
from echo_trash_manipulation.vision_pick.config import VisionPickConfig
from echo_trash_perception.nodes.sync_buffer import (
    build_detection3d,
    build_detection3d_array,
    build_pointcloud2,
)


def _make_synthetic_bag_cloud(cx: float, cy: float, cz_top: float = 0.28) -> np.ndarray:
    """봉투 형상 합성 3D 점군 (폭 0.14m x 길이 0.24m x 높이 0.08m)."""
    rng = np.random.default_rng(42)
    xs = rng.uniform(cx - 0.12, cx + 0.12, 300)
    ys = rng.uniform(cy - 0.07, cy + 0.07, 300)
    zs = rng.uniform(cz_top - 0.08, cz_top, 300)
    return np.column_stack([xs, ys, zs]).astype(np.float32)


class _MockSimAndPerception(Node):
    """Isaac Sim 표준 브리지 + Phase 2 인지 노드를 모사하는 테스트용 Mock 노드."""

    def __init__(self, bag_xy=(0.69, 0.0)) -> None:
        super().__init__("mock_sim_and_perception")
        self.bag_xy = list(bag_xy)
        self.q_arm = np.radians(VisionPickConfig().motion.home_joints_deg)
        self.q_grip = np.zeros(2, dtype=np.float64)
        self.traj_count = 0
        self.grip_cmds: List[float] = []

        self._pub_js = self.create_publisher(JointState, TOPIC_JOINT_STATES, qos_profile_sensor_data)
        self._pub_force = self.create_publisher(Float64MultiArray, TOPIC_CONTACT_FORCES, qos_profile_sensor_data)
        self._pub_dets = self.create_publisher(Detection3DArray, TOPIC_DETECTIONS_3D, 10)
        self._pub_cloud = self.create_publisher(PointCloud2, TOPIC_TARGET_CLOUD, qos_profile_sensor_data)

        self.create_subscription(JointTrajectory, TOPIC_ARM_TRAJ, self._on_traj, 10)
        self.create_subscription(Float64MultiArray, TOPIC_GRIPPER_CMD, self._on_grip, 10)
        self.create_service(Trigger, SRV_PERCEPTION_TRIGGER, self._on_trigger)

        # 정적 TF: map -> arm_base_link (항등 변환)
        self._tf_bcast = StaticTransformBroadcaster(self)
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = "map"
        tf.child_frame_id = "arm_base_link"
        tf.transform.rotation.w = 1.0
        self._tf_bcast.sendTransform(tf)

        self._timer = self.create_timer(0.02, self._publish_state)

    def _on_traj(self, msg: JointTrajectory) -> None:
        if msg.points:
            self.q_arm = np.array(msg.points[-1].positions, dtype=np.float64)
            self.traj_count += 1

    def _on_grip(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= 2:
            self.q_grip = np.array([float(msg.data[0]), float(msg.data[1])], dtype=np.float64)
            self.grip_cmds.append(float(msg.data[0]))

    def _publish_state(self) -> None:
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(DEFAULT_ARM_JOINTS) + list(DEFAULT_GRIPPER_JOINTS)
        js.position = self.q_arm.tolist() + self.q_grip.tolist()
        self._pub_js.publish(js)

        # 슬라이드 >= 0.04m 이면 봉투를 88 N 으로 쥐고 있는 것으로 모사
        f = 88.0 if float(self.q_grip[0]) >= 0.04 else 0.0
        fm = Float64MultiArray()
        fm.data = [f, f]
        self._pub_force.publish(fm)

    def _on_trigger(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        pts = _make_synthetic_bag_cloud(self.bag_xy[0], self.bag_xy[1])
        hdr = Header()
        hdr.stamp = self.get_clock().now().to_msg()
        hdr.frame_id = "map"
        det = build_detection3d("trash_bag", 0.97, pts, hdr, det_id="0")
        self._pub_dets.publish(build_detection3d_array([det], hdr))
        self._pub_cloud.publish(build_pointcloud2(pts, hdr))
        resp.success = True
        resp.message = f"detected=1 target_pts={len(pts)}"
        return resp


# ---------------------------------------------------------------------------
# Layer 1: 순수 유틸리티 단위 테스트
# ---------------------------------------------------------------------------
def test_arm_ros_interface_pure_utils():
    pts = _make_synthetic_bag_cloud(0.69, 0.0)
    hdr = Header(frame_id="arm_base_link")
    pc2 = build_pointcloud2(pts, hdr)
    unpacked = unpack_pointcloud2_xyz(pc2)
    assert unpacked.shape == pts.shape
    assert np.allclose(unpacked, pts, atol=1e-5)

    cfg = VisionPickConfig()
    est = estimate_grasp_pose_from_cloud(unpacked, cfg)
    assert est is not None
    T_grasp, _yaw, width_m, center = est
    assert abs(center[0] - 0.69) < 0.03
    assert 0.10 < width_m < 0.22
    assert T_grasp.shape == (4, 4)

    traj = build_joint_trajectory_msg(
        DEFAULT_ARM_JOINTS,
        [np.zeros(6), np.full(6, 0.5)],
        vmax_rad_s=1.0,
        q_start=np.zeros(6),
    )
    assert len(traj.points) == 2
    assert traj.points[1].time_from_start.sec >= 0


# ---------------------------------------------------------------------------
# Layer 2: 실제 rclpy E2E (Detect -> Pick & Load -> Stow -> Reposition)
# ---------------------------------------------------------------------------
def test_manipulation_node_e2e_with_mock_sim_bridge():
    rclpy.init()
    try:
        mock = _MockSimAndPerception(bag_xy=(0.69, 0.0))
        manip = EchoManipulationNode()
        client_node = Node("test_manip_client")

        cli_detect = client_node.create_client(DetectTrash, SRV_DETECT_TRASH)
        cli_pick = client_node.create_client(PickTrash, SRV_PICK_AND_LOAD)
        cli_stow = client_node.create_client(Trigger, SRV_STOW_ARM)

        exe = MultiThreadedExecutor(num_threads=4)
        exe.add_node(mock)
        exe.add_node(manip)
        exe.add_node(client_node)

        stop = threading.Event()
        spin_th = threading.Thread(
            target=lambda: _spin_until(exe, stop), daemon=True
        )
        spin_th.start()

        try:
            assert cli_detect.wait_for_service(timeout_sec=3.0)
            assert cli_pick.wait_for_service(timeout_sec=3.0)
            assert cli_stow.wait_for_service(timeout_sec=3.0)
            time.sleep(0.15)  # TF 및 초기 JointState 안정화

            # 1) /echo_trash/detect_trash
            dreq = DetectTrash.Request(room_number=2, target_frame="map")
            dresp = _call_sync(cli_detect, dreq, timeout_s=5.0)
            assert dresp.detected is True
            assert abs(dresp.target.point.x - 0.69) < 0.05
            dmeta = json.loads(dresp.message)
            assert dmeta["reachable"] is True

            # 2) /echo_trash/pick_and_load (도달 가능 봉투 → 파지·적재·홈 복귀 완주)
            preq = PickTrash.Request(target=dresp.target, current_load_count=0)
            presp = _call_sync(cli_pick, preq, timeout_s=8.0)
            assert presp.success is True, f"pick failed: {presp.message}"
            pmeta = json.loads(presp.message)
            assert pmeta["slot_idx"] == 0
            assert mock.traj_count >= 5
            assert any(s >= 0.04 for s in mock.grip_cmds)

            # 3) /echo_trash/stow_arm
            sresp = _call_sync(cli_stow, Trigger.Request(), timeout_s=5.0)
            assert sresp.success is True

            # 4) 도달 불가 근접 봉투(x=0.45m) → need_reposition + suggested_base_pose 반환
            mock.bag_xy = [0.45, 0.0]
            presp2 = _call_sync(cli_pick, preq, timeout_s=6.0)
            assert presp2.success is False
            pmeta2 = json.loads(presp2.message)
            assert pmeta2.get("need_reposition") is True
            assert pmeta2.get("suggested_base_pose") is not None
        finally:
            stop.set()
            spin_th.join(timeout=2.0)
            exe.remove_node(mock)
            exe.remove_node(manip)
            exe.remove_node(client_node)
            mock.destroy_node()
            manip.destroy_node()
            client_node.destroy_node()
    finally:
        rclpy.shutdown()


def _spin_until(exe: MultiThreadedExecutor, stop: threading.Event) -> None:
    while not stop.is_set() and rclpy.ok():
        exe.spin_once(timeout_sec=0.02)


def _call_sync(client, req, timeout_s: float = 5.0):
    fut = client.call_async(req)
    deadline = time.monotonic() + timeout_s
    while not fut.done() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert fut.done(), f"Service call timed out ({client.srv_name})"
    return fut.result()
