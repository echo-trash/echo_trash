"""Layer 2 노드 단위 통신 테스트: CallButtonNode (Headless, X11/Isaac Sim 불필요)."""
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, Int32, String

from echo_trash_ui.call_button_ui import (
    TOPIC_ARRIVAL_ALERT,
    TOPIC_BIN_FULL,
    TOPIC_BIN_WEIGHT,
    TOPIC_CALL_ROOM,
    CallButtonNode,
)


def test_call_button_node_icd_pubsub():
    rclpy.init()
    try:
        ui_node = CallButtonNode()
        mock_peer = Node("mock_mission_peer")

        received_calls = []
        mock_peer.create_subscription(
            Int32, TOPIC_CALL_ROOM, lambda m: received_calls.append(int(m.data)), 10
        )
        pub_weight = mock_peer.create_publisher(Float32, TOPIC_BIN_WEIGHT, 10)
        pub_full = mock_peer.create_publisher(Bool, TOPIC_BIN_FULL, 10)
        pub_alert = mock_peer.create_publisher(String, TOPIC_ARRIVAL_ALERT, 10)

        ex = SingleThreadedExecutor()
        ex.add_node(ui_node)
        ex.add_node(mock_peer)

        # Wait briefly for DDS discovery
        t0 = time.monotonic()
        while ui_node.pub_call.get_subscription_count() < 1 and (time.monotonic() - t0) < 2.0:
            ex.spin_once(timeout_sec=0.05)

        n_sub = ui_node.call(102)
        pub_weight.publish(Float32(data=5.25))
        pub_full.publish(Bool(data=True))
        pub_alert.publish(String(data="102호 도착"))

        for _ in range(15):
            ex.spin_once(timeout_sec=0.03)
            if received_calls and ui_node.weight is not None and ui_node.full is True and ui_node.alert:
                break

        assert n_sub >= 1
        assert received_calls == [102]
        assert abs(ui_node.weight - 5.25) < 1e-4
        assert ui_node.full is True
        assert ui_node.alert == "102호 도착"

        ex.shutdown()
        ui_node.destroy_node()
        mock_peer.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
