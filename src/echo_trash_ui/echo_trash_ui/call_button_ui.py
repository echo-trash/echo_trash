"""세대 호출 버튼 UI (CLI `ros2 topic pub --once /echo_trash/call_room ...` 대체).

각 문(호수) 버튼을 누르면 ICD 토픽 /echo_trash/call_room (std_msgs/Int32) 에 호수 번호를 1회 발행한다.
mission_runner.py(jhkzzinmak) / dual_amr_coordinator 가 구독 → 큐에 넣고 Nav2 NavigateToPose 액션으로 출동.

  문 번호는 mission_runner 의 DOOR_NAMES 와 같음: 1 = Door_1_North, 2 = Door_2_South, 3 = Door_3_West
  발행 값: 101 / 102 / 103 (mission_runner 는 raw % 100 → 문 번호). --raw 옵션이면 1 / 2 / 3 그대로 발행
  (dual_amr_coordinator 처럼 1~3 만 받는 노드용)

부가 표시 (있으면): /echo_trash/arrival_alert (String), /tray_robot/bin_weight (Float32), /tray_robot/bin_full (Bool)

실행 (mission_runner 와 같은 ROS_DOMAIN_ID):
  source /opt/ros/jazzy/setup.bash
  python3 isaac_sim/nav2_test/call_button_ui.py          # 101/102/103 발행
  python3 isaac_sim/nav2_test/call_button_ui.py --raw    # 1/2/3 발행
"""
from __future__ import annotations

import argparse
import time
try:
    import tkinter as tk
except ImportError:  # headless test environments without python3-tk
    tk = None

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import Bool, Float32, Int32, String

TOPIC_CALL_ROOM = "/echo_trash/call_room"          # ICD: std_msgs/Int32 (호수)
TOPIC_ARRIVAL_ALERT = "/echo_trash/arrival_alert"  # ICD: std_msgs/String
TOPIC_BIN_WEIGHT = "/tray_robot/bin_weight"
TOPIC_BIN_FULL = "/tray_robot/bin_full"
DOOR_NAMES = {1: "Door_1_North", 2: "Door_2_South", 3: "Door_3_West"}   # mission_runner.py 와 동일


class CallButtonNode(Node):
    def __init__(self):
        super().__init__("call_button_ui")
        # 호출은 한 번 놓치면 안 됨 → Reliable (구독 측 기본 QoS depth 10 과 호환)
        qos = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.RELIABLE,
                         durability=QoSDurabilityPolicy.VOLATILE)
        self.pub_call = self.create_publisher(Int32, TOPIC_CALL_ROOM, qos)
        self.alert, self.weight, self.full = None, None, None
        self.create_subscription(String, TOPIC_ARRIVAL_ALERT, lambda m: setattr(self, "alert", m.data), 10)
        self.create_subscription(Float32, TOPIC_BIN_WEIGHT, lambda m: setattr(self, "weight", float(m.data)), 10)
        self.create_subscription(Bool, TOPIC_BIN_FULL, lambda m: setattr(self, "full", bool(m.data)), 10)

    def call(self, value: int) -> int:
        self.pub_call.publish(Int32(data=value))
        n = self.pub_call.get_subscription_count()
        self.get_logger().info(f"호출 발행 {TOPIC_CALL_ROOM} data={value} (구독자 {n})")
        return n


class CallButtonUI:
    def __init__(self, node: CallButtonNode, raw: bool):
        self.node, self.raw = node, raw
        self.root = tk.Tk()
        self.root.title("Echo Trash - 세대 호출")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.closed = False

        # 색상 (민트 테마)
        bg, card = "#EFFAF6", "#FFFFFF"
        mint, mint_dark, ink = "#5FD3B3", "#3BB894", "#0F4C45"
        self.root.configure(bg=bg)
        self.root.resizable(False, False)

        # 큰 제목
        tk.Label(self.root, text="echo_trash", font=("Sans", 34, "bold"), fg=mint_dark, bg=bg).pack(pady=(18, 0))
        tk.Label(self.root, text="노란 점선 구역 안에 쓰레기를 넣어주세요",
                 font=("Sans", 13, "bold"), fg="#C99A00", bg=bg).pack(pady=(2, 4))   # 구역 점선과 같은 노란색 (12-03, 흰 바탕에서 읽히게 조금 어둡게)
        tk.Label(self.root, text="쓰레기 수거 호출", font=("Sans", 13), fg=ink, bg=bg).pack()
        tk.Frame(self.root, height=3, width=420, bg=mint).pack(pady=(8, 4))
        tk.Label(self.root, text=f"버튼 → {TOPIC_CALL_ROOM} (Int32)", font=("Sans", 9), fg="#6B8F87", bg=bg).pack()

        # 문별 호출 버튼 (민트)
        row = tk.Frame(self.root, bg=bg)
        row.pack(padx=20, pady=14)
        for door, name in DOOR_NAMES.items():
            value = door if raw else 100 + door
            tk.Button(row, text=f"{value}호 호출\n문{door} · {name}", width=16, height=3,
                      font=("Sans", 12, "bold"), bg=mint, fg=ink,
                      activebackground=mint_dark, activeforeground="white",
                      relief=tk.FLAT, bd=0, highlightthickness=0, cursor="hand2",
                      command=lambda v=value: self.on_click(v)).pack(side=tk.LEFT, padx=8)

        # 상태 줄
        self.status = tk.StringVar(value="대기 중")
        tk.Label(self.root, textvariable=self.status, font=("Sans", 12, "bold"), fg=ink, bg=bg).pack()
        tk.Label(self.root, text="🌱 오늘 줄인 쓰레기 한 봉투가 내일의 푸른 지구를 지킵니다",
                 font=("Sans", 10, "italic"), fg=mint_dark, bg=bg).pack(pady=(4, 0))
        self.info = tk.StringVar(value="")
        tk.Label(self.root, textvariable=self.info, font=("Sans", 10), fg="#4A6B64", bg=bg).pack(pady=(2, 6))

        # 호출 기록 (흰 창 + 선명한 빨간 글씨)
        box = tk.Frame(self.root, bg=mint, padx=2, pady=2)
        box.pack(padx=20, pady=(0, 12))
        self.log = tk.Listbox(box, height=8, width=56, font=("Sans", 12, "bold"),
                              bg=card, fg="#E00000", selectbackground="#FFE5E5", selectforeground="#E00000",
                              relief=tk.FLAT, bd=0, highlightthickness=0, activestyle="none")
        self.log.pack()

        # 종료 버튼
        tk.Button(self.root, text="종료", font=("Sans", 11, "bold"), width=10,
                  bg=card, fg="#E00000", activebackground="#E00000", activeforeground="white",
                  relief=tk.FLAT, bd=0, highlightthickness=2, highlightbackground="#E00000",
                  pady=4, cursor="hand2", command=self.close).pack(pady=(0, 16))

        self.root.after(50, self.spin)

    def on_click(self, value: int):
        n = self.node.call(value)
        warn = "" if n else "  ⚠ 구독자 없음 (mission_runner 실행 중인지 확인)"
        self.status.set(f"{value}호에서 호출했습니다{warn}")
        self.log.insert(0, f"{time.strftime('%H:%M:%S')}  {value}호에서 호출  (구독자 {n})")

    def spin(self):
        if self.closed:
            return
        rclpy.spin_once(self.node, timeout_sec=0.0)
        parts = []
        if self.node.weight is not None:
            parts.append(f"적재 {self.node.weight:.2f} kg")
        if self.node.full is not None:
            parts.append("만차" if self.node.full else "여유")
        if self.node.alert:
            parts.append(f"알림: {self.node.alert}")
        self.info.set("  |  ".join(parts))
        self.root.after(50, self.spin)

    def close(self):
        self.closed = True
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="101~103 대신 문 번호 1~3 그대로 발행")
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = CallButtonNode()
    try:
        CallButtonUI(node, args.raw).run()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
