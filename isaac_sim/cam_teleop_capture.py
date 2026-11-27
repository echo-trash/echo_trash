#!/usr/bin/env python3
"""[개인 노트북용] Isaac Sim 디버그 카메라 키보드 조종 + 스페이스바 캡처 프로그램

실행 방법 (개인 노트북 10.10.0.3 터미널):
  cd ~/workspace/echo_trash
  source scripts/ros_net_env.sh 122 10.10.0.
  python3 isaac_sim/cam_teleop_capture.py

조작 키 (OpenCV 창이 활성화된 상태에서 입력):
  W / S       : 카메라 시선 방향 전진 / 후진
  A / D       : 카메라 좌 / 우 평행이동
  Q / E       : 수직 상승(+Z) / 하강(-Z)
  J / L       : 좌 / 우 회전 (Yaw)
  I / K       : 위 / 아래 틸트 (Pitch)
  1 / 2 / 3   : 프리셋 시점 점프 (1: 복도 원점, 2: 복도 중간, 3: Zone B)
  SPACE       : 현재 화면 PNG 캡처 + 포즈 메타데이터 저장
  ESC         : 종료
"""

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

# ============================================================
# 상단 설정 상수
# ============================================================
RGB_TOPIC = "/debug/trash_cam/rgb"
CMD_POSE_TOPIC = "/debug/trash_cam/cmd_pose"
WINDOW_NAME = "Echo Trash - Isaac Sim Cam Teleop (SPACE: Capture, ESC: Quit)"

MOVE_STEP_M = 0.15
YAW_STEP_DEG = 6.0
PITCH_STEP_DEG = 5.0

# 프리셋 시점: (x, y, z, yaw_deg, pitch_deg)
# ROS 표준 카메라 축 기준: yaw=0이면 +X 방향, pitch>0이면 아래로 숙임
PRESETS: Dict[str, Tuple[float, float, float, float, float]] = {
    "1": (-3.75, 1.45, 1.25, 138.0, 22.0),  # Zone A: 복도 Door #2 앞 시점
    "2": (0.00, 2.70, 1.25, 0.0, 18.0),     # Zone A: 복도 중앙 시점
    "3": (17.65, 2.50, 1.55, 0.0, 32.0),    # Zone B: (20, 2.5) 2x2 스튜디오 정면
}


def _euler_to_quat(yaw_deg: float, pitch_deg: float) -> Tuple[float, float, float, float]:
    """Yaw(Z축) -> Pitch(Y축, 양수=아래로 숙임) 순 오일러 각도를 쿼터니언(x,y,z,w)으로 변환."""
    cy = math.cos(math.radians(yaw_deg) * 0.5)
    sy = math.sin(math.radians(yaw_deg) * 0.5)
    cp = math.cos(math.radians(pitch_deg) * 0.5)
    sp = math.sin(math.radians(pitch_deg) * 0.5)
    # roll = 0
    w = cp * cy
    x = -sp * sy
    y = sp * cy
    z = cp * sy
    return x, y, z, w


class CamTeleopNode(Node):
    def __init__(self, out_dir: Path) -> None:
        super().__init__("cam_teleop_capture_node")
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.out_dir / "shots_meta.json"
        self.meta_records: List[Dict] = []
        if self.meta_path.is_file():
            try:
                self.meta_records = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                self.meta_records = []

        self.shot_idx = len(self.meta_records) + 1
        self.latest_bgr: np.ndarray | None = None
        self.last_rx_time: float = 0.0

        # 초기 카메라 상태 (Zone B 기본 시점)
        self.x, self.y, self.z, self.yaw_deg, self.pitch_deg = PRESETS["3"]

        cmd_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pub_pose = self.create_publisher(Pose, CMD_POSE_TOPIC, cmd_qos)
        self.img_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.sub_rgb = self.create_subscription(Image, RGB_TOPIC, self._on_image, self.img_qos)

    def reconnect_rgb(self) -> None:
        """다른 창 전환 후 스트림이 멈췄을 때 RGB 구독을 재생성하고 현재 포즈를 재전송합니다."""
        try:
            self.destroy_subscription(self.sub_rgb)
        except Exception:
            pass
        self.sub_rgb = self.create_subscription(Image, RGB_TOPIC, self._on_image, self.img_qos)
        self.publish_pose()
        print("[Teleop] RGB 구독 재연결 & 포즈 재송신 요청")

    def _on_image(self, msg: Image) -> None:
        self.last_rx_time = time.monotonic()
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.encoding in ("rgb8", "rgba8"):
            ch = 4 if msg.encoding == "rgba8" else 3
            img = arr.reshape((msg.height, msg.width, ch))[:, :, :3]
            self.latest_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif msg.encoding in ("bgr8", "bgra8"):
            ch = 4 if msg.encoding == "bgra8" else 3
            self.latest_bgr = arr.reshape((msg.height, msg.width, ch))[:, :, :3].copy()

    def publish_pose(self) -> None:
        qx, qy, qz, qw = _euler_to_quat(self.yaw_deg, self.pitch_deg)
        p = Pose()
        p.position.x = float(self.x)
        p.position.y = float(self.y)
        p.position.z = float(self.z)
        p.orientation.x = float(qx)
        p.orientation.y = float(qy)
        p.orientation.z = float(qz)
        p.orientation.w = float(qw)
        self.pub_pose.publish(p)

    def save_capture(self) -> None:
        if self.latest_bgr is None:
            print("[Capture] 아직 수신된 영상 프레임이 없습니다.")
            return
        fname = f"shot_{self.shot_idx:04d}.png"
        fpath = self.out_dir / fname
        cv2.imwrite(str(fpath), self.latest_bgr)
        self.meta_records.append(
            {
                "shot_id": self.shot_idx,
                "image_file": fname,
                "cam_pos_m": [round(self.x, 3), round(self.y, 3), round(self.z, 3)],
                "yaw_deg": round(self.yaw_deg, 1),
                "pitch_deg": round(self.pitch_deg, 1),
            }
        )
        self.meta_path.write_text(
            json.dumps(self.meta_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[Capture] 저장 완료 -> {fpath}")
        self.shot_idx += 1

    def handle_key(self, key: int) -> bool:
        """키 입력 처리. ESC면 False 반환."""
        if key == 27:  # ESC
            return False
        if key == -1:
            return True

        ch = chr(key & 0xFF).lower()
        yaw_rad = math.radians(self.yaw_deg)
        fwd_x, fwd_y = math.cos(yaw_rad), math.sin(yaw_rad)
        left_x, left_y = -math.sin(yaw_rad), math.cos(yaw_rad)

        moved = True
        if ch == "w":
            self.x += fwd_x * MOVE_STEP_M
            self.y += fwd_y * MOVE_STEP_M
        elif ch == "s":
            self.x -= fwd_x * MOVE_STEP_M
            self.y -= fwd_y * MOVE_STEP_M
        elif ch == "a":
            self.x += left_x * MOVE_STEP_M
            self.y += left_y * MOVE_STEP_M
        elif ch == "d":
            self.x -= left_x * MOVE_STEP_M
            self.y -= left_y * MOVE_STEP_M
        elif ch == "q":
            self.z += MOVE_STEP_M
        elif ch == "e":
            self.z = max(0.05, self.z - MOVE_STEP_M)
        elif ch == "j":
            self.yaw_deg += YAW_STEP_DEG
        elif ch == "l":
            self.yaw_deg -= YAW_STEP_DEG
        elif ch == "i":
            self.pitch_deg = max(-80.0, self.pitch_deg - PITCH_STEP_DEG)
        elif ch == "k":
            self.pitch_deg = min(80.0, self.pitch_deg + PITCH_STEP_DEG)
        elif ch in PRESETS:
            self.x, self.y, self.z, self.yaw_deg, self.pitch_deg = PRESETS[ch]
        elif ch == "r":
            self.reconnect_rgb()
            moved = False
        elif key == 32:  # SPACE
            self.save_capture()
            moved = False
        else:
            moved = False

        if moved:
            self.publish_pose()
        return True


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "captures" / "manual_teleop"

    rclpy.init()
    node = CamTeleopNode(out_dir)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    print(f"[Teleop] 실행 중! 영상 대기: {RGB_TOPIC} | 저장 경로: {out_dir}")

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            if node.latest_bgr is not None:
                disp = node.latest_bgr.copy()
                stale_sec = time.monotonic() - node.last_rx_time if node.last_rx_time > 0 else 999.0
                hud = (
                    f"pos=({node.x:.2f},{node.y:.2f},{node.z:.2f}) "
                    f"yaw={node.yaw_deg:.0f} pitch={node.pitch_deg:.0f} | "
                    f"SPACE:Snap({node.shot_idx}) R:Reconnect"
                )
                cv2.putText(
                    disp, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
                )
                if stale_sec > 2.0:
                    cv2.putText(
                        disp,
                        f"NO SIGNAL ({stale_sec:.0f}s) - Press R or re-run 03_debug_ros_cam.py",
                        (12, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.60,
                        (0, 0, 255),
                        2,
                    )
                cv2.imshow(WINDOW_NAME, disp)
            else:
                blank = np.zeros((360, 720, 3), dtype=np.uint8)
                cv2.putText(
                    blank,
                    f"Waiting for {RGB_TOPIC} ...",
                    (30, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (200, 200, 200),
                    2,
                )
                cv2.imshow(WINDOW_NAME, blank)

            key = cv2.waitKey(15)
            if not node.handle_key(key):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
