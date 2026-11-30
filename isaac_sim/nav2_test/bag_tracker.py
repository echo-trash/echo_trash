"""주행 중 봉투 인식 노드 — 손목 RGB-D 를 계속 보며 봉투 월드 위치를 발행 (Part 3 역할 Mock, 11-30 jhk).

손목 카메라는 주행 내려다보기 자세(drive_look_pose.py)로 앞쪽 바닥을 대각선 아래로 봄.
매 프레임: YOLO(trash_bag) → depth 3D → 월드 (yolo_detect.BagDetector, 카메라 월드 행렬은 Isaac 소켓)
→ 같은 봉투(이전 위치 TRACK_GATE_M 안)가 CONFIRM_N 장 연속이면 '발견 확정' → 평활 위치 발행.
봉투가 LOST_S 동안 안 보이면 '놓침'.

발행 (⚠ ICD 미기재, 검증용 내부 토픽 — 정식은 DetectTrash.srv 와 합의 필요):
  /echo_trash/bag_target   geometry_msgs/PointStamped (frame "world", 확정된 봉투 위치, z = 바닥 0)
  /echo_trash/bag_status   std_msgs/String (JSON: state SEARCH/CANDIDATE/TRACKING/LOST, conf, xy, 화면 방향 등)
실행 (YOLO 가상환경):
  ~/venvs/yolo/bin/python isaac_sim/nav2_test/bag_tracker.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yolo_detect as Y  # noqa: E402

# ---------------------------------------------------------------------------
# 설정 상수 (m, s)
# ---------------------------------------------------------------------------
TOPIC_BAG_TARGET = "/echo_trash/bag_target"
TOPIC_BAG_STATUS = "/echo_trash/bag_status"
DETECT_HZ = 4.0                # 인식 주기 (벽시계). CPU 640 추론 ~25 ms + 소켓 → 여유 있음
CONFIRM_N = 3                  # 같은 봉투가 연속 이만큼 보이면 '발견 확정'
TRACK_GATE_M = 0.30            # 이전 위치에서 이 안이면 같은 봉투로 봄
SMOOTH_A = 0.4                 # 위치 평활 (새 값 비중)
LOST_S = 3.0                   # 이만큼 안 보이면 놓침


class BagTracker(Node):
    def __init__(self):
        super().__init__("bag_tracker")
        self.det = Y.BagDetector(Y.DEFAULT_WEIGHTS)
        self.br = CvBridge()
        self.last = {}
        self.create_subscription(Image, Y.TOPIC_RGB, lambda m: self.last.__setitem__("rgb", m), qos_profile_sensor_data)
        self.create_subscription(Image, Y.TOPIC_DEPTH, lambda m: self.last.__setitem__("depth", m), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, Y.TOPIC_INFO, lambda m: self.last.__setitem__("info", m), qos_profile_sensor_data)
        self.pub_target = self.create_publisher(PointStamped, TOPIC_BAG_TARGET, 10)
        self.pub_status = self.create_publisher(String, TOPIC_BAG_STATUS, 10)
        self.state, self.xy, self.hits, self.seen_t = "SEARCH", None, 0, 0.0
        self.create_timer(1.0 / DETECT_HZ, self._tick)
        self.get_logger().info(f"봉투 추적 시작: {Y.TOPIC_RGB} → {TOPIC_BAG_TARGET} (연속 {CONFIRM_N}장 확정)")

    def _tick(self):
        if len(self.last) < 3:
            return
        rgb_m, dep_m, info = self.last["rgb"], self.last["depth"], self.last["info"]
        try:
            M = Y.cam_world_matrix()
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"카메라 자세 읽기 실패 ({e})"); return
        k = info.k
        rgb = self.br.imgmsg_to_cv2(rgb_m, "bgr8")
        depth = self.br.imgmsg_to_cv2(dep_m).astype(np.float32)
        t0 = time.time()
        r = self.det.detect(rgb, depth, (k[0], k[4], k[2], k[5]), M)
        dt_ms = (time.time() - t0) * 1000
        now = time.time()
        if r["found"]:
            p = np.array(r["world_xy"])
            if self.xy is not None and float(np.linalg.norm(p - self.xy)) < TRACK_GATE_M:
                self.xy = (1 - SMOOTH_A) * self.xy + SMOOTH_A * p
                self.hits += 1
            else:
                self.xy, self.hits = p, 1          # 새 후보 (또는 다른 봉투)
            self.seen_t = now
            prev = self.state
            self.state = "TRACKING" if self.hits >= CONFIRM_N else "CANDIDATE"
            if prev != "TRACKING" and self.state == "TRACKING":
                self.get_logger().info(f"봉투 발견 확정: ({self.xy[0]:.3f}, {self.xy[1]:.3f}), 신뢰도 {r['conf']}")
        elif self.state in ("TRACKING", "CANDIDATE") and now - self.seen_t > LOST_S:
            self.get_logger().warn("봉투 놓침")
            self.state, self.hits = "LOST", 0
        if self.state == "TRACKING":
            msg = PointStamped()
            msg.header.stamp = rgb_m.header.stamp
            msg.header.frame_id = "world"
            msg.point.x, msg.point.y = float(self.xy[0]), float(self.xy[1])
            self.pub_target.publish(msg)
        # 화면 가로 방향(봉투가 가운데에서 얼마나 벗어났나, -1 왼쪽 ~ +1 오른쪽) → 추종 때 몸통 돌리기에 씀
        st = {"state": self.state, "found": r["found"], "conf": r.get("conf"), "hits": self.hits,
              "xy": None if self.xy is None else [round(float(v), 3) for v in self.xy],
              "img_x": r.get("img_x"), "cam_xy": [round(float(M[3, 0]), 3), round(float(M[3, 1]), 3)],
              "others": r["others"], "ms": round(dt_ms)}
        self.pub_status.publish(String(data=json.dumps(st, ensure_ascii=False)))


def main():
    rclpy.init()
    n = BagTracker()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
