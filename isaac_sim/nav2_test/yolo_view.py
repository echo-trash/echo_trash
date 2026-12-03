"""YOLO 화면 — 손목 D455 영상에 YOLO v9 인식 결과를 그려 ROS 이미지로 발행 (시연용, 12-02 jhk, WORKLOG 62).

강사님 요청: 시연 때 rqt 에 YOLO 가 동작하는 화면을 같이 띄움.
  구독  /arm_robot/wrist_camera/rgb/image_raw        (wrist_cam_ros.py 가 Isaac 에서 발행)
  발행  /echo_trash/yolo/image_annotated  sensor_msgs/Image (bgr8)  ⚠ ICD 미기재 — 화면 표시 전용 (판단에는 안 씀)
그림: 4클래스 마스크·상자·신뢰도(ultralytics 기본) + 그리퍼 손가락 구역(화면 양옆, 인식 제외) 회색 + 위쪽에 요약 한 줄.
봉투 위치 계산·자리 판단은 yolo_detect.py (어댑터가 실행). 이 노드는 보여 주기만 함 → 꺼도 미션은 그대로.

실행 (YOLO 가상환경, run_full_scenario 가 자동으로 띄움 — 끄려면 --no-yolo-view):
  ~/venvs/yolo/bin/python isaac_sim/nav2_test/yolo_view.py
  ros2 run rqt_image_view rqt_image_view /echo_trash/yolo/image_annotated
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yolo_detect as Y  # noqa: E402

# ---------------------------------------------------------------------------
# 설정 상수
# ---------------------------------------------------------------------------
TOPIC_OUT = "/echo_trash/yolo/image_annotated"
VIEW_HZ = 5.0                  # 화면 갱신 주기 (CPU 추론 ~25 ms → 여유)
CONF_SHOW = float(os.environ.get("ECHO_VISION_CONF", "0.70"))   # 화면에 그릴 최소 신뢰도 (vision_conf 로 조절)
EDGE_SHADE = 0.45              # 손가락 구역 어둡게 (0 = 그대로, 1 = 검정)


class YoloView(Node):
    def __init__(self):
        super().__init__("yolo_view")
        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
        from src.part3_perception.vision_pick.config import PerceptionConfig
        from src.part3_perception.vision_pick.perception_rfdetr import create_perceptor

        self.weights = Y.weights_path()
        cfg = PerceptionConfig(yolo_model_path=str(self.weights), conf_threshold=CONF_SHOW)
        self.perceptor = create_perceptor(cfg)
        self.perceptor.load()
        self.model_tag = "RF-DETR" if str(self.weights).lower().endswith(".pth") else "YOLO"
        self.last, self.last_stamp = None, None
        self.create_subscription(Image, Y.TOPIC_RGB, lambda m: setattr(self, "last", m), qos_profile_sensor_data)
        self.pub = self.create_publisher(Image, TOPIC_OUT, 2)
        self.create_timer(1.0 / VIEW_HZ, self._tick)
        self.get_logger().info(f"{self.model_tag} 화면: {Y.TOPIC_RGB} → {TOPIC_OUT} (가중치 {self.weights.name}, {VIEW_HZ:.0f} Hz)")

    def _tick(self):
        import cv2
        m = self.last
        if m is None or m is self.last_stamp:
            return
        self.last_stamp = m
        bgr = Y.imgmsg_to_bgr(m)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.time()
        dets = self.perceptor.predict_raw(rgb)
        ms = 1000.0 * (time.time() - t0)

        vis = bgr.copy()
        H, W = vis.shape[:2]
        e = int(Y.EDGE_IGNORE_FRAC * W)
        palette = {"trash_bag": (80, 230, 80), "parcel_box": (60, 180, 255), "fire_extinguisher": (60, 60, 255), "bicycle": (255, 180, 60)}
        bags = []
        for d in dets:
            col = palette.get(d.class_name, (200, 200, 80))
            if d.mask.shape == (H, W):
                vis[d.mask] = (vis[d.mask] * 0.55 + np.array(col, dtype=np.float32) * 0.45).astype(np.uint8)
            x1, y1, x2, y2 = d.bbox_xyxy
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, f"{d.class_name} {d.conf:.2f}", (max(2, x1), max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
            if d.class_name == Y.BAG_CLASS and e < 0.5 * (x1 + x2) < W - e:
                bags.append(d.conf)

        for x0, x1 in ((0, e), (W - e, W)):          # 그리퍼 손가락 구역 (yolo_detect 가 인식에서 뺌)
            vis[:, x0:x1] = (vis[:, x0:x1].astype(np.float32) * (1.0 - EDGE_SHADE)).astype(np.uint8)
        best = max(bags) if bags else 0.0
        txt = (f"{self.model_tag}  trash_bag {best:.2f}" if bags else f"{self.model_tag}  trash_bag -") + f"  ({len(dets)} obj, {ms:.0f} ms)"
        cv2.rectangle(vis, (0, 0), (W, 26), (0, 0, 0), -1)
        col = (80, 230, 80) if best >= Y.CONF_MIN else (200, 200, 200)
        cv2.putText(vis, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        out = Y.bgr_to_imgmsg(vis, m.header)
        self.pub.publish(out)


def main():
    rclpy.init()
    n = YoloView()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
