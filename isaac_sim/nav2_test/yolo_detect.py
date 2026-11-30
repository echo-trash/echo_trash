"""YOLO 봉투 인식 — 손목 RGB-D (Part 3 역할을 흉내 내는 검증용 Mock, 11-30 jhk).

사용자 결정: 쓰레기는 **손목 카메라(그리퍼 위 D455)** 가 봄. 차체 전방 카메라는 안 씀.
흐름: (선택) Nav2 로 문 앞 옆 파지 자리 → 손목 스캔 자세(wrist_scan.py: 문 앞 구역을 대각선 아래로 내려다봄)
     → RGB-D 한 장 → YOLOv8n-seg(팀 1차 학습 v2) trash_bag 마스크 → 마스크 안 depth 중앙값 + 마스크 중심 픽셀
     → 카메라 3D → 월드 (카메라 월드 자세는 Isaac 소켓으로 그 순간 USD 값을 읽음)
토픽 (⚠ ICD 미기재): /arm_robot/wrist_camera/{rgb/image_raw, depth/image_rect_raw, camera_info} ← wrist_cam_ros.py 로 발행

실행 (Isaac 8227 에서 wrist_cam_ros.py 먼저, YOLO 가상환경 파이썬):
  ~/venvs/yolo/bin/python isaac_sim/nav2_test/yolo_detect.py --door 3           # 지금 자리에서 문3 구역 스캔·인식
  ~/venvs/yolo/bin/python isaac_sim/nav2_test/yolo_detect.py --door 3 --drive   # Nav2 로 문3 앞에 간 다음 (Nav2·tray_follower 필요)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ---------------------------------------------------------------------------
# 설정 상수 — 토픽 이름은 파일 상단에만
# ---------------------------------------------------------------------------
TOPIC_RGB = "/arm_robot/wrist_camera/rgb/image_raw"
TOPIC_DEPTH = "/arm_robot/wrist_camera/depth/image_rect_raw"
TOPIC_INFO = "/arm_robot/wrist_camera/camera_info"
CAM_PRIM = "/World/arm_amr/m0609_2fgp20/Tool_2FGP20/Housing/realsense_d455/RSD455/Camera_OmniVision_OV9782_Color"
BAG_CLASS = "trash_bag"
CONF_MIN = 0.35
IMGSZ = 640
MASK_ERODE_PX = 3                 # 마스크 가장자리(바닥·벽 섞임) 깎기
# 화면 양쪽 가장자리 = 열린 그리퍼 손가락 패드가 항상 보이는 곳 (640x360 기준 x < 110, x > 530)
#   → 그 안의 인식은 버림 (11-30: 손가락을 parcel_box 0.86 / bicycle 0.64 로 오인식). 학습 데이터에 그리퍼 시점 없음 → Part 3 공유
EDGE_IGNORE_FRAC = 110 / 640
# 위에서 보이는 표면(윗면 + 카메라 쪽 옆면) 중앙값은 카메라 쪽으로 치우침 → 수평으로 카메라 반대쪽으로 보정
#   11-30 첫 시험: 보정 없이 9.1 cm (카메라 쪽). 봉투 반폭 0.135 m 의 약 2/3
BIAS_CORR_M = 0.09
SCAN_TIMEOUT_S = 30.0
SETTLE_S = 1.0                    # 스캔 자세 도착 후 흔들림 가라앉는 시간
DOOR_NAMES = {1: "Door_1_North", 2: "Door_2_South", 3: "Door_3_West"}
DEFAULT_WEIGHTS = Path(os.environ["ECHO_YOLO_WEIGHTS"]) if os.environ.get("ECHO_YOLO_WEIGHTS") else \
    Path("/tmp/claude-1000/-home-rokey-echo-trash/010787c0-cb39-4ad3-a647-dd6c00f30b79/scratchpad/yolo/echo_trash_yolov8n_seg_v2.pt")
SCAN_SCRIPT = ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/wrist_scan.py"
TARGET_JSON = ROOT / "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"
OUT_DIR = ROOT / "assets/robot/mobile_manipulator/test_results/yolo"


class BagDetector:
    """RGB-D 한 장 + 카메라 월드 행렬 → 봉투 월드 좌표 (ROS 와 무관한 계산부)."""

    def __init__(self, weights: Path):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.bag_id = next(k for k, v in self.model.names.items() if v == BAG_CLASS)

    def detect(self, rgb_bgr, depth, K, cam_world_rowmajor):
        """K = (fx, fy, cx, cy). cam_world_rowmajor = USD 카메라 prim 월드 행렬 (4x4, 행벡터 규약).
        USD 카메라: -Z 가 앞, +Y 가 위 → 광학(x 오른쪽, y 아래, z 앞) 점 (x, y, z) = USD 카메라 (x, -y, -z)."""
        import cv2
        r = self.model.predict(rgb_bgr, imgsz=IMGSZ, conf=0.25, device="cpu", verbose=False)[0]
        others = [(self.model.names[int(b.cls)], round(float(b.conf), 2)) for b in r.boxes if int(b.cls) != self.bag_id]
        W = rgb_bgr.shape[1]
        e0, e1 = EDGE_IGNORE_FRAC * W, (1.0 - EDGE_IGNORE_FRAC) * W

        def _in_view(b):   # 상자 중심이 손가락 구역 밖
            cx_ = float((b.xyxy[0][0] + b.xyxy[0][2]) / 2)
            return e0 < cx_ < e1
        others = [(self.model.names[int(b.cls)], round(float(b.conf), 2)) for b in r.boxes if int(b.cls) != self.bag_id and _in_view(b)]
        cand = [(i, float(b.conf)) for i, b in enumerate(r.boxes)
                if int(b.cls) == self.bag_id and float(b.conf) >= CONF_MIN and _in_view(b)]
        out = {"found": False, "others": others, "plot": r.plot(), "n_bags": len(cand)}
        if not cand or r.masks is None:
            return out
        i, conf = max(cand, key=lambda x: x[1])
        m = r.masks.data[i].cpu().numpy()
        m = cv2.resize(m, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST) > 0.5
        m = cv2.erode(m.astype(np.uint8), np.ones((MASK_ERODE_PX, MASK_ERODE_PX), np.uint8)) > 0
        m[:, :int(e0)] = False; m[:, int(e1):] = False
        vs, us = np.nonzero(m)
        d = depth[vs, us]
        ok = np.isfinite(d) & (d > 0.05) & (d < 5.0)
        if ok.sum() < 20:
            return out
        fx, fy, cx, cy = K
        # 마스크 픽셀 전부를 3D 로 → 월드 → 봉투 '바닥 위치'는 xy 중앙값 (중심 픽셀 하나보다 튀는 값에 강함)
        z = d[ok]; u = us[ok].astype(float); v = vs[ok].astype(float)
        P_usdcam = np.column_stack([(u - cx) / fx * z, -(v - cy) / fy * z, -z, np.ones_like(z)])
        Pw = P_usdcam @ np.asarray(cam_world_rowmajor, dtype=float)
        wx, wy = float(np.median(Pw[:, 0])), float(np.median(Pw[:, 1]))
        cam = np.asarray(cam_world_rowmajor, dtype=float)[3, :2]
        h = np.array([wx, wy]) - cam
        h = h / max(1e-6, float(np.linalg.norm(h)))
        wx, wy = wx + h[0] * BIAS_CORR_M, wy + h[1] * BIAS_CORR_M
        out.update(found=True, conf=round(conf, 3), world_xy=(round(wx, 3), round(wy, 3)),
                   img_x=round(float((np.mean(us) - W / 2) / (W / 2)), 3),
                   top_z=round(float(np.percentile(Pw[:, 2], 95)), 3), depth_m=round(float(np.median(z)), 3),
                   mask_px=int(ok.sum()), points_world=Pw[:, :3])
        return out


def send_code(code: str, port: int = 8227, timeout: float = 60.0) -> str:
    from mission_runner import send_code as _sc
    return _sc(code, "127.0.0.1", port, timeout=timeout)


def scan_door(door_name: str, port: int = 8227) -> bool:
    """Isaac 에서 손목 스캔 자세로 팔을 옮기고 도착까지 대기."""
    fp = str(SCAN_SCRIPT)
    out = send_code(f"import builtins\nbuiltins._scan_door = {door_name!r}\n__file__ = {fp!r}\n"
                    f"exec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n", port)
    print("  [isaac]", " / ".join(l for l in out.splitlines() if "[scan]" in l)[:300])
    t0 = time.time()
    while time.time() - t0 < SCAN_TIMEOUT_S:
        o = send_code("import builtins\nS = getattr(builtins, '_m13_state', {}) or {}\n"
                      "print('@@', S.get('phase'), S.get('done'))\n", port, timeout=10)
        line = next((l for l in o.splitlines() if l.startswith("@@")), "")
        if "scan_look True" in line:
            time.sleep(SETTLE_S); return True
        time.sleep(1.0)
    print("  스캔 자세 시간 초과"); return False


def cam_world_matrix(port: int = 8227):
    o = send_code("import omni.usd\nfrom pxr import UsdGeom, Usd\n"
                  f"m = UsdGeom.Xformable(omni.usd.get_context().get_stage().GetPrimAtPath({CAM_PRIM!r}))"
                  ".ComputeLocalToWorldTransform(Usd.TimeCode.Default())\n"
                  "print('@@' + ','.join(str(m[i][j]) for i in range(4) for j in range(4)))\n", port, timeout=10)
    line = next(l for l in o.splitlines() if l.startswith("@@"))
    return np.array([float(x) for x in line[2:].split(",")]).reshape(4, 4)


def grab(node, timeout=15.0):
    """RGB·depth·camera_info 한 세트 (새로 받은 것)."""
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    got = {}
    subs = [node.create_subscription(Image, TOPIC_RGB, lambda m: got.__setitem__("rgb", m), qos_profile_sensor_data),
            node.create_subscription(Image, TOPIC_DEPTH, lambda m: got.__setitem__("depth", m), qos_profile_sensor_data),
            node.create_subscription(CameraInfo, TOPIC_INFO, lambda m: got.__setitem__("info", m), qos_profile_sensor_data)]
    t0 = time.time()
    while len(got) < 3 and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
    for s in subs:
        node.destroy_subscription(s)
    if len(got) < 3:
        return None
    br = CvBridge(); k = got["info"].k
    return br.imgmsg_to_cv2(got["rgb"], "bgr8"), br.imgmsg_to_cv2(got["depth"]).astype(np.float32), (k[0], k[4], k[2], k[5])


def drive_to_door(node, target):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionClient
    from go_to_bag import MAP_FRAME, NAV_ACTION, _spawn, world_to_map
    cli = ActionClient(node, NavigateToPose, NAV_ACTION)
    if not cli.wait_for_server(timeout_sec=10.0):
        print("Nav2 없음"); return False
    g = target["arm_goal_world"]
    mx, my, myaw = world_to_map(g["x"], g["y"], g["yaw_deg"], _spawn("assets/robot/mobile_manipulator/mm_config.py"))
    goal = NavigateToPose.Goal(); goal.pose = PoseStamped(); goal.pose.header.frame_id = MAP_FRAME
    goal.pose.pose.position.x, goal.pose.pose.position.y = mx, my
    goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
    f = cli.send_goal_async(goal); rclpy.spin_until_future_complete(node, f)
    rf = f.result().get_result_async(); rclpy.spin_until_future_complete(node, rf)
    print("Nav2 결과 status", rf.result().status, "(4 = 도착)")
    return rf.result().status == 4


def main():
    import cv2
    import rclpy
    door = int(sys.argv[sys.argv.index("--door") + 1]) if "--door" in sys.argv else 3
    dname = DOOR_NAMES[door]
    rclpy.init()
    node = rclpy.create_node("yolo_detect")
    det = BagDetector(DEFAULT_WEIGHTS)
    t = json.loads(TARGET_JSON.read_text(encoding="utf-8")) if TARGET_JSON.is_file() else {}
    target = t.get("doors", {}).get(dname)
    if "--drive" in sys.argv and target:
        drive_to_door(node, target)
    print(f"문{door} 구역 손목 스캔")
    if not scan_door(dname):
        return
    data = grab(node)
    if data is None:
        print("손목 카메라 토픽 못 받음 → wrist_cam_ros.py 실행 확인"); return
    M = cam_world_matrix()
    rgb, depth, K = data
    t1 = time.time()
    r = det.detect(rgb, depth, K, M)
    print(f"추론 {1000 * (time.time() - t1):.0f} ms, 카메라 위치 {np.round(M[3, :3], 3).tolist()}, depth 범위 "
          f"{float(np.nanmin(depth)):.2f}~{float(np.nanmax(depth)):.2f} m")
    if r["found"]:
        print(f"봉투 감지: 신뢰도 {r['conf']}, 월드 {r['world_xy']}, 윗면 z {r['top_z']} m, 거리 {r['depth_m']} m, 마스크 {r['mask_px']} px")
        if target:
            gt = target["bag"]["center"]
            print(f"  정답 {gt[:2]} 대비 오차 {100 * math.hypot(r['world_xy'][0] - gt[0], r['world_xy'][1] - gt[1]):.1f} cm")
    else:
        print("봉투 감지 없음")
    if r["others"]:
        print("다른 물체:", r["others"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_DIR / f"door{door}_rgb.png"), rgb)
    cv2.imwrite(str(OUT_DIR / f"door{door}_yolo.png"), r["plot"])
    print("이미지:", OUT_DIR / f"door{door}_yolo.png")
    node.destroy_node(); rclpy.try_shutdown()


if __name__ == "__main__":
    main()
