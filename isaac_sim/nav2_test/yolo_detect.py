"""YOLO 봉투 인식 — 손목 RGB-D (Part 3 역할을 흉내 내는 검증용 Mock, 11-30 jhk).

사용자 결정: 쓰레기는 **손목 카메라(그리퍼 위 D455)** 가 봄. 차체 전방 카메라는 안 씀.
흐름: (선택) Nav2 로 문 앞 옆 파지 자리 → 손목 스캔 자세(wrist_scan.py: 문 앞 구역을 대각선 아래로 내려다봄)
     → RGB-D 한 장 → YOLOv8n-seg(팀 1차 학습 v2) trash_bag 마스크 → 마스크 안 depth 중앙값 + 마스크 중심 픽셀
     → 카메라 3D → 월드 (카메라 월드 자세는 Isaac 소켓으로 그 순간 USD 값을 읽음)
토픽 (⚠ ICD 미기재): /arm_robot/wrist_camera/{rgb/image_raw, depth/image_rect_raw, camera_info} ← wrist_cam_ros.py 로 발행

12-02 (WORKLOG 62): 모델 v2 → v9 (Part 3 feat/yolo-dataset-synth 최종 'echo_trash_yolov8n_seg_v9_stationary.pt', 4클래스 같음).
  점선 구역 중심(--zone)을 바라보고 찾음 → 봉투가 구역 가장자리에 있어도 실제 위치로. --json 이면 어댑터(isaac_sim_adapter)가 읽을 결과 한 줄(@@).
  점군은 한 시점이라 윗면·앞면만 → 앞면을 봉투 중심 기준으로 뒤쪽에 반사해 채움 (pc_scan 의 mirror 와 같은 가정) → 자리 미리 고르기용.

실행 (Isaac 코드 소켓 8226 에서 wrist_cam_ros.py 먼저, YOLO 가상환경 파이썬):
  ~/venvs/yolo/bin/python isaac_sim/nav2_test/yolo_detect.py --door 3           # 지금 자리에서 문3 구역 스캔·인식
  ~/venvs/yolo/bin/python isaac_sim/nav2_test/yolo_detect.py --door 3 --drive   # Nav2 로 문3 앞에 간 다음 (Nav2·tray_follower 필요)
  ~/venvs/yolo/bin/python isaac_sim/nav2_test/yolo_detect.py --door 3 --json --zone -8.181,-2.353   # 어댑터용
가중치: ECHO_YOLO_WEIGHTS 가 있으면 그것, 없으면 src/part3_perception/models/ (Part 3 가 main 에 올린 뒤),
  그것도 없으면 Part 3 브랜치에서 ~/.cache/echo_trash/yolo/ 로 자동으로 꺼냄 (저장소·Part 3 폴더는 안 바꿈)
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
CONF_MIN = float(os.environ.get("ECHO_VISION_CONF", "0.35"))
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
# 가중치 (12-02 v9): Part 3 브랜치의 최종 모델. 보고서(results/v9.md) 기준 봉투 정밀도 90% / 재현율 73%, 검증셋 봉투 신뢰도 기준 0.35 (= CONF_MIN)
YOLO_BRANCH = "origin/feat/yolo-dataset-synth"
YOLO_REL = "src/part3_perception/models/echo_trash_yolov8n_seg_v9_stationary.pt"
YOLO_CACHE = Path.home() / ".cache/echo_trash/yolo"
# 자리 미리 고르기용 점군 (어댑터로 넘김)
SEND_VOXEL_M = 0.01               # 넘기는 점 간격 (pc_scan 과 같음)
MIRROR_BACK = True                # 앞면을 봉투 중심 기준 뒤쪽에 반사해 채움
SCAN_SCRIPT = ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/wrist_scan.py"
TARGET_JSON = ROOT / "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"
OUT_DIR = ROOT / "assets/robot/mobile_manipulator/test_results/yolo"


MODEL_ALIASES = {
    "v2": "legacy_v2",
    "v6": "legacy_v6",
    "v9": "legacy_v9",
}
MODEL_REGISTRY_PATH = ROOT / "models/registry.yaml"


def _load_model_registry() -> dict:
    if not MODEL_REGISTRY_PATH.is_file():
        return {}
    try:
        import yaml
        data = yaml.safe_load(MODEL_REGISTRY_PATH.read_text(encoding="utf-8")) or {}
        return data.get("models", {}) or {}
    except Exception:  # noqa: BLE001
        return {}


def weights_path(model_spec: str = "") -> Path:
    """통일된 모델 경로 해석 (detect / yolo_view / vision_pick 공용).
    우선순위: 인자 model_spec → ECHO_YOLO_WEIGHTS → ECHO_VP_MODEL → models/registry.yaml → 기본 v9."""
    raw = (model_spec or os.environ.get("ECHO_YOLO_WEIGHTS") or os.environ.get("ECHO_VP_MODEL") or "v9").strip()
    alias = MODEL_ALIASES.get(raw, raw)
    reg = _load_model_registry()
    if alias in reg:
        entry = reg[alias]
        for key in ("path", "fallback_path"):
            val = entry.get(key)
            if not val:
                continue
            p = Path(val).expanduser()
            p = p if p.is_absolute() else (ROOT / p)
            if p.is_file():
                print(
                    f"[MODEL] alias={alias} | backend={entry.get('backend', 'auto')} | "
                    f"dataset={entry.get('dataset', '?')} | path={p}",
                    file=sys.stderr,
                )
                return p
    if raw == "v2":
        return ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v2.pt"
    if raw == "v6":
        return ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v6.pt"
    if raw != "v9":
        p = Path(raw).expanduser()
        return p if p.is_absolute() else (ROOT / p)
    if (ROOT / YOLO_REL).is_file():
        return ROOT / YOLO_REL
    out = YOLO_CACHE / Path(YOLO_REL).name
    if not out.is_file():
        import subprocess
        out.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["git", "-C", str(ROOT), "show", f"{YOLO_BRANCH}:{YOLO_REL}"], capture_output=True)
        if r.returncode != 0 or len(r.stdout) < 1_000_000:
            raise RuntimeError(f"YOLO 가중치 못 꺼냄 ({YOLO_BRANCH}:{YOLO_REL}) → `git fetch origin feat/yolo-dataset-synth` 후 다시, "
                               f"또는 ECHO_YOLO_WEIGHTS 지정: {r.stderr.decode()[-200:]}")
        tmp = out.with_suffix(".part")
        tmp.write_bytes(r.stdout)
        tmp.replace(out)
    return out


DEFAULT_WEIGHTS = weights_path()


def complete_back(P: np.ndarray, cam_xy) -> tuple:
    """한 시점 점군(윗면 + 카메라 쪽 앞면) → 뒤쪽 반사로 채움. 반환 (채운 점군, 추정 중심 xy).
    카메라 → 봉투 수평 방향 h 로 깊이 = P·h. 중심 깊이 = 앞면 최소 깊이 + 옆 폭/2 (봉투가 대략 둥글다고 봄, pc_scan mirror 와 같은 가정)"""
    c_med = np.median(P[:, :2], axis=0)
    h = c_med - np.asarray(cam_xy, dtype=float)[:2]
    h = h / max(1e-6, float(np.linalg.norm(h)))
    side = np.array([-h[1], h[0]])
    dep, lat = P[:, :2] @ h, P[:, :2] @ side
    w = float(np.percentile(lat, 97) - np.percentile(lat, 3))
    d_c = float(np.percentile(dep, 3)) + 0.5 * w
    c_xy = h * d_c + side * float(0.5 * (np.percentile(lat, 97) + np.percentile(lat, 3)))
    Pm = P.copy()
    Pm[:, :2] = P[:, :2] - np.outer(2.0 * (dep - d_c), h)
    return np.vstack([P, Pm]), c_xy, w


def voxel(P: np.ndarray, v: float) -> np.ndarray:
    k = np.floor(P / v).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return P[np.sort(idx)]


class BagDetector:
    """RGB-D 한 장 + 카메라 월드 행렬 → 봉투 월드 좌표 (BaseSegPerceptor 공용: YOLO / RF-DETR)."""

    def __init__(self, weights: Path):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from src.part3_perception.vision_pick.config import PerceptionConfig
        from src.part3_perception.vision_pick.perception_rfdetr import create_perceptor

        cfg = PerceptionConfig(yolo_model_path=str(weights), conf_threshold=min(CONF_MIN, 0.35))
        self.perceptor = create_perceptor(cfg)
        self.perceptor.load()

    def detect(self, rgb_bgr, depth, K, cam_world_rowmajor):
        """K = (fx, fy, cx, cy). cam_world_rowmajor = USD 카메라 prim 월드 행렬 (4x4, 행벡터 규약).
        USD 카메라: -Z 가 앞, +Y 가 위 → 광학(x 오른쪽, y 아래, z 앞) 점 (x, y, z) = USD 카메라 (x, -y, -z)."""
        import cv2
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        dets = self.perceptor.predict_raw(rgb)
        H, W = rgb_bgr.shape[:2]
        e0, e1 = EDGE_IGNORE_FRAC * W, (1.0 - EDGE_IGNORE_FRAC) * W

        # 시각화 오버레이 생성 (기존 r.plot() 대체 — 모델 독립)
        plot = rgb_bgr.copy()
        palette = {"trash_bag": (80, 230, 80), "parcel_box": (60, 180, 255), "fire_extinguisher": (60, 60, 255), "bicycle": (255, 180, 60)}
        for d_ in dets:
            col = palette.get(d_.class_name, (200, 200, 80))
            if d_.mask.shape == (H, W):
                plot[d_.mask] = (plot[d_.mask] * 0.55 + np.array(col, dtype=np.float32) * 0.45).astype(np.uint8)
            x1, y1, x2, y2 = d_.bbox_xyxy
            cv2.rectangle(plot, (x1, y1), (x2, y2), col, 2)
            cv2.putText(plot, f"{d_.class_name} {d_.conf:.2f}", (max(2, x1), max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

        # 방법 A: 통합 테스트 실프레임 자동 저장 훅 (save_frames:=true / ECHO_SAVE_LIVE_FRAMES=<dir>)
        save_dir = os.environ.get("ECHO_SAVE_LIVE_FRAMES", "").strip()
        if save_dir:
            sd = Path(save_dir)
            (sd / "raw").mkdir(parents=True, exist_ok=True)
            (sd / "vis").mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
            cv2.imwrite(str(sd / "raw" / f"{ts}_detect.png"), rgb_bgr)
            cv2.imwrite(str(sd / "vis" / f"{ts}_detect_overlay.png"), plot)

        def _in_view(d_):   # 상자 중심이 손가락 구역 밖
            cx_ = 0.5 * (d_.bbox_xyxy[0] + d_.bbox_xyxy[2])
            return e0 < cx_ < e1

        others = [(d_.class_name, round(float(d_.conf), 2)) for d_ in dets if d_.class_name != BAG_CLASS and _in_view(d_)]
        cand = [(i, float(d_.conf)) for i, d_ in enumerate(dets)
                if d_.class_name == BAG_CLASS and float(d_.conf) >= CONF_MIN and _in_view(d_)]
        out = {"found": False, "others": others, "plot": plot, "n_bags": len(cand)}
        if not cand:
            return out
        i, conf = max(cand, key=lambda x: x[1])
        m = dets[i].mask.astype(np.float32)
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


ISAAC_HOST = "127.0.0.1"           # main() 에서 --host 로 바꿈
ISAAC_PORT = int(os.environ.get("ECHO_ISAAC_PORT", "8226"))


def send_code(code: str, port: int = ISAAC_PORT, timeout: float = 60.0) -> str:
    from mission_runner import send_code as _sc
    return _sc(code, ISAAC_HOST, port, timeout=timeout)


def scan_door(door_name: str, port: int = ISAAC_PORT, zone_xy=None) -> bool:
    """Isaac 에서 손목 스캔 자세로 팔을 옮기고 도착까지 대기. zone_xy = 점선 구역 중심 (없으면 wrist_scan 이 문 기준으로 계산)"""
    fp = str(SCAN_SCRIPT)
    zxy = None if zone_xy is None else tuple(float(v) for v in zone_xy)
    out = send_code(f"import builtins\nbuiltins._scan_door = {door_name!r}\nbuiltins._scan_zone_xy = {zxy!r}\n__file__ = {fp!r}\n"
                    f"exec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n", port)
    print("  [isaac]", " / ".join(l for l in out.splitlines() if "[scan]" in l)[:300], file=sys.stderr)
    if "Traceback" in out:
        print("  스캔 자세 실패:", out[-600:], file=sys.stderr); return False
    t0 = time.time()
    while time.time() - t0 < SCAN_TIMEOUT_S:
        o = send_code("import builtins\nS = getattr(builtins, '_m13_state', {}) or {}\n"
                      "print('@@', S.get('phase'), S.get('done'))\n", port, timeout=10)
        line = next((l for l in o.splitlines() if l.startswith("@@")), "")
        if "scan_look True" in line:
            time.sleep(SETTLE_S); return True
        time.sleep(1.0)
    print("  스캔 자세 시간 초과", file=sys.stderr); return False


def cam_world_matrix(port: int = ISAAC_PORT):
    o = send_code("import omni.usd\nfrom pxr import UsdGeom, Usd\n"
                  f"m = UsdGeom.Xformable(omni.usd.get_context().get_stage().GetPrimAtPath({CAM_PRIM!r}))"
                  ".ComputeLocalToWorldTransform(Usd.TimeCode.Default())\n"
                  "print('@@' + ','.join(str(m[i][j]) for i in range(4) for j in range(4)))\n", port, timeout=10)
    line = next(l for l in o.splitlines() if l.startswith("@@"))
    return np.array([float(x) for x in line[2:].split(",")]).reshape(4, 4)


def imgmsg_to_bgr(msg) -> np.ndarray:
    """sensor_msgs/Image → BGR uint8 ndarray (cv_bridge 없이 NumPy 1.x/2.x 공용)."""
    enc = (msg.encoding or "").lower()
    h, w = int(msg.height), int(msg.width)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc == "bgr8":
        return buf.reshape(h, w, 3).copy()
    if enc == "rgb8":
        return buf.reshape(h, w, 3)[:, :, ::-1].copy()
    if enc == "bgra8":
        return buf.reshape(h, w, 4)[:, :, :3].copy()
    if enc == "rgba8":
        return buf.reshape(h, w, 4)[:, :, 2::-1].copy()
    raise ValueError(f"Unsupported RGB image encoding: {msg.encoding!r}")


def imgmsg_to_depth(msg) -> np.ndarray:
    """sensor_msgs/Image → float32 depth ndarray (cv_bridge 없이 NumPy 1.x/2.x 공용)."""
    enc = (msg.encoding or "").lower()
    h, w = int(msg.height), int(msg.width)
    if enc in ("32fc1", "32fc"):
        return np.frombuffer(msg.data, dtype=np.float32).reshape(h, w).copy()
    if enc in ("16uc1", "16uc", "mono16"):
        return np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w).astype(np.float32) * 0.001
    raise ValueError(f"Unsupported depth image encoding: {msg.encoding!r}")


def bgr_to_imgmsg(bgr: np.ndarray, header=None):
    """BGR uint8 ndarray → sensor_msgs/Image (cv_bridge 없이 NumPy 1.x/2.x 공용)."""
    from sensor_msgs.msg import Image
    arr = np.ascontiguousarray(bgr, dtype=np.uint8)
    out = Image()
    if header is not None:
        out.header = header
    out.height, out.width = int(arr.shape[0]), int(arr.shape[1])
    out.encoding = "bgr8"
    out.is_bigendian = 0
    out.step = int(arr.shape[1] * 3)
    out.data = arr.tobytes()
    return out


def grab(node, timeout=15.0):
    """RGB·depth·camera_info 한 세트 (새로 받은 것)."""
    import rclpy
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
    k = got["info"].k
    return imgmsg_to_bgr(got["rgb"]), imgmsg_to_depth(got["depth"]), (k[0], k[4], k[2], k[5])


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


def _arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    import cv2
    import rclpy
    global ISAAC_HOST
    door = int(_arg("--door", 3))
    port = int(_arg("--port", ISAAC_PORT))
    ISAAC_HOST = _arg("--host", ISAAC_HOST)
    as_json = "--json" in sys.argv
    zone = [float(v) for v in _arg("--zone").split(",")] if _arg("--zone") else None
    log = (lambda *a: print(*a, file=sys.stderr, flush=True)) if as_json else print   # --json: 사람이 볼 로그는 stderr, 결과는 stdout @@
    dname = DOOR_NAMES[door]
    res = {"found": False, "door": dname, "weights": DEFAULT_WEIGHTS.name}

    def _out():
        if as_json:
            print("@@" + json.dumps(res, ensure_ascii=False), flush=True)

    rclpy.init()
    node = rclpy.create_node("yolo_detect")
    try:
        det = BagDetector(DEFAULT_WEIGHTS)
        t = json.loads(TARGET_JSON.read_text(encoding="utf-8")) if TARGET_JSON.is_file() else {}
        target = t.get("doors", {}).get(dname)
        if "--drive" in sys.argv and target:
            drive_to_door(node, target)
        log(f"문{door} 구역 손목 스캔 (구역 중심 {zone}, 가중치 {DEFAULT_WEIGHTS.name})")
        if not scan_door(dname, port, zone):
            res["message"] = "스캔 자세 실패"; return _out()
        data = grab(node)
        if data is None:
            res["message"] = "손목 카메라 토픽 못 받음 (wrist_cam_ros.py 실행 확인)"; log(res["message"]); return _out()
        M = cam_world_matrix(port)
        rgb, depth, K = data
        t1 = time.time()
        r = det.detect(rgb, depth, K, M)
        res.update(infer_ms=round(1000 * (time.time() - t1)), cam_xyz=np.round(M[3, :3], 3).tolist(), others=r["others"], n_bags=r["n_bags"])
        log(f"추론 {res['infer_ms']} ms, 카메라 위치 {res['cam_xyz']}, depth 범위 "
            f"{float(np.nanmin(depth)):.2f}~{float(np.nanmax(depth)):.2f} m")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT_DIR / f"door{door}_rgb.png"), rgb)
        cv2.imwrite(str(OUT_DIR / f"door{door}_yolo.png"), r["plot"])
        res["image"] = str(OUT_DIR / f"door{door}_yolo.png")
        if r["others"]:
            log("다른 물체:", r["others"])
        if not r["found"]:
            res["message"] = "봉투 감지 없음"; log(res["message"]); return _out()
        Pw = r["points_world"]
        Pw = Pw[Pw[:, 2] > 0.02]                       # 바닥 점(마스크 가장자리 섞임) 제외
        P_full, c_xy, w = complete_back(Pw, M[3, :2]) if MIRROR_BACK and len(Pw) >= 20 else (Pw, np.array(r["world_xy"]), 0.0)
        Ps = voxel(P_full, SEND_VOXEL_M)
        res.update(found=True, conf=r["conf"], world_xy=list(r["world_xy"]), center_xy=np.round(c_xy, 3).tolist(),
                   width_m=round(w, 3), top_z=r["top_z"], depth_m=r["depth_m"], mask_px=r["mask_px"],
                   n_pts=int(len(Ps)), pts_world=np.round(Ps, 4).tolist(), message="봉투 감지")
        log(f"봉투 감지: 신뢰도 {r['conf']}, 월드 {r['world_xy']} (반사 채운 중심 {res['center_xy']}, 폭 {w:.2f} m), "
            f"윗면 z {r['top_z']} m, 거리 {r['depth_m']} m, 마스크 {r['mask_px']} px, 넘길 점 {len(Ps)}")
        if zone:
            res["from_zone_cm"] = round(100 * math.hypot(r["world_xy"][0] - zone[0], r["world_xy"][1] - zone[1]), 1)
            log(f"  구역 중심에서 {res['from_zone_cm']} cm")
        if target:   # 시뮬 정답(실제 놓인 봉투)과 비교 — 기록용, 판단에는 안 씀
            gts = [e["center"] for e in (target.get("bags") or [target["bag"]])]     # 구역에 여러 개면 가장 가까운 봉투와 비교
            gt = min(gts, key=lambda c: math.hypot(r["world_xy"][0] - c[0], r["world_xy"][1] - c[1]))
            res["err_cm"] = round(100 * math.hypot(r["world_xy"][0] - gt[0], r["world_xy"][1] - gt[1]), 1)
            log(f"  정답 {gt[:2]} 대비 오차 {res['err_cm']} cm")
        log("이미지:", res["image"])
        return _out()
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc(file=sys.stderr)
        res["message"] = f"인식 오류: {e}"; return _out()
    finally:
        node.destroy_node(); rclpy.try_shutdown()


if __name__ == "__main__":
    main()
