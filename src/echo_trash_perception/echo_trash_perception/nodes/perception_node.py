"""상주형 단일 인지 노드 (echo_trash_perception_node).

모델 백엔드(RF-DETR-Seg / YOLO-Seg 등 BaseSegPerceptor 구현체)에 무관하게
기동 시 가중치를 GPU 메모리에 1회만 로드하고 다음 4가지 기능을 통합 제공한다.

1. 디버그 오버레이 토픽 (옵션, 기본 5 Hz):
   - 구독: /arm_robot/wrist_camera/rgb/image_raw
   - 발행: /echo_trash/yolo/image_annotated (sensor_msgs/Image, bgr8)
2. 통합 추론 서비스 (/echo_trash/perception/infer, common_interfaces/srv/InferPerception):
   - mode="detect_3d"      : 최신 구독 RGB-D + cam_world_matrix → 봉투 3D 월드좌표·반사 보정 점군 반환
   - mode="segment_frames" : vision_pick의 *_frames.npz → *_segs.npz 생성 (중복 모델 로드 제거)
   - mode="infer_image"    : 단위테스트/오프라인 검증용 로컬 이미지 직접 추론 + 오버레이 저장

실행 예시:
  ~/venvs/yolo/bin/python -m echo_trash_perception.nodes.perception_node \
      --ros-args -p model:=prod -p conf_threshold:=0.70 -p publish_debug_image:=true
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

# 저장소 루트 및 패키지 경로 확보 (직접 실행 / venv 실행 공용)
_THIS = Path(__file__).resolve()
REPO_ROOT = _THIS.parents[4]
_PKG_PARENT = _THIS.parents[2]
for _p in (str(REPO_ROOT), str(_PKG_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common_interfaces.srv import InferPerception  # noqa: E402
from echo_trash_perception.perceptors.base import RawDetection  # noqa: E402
from echo_trash_perception.perceptors.factory import create_perceptor  # noqa: E402

# ---------------------------------------------------------------------------
# 설정 상수 (토픽·서비스 이름 및 기하/필터 파라미터)
# ---------------------------------------------------------------------------
TOPIC_RGB = "/arm_robot/wrist_camera/rgb/image_raw"
TOPIC_DEPTH = "/arm_robot/wrist_camera/depth/image_rect_raw"
TOPIC_INFO = "/arm_robot/wrist_camera/camera_info"
TOPIC_DEBUG_OUT = "/echo_trash/yolo/image_annotated"
SRV_INFER = "/echo_trash/perception/infer"

BAG_CLASS = "trash_bag"
EDGE_IGNORE_FRAC = 110.0 / 640.0   # 양옆 그리퍼 손가락 패드 구역 제외
MASK_ERODE_PX = 3                  # 마스크 가장자리(바닥·벽 섞임) 침식
BIAS_CORR_M = 0.09                 # 윗면·앞면 편향 수평 보정 (m)
SEND_VOXEL_M = 0.01                # 반환 점군 다운샘플 간격 (m)
EDGE_SHADE = 0.45                  # 디버그 이미지 그리퍼 구역 음영 비율
MIN_INTERNAL_CONF = 0.35           # others 보고 및 낮은 임계값 요청 대비 최소 내부 임계값

MODEL_REGISTRY_PATH = REPO_ROOT / "models" / "registry.yaml"
MODEL_ALIASES = {
    "v2": "legacy_v2",
    "v6": "legacy_v6",
    "v9": "legacy_v9",
}
PALETTE_BGR: Dict[str, Tuple[int, int, int]] = {
    "trash_bag": (80, 230, 80),
    "parcel_box": (60, 180, 255),
    "fire_extinguisher": (60, 60, 255),
    "bicycle": (255, 180, 60),
}
DEFAULT_OUT_DIR = REPO_ROOT / "assets/robot/mobile_manipulator/test_results/yolo"


# ---------------------------------------------------------------------------
# 모델 레지스트리 및 이미지/점군 유틸
# ---------------------------------------------------------------------------
def resolve_model_spec(model_spec: str = "") -> Tuple[Path, Dict[str, Any]]:
    """models/registry.yaml 또는 직접 경로를 해석해 (가중치 Path, 메타 dict) 반환."""
    raw = (
        model_spec
        or os.environ.get("ECHO_YOLO_WEIGHTS")
        or os.environ.get("ECHO_VP_MODEL")
        or "prod"
    ).strip()
    alias = MODEL_ALIASES.get(raw, raw)
    if MODEL_REGISTRY_PATH.is_file():
        try:
            import yaml

            reg = (yaml.safe_load(MODEL_REGISTRY_PATH.read_text(encoding="utf-8")) or {}).get("models", {}) or {}
            if alias in reg:
                entry = dict(reg[alias])
                for key in ("path", "fallback_path"):
                    val = entry.get(key)
                    if not val:
                        continue
                    p = Path(val).expanduser()
                    p = p if p.is_absolute() else (REPO_ROOT / p)
                    if p.is_file():
                        return p, {
                            "alias": alias,
                            "backend": entry.get("backend", "auto"),
                            "dataset": entry.get("dataset", "?"),
                            "path": str(p),
                        }
        except Exception:
            pass
    p = Path(raw).expanduser()
    p = p if p.is_absolute() else (REPO_ROOT / p)
    return p, {
        "alias": alias,
        "backend": "rfdetr" if p.suffix.lower() == ".pth" else "yolo",
        "dataset": "custom",
        "path": str(p),
    }


def imgmsg_to_bgr(msg: Image) -> np.ndarray:
    """sensor_msgs/Image → BGR uint8 ndarray (cv_bridge 비의존)."""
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
    raise ValueError(f"Unsupported RGB encoding: {msg.encoding!r}")


def imgmsg_to_depth(msg: Image) -> np.ndarray:
    """sensor_msgs/Image → float32 depth(m) ndarray."""
    enc = (msg.encoding or "").lower()
    h, w = int(msg.height), int(msg.width)
    if enc in ("32fc1", "32fc"):
        return np.frombuffer(msg.data, dtype=np.float32).reshape(h, w).copy()
    if enc in ("16uc1", "16uc", "mono16"):
        return np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w).astype(np.float32) * 0.001
    raise ValueError(f"Unsupported depth encoding: {msg.encoding!r}")


def bgr_to_imgmsg(bgr: np.ndarray, header=None) -> Image:
    """BGR uint8 ndarray → sensor_msgs/Image."""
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


def complete_back(pts: np.ndarray, cam_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """단일 시점 점군(윗면+앞면)을 봉투 중심 기준으로 뒤쪽 반사 보완."""
    c_med = np.median(pts[:, :2], axis=0)
    h = c_med - np.asarray(cam_xy, dtype=float)[:2]
    h = h / max(1e-6, float(np.linalg.norm(h)))
    side = np.array([-h[1], h[0]])
    dep, lat = pts[:, :2] @ h, pts[:, :2] @ side
    width = float(np.percentile(lat, 97) - np.percentile(lat, 3))
    d_c = float(np.percentile(dep, 3)) + 0.5 * width
    c_xy = h * d_c + side * float(0.5 * (np.percentile(lat, 97) + np.percentile(lat, 3)))
    pts_m = pts.copy()
    pts_m[:, :2] = pts[:, :2] - np.outer(2.0 * (dep - d_c), h)
    return np.vstack([pts, pts_m]), c_xy, width


def voxel_downsample(pts: np.ndarray, voxel_m: float) -> np.ndarray:
    k = np.floor(pts / voxel_m).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return pts[np.sort(idx)]


def draw_overlay(
    bgr: np.ndarray,
    dets: List[RawDetection],
    conf_min: float,
    model_tag: str,
    infer_ms: float,
    shade_edges: bool = True,
) -> np.ndarray:
    """모델 독립 4클래스 마스크/bbox/신뢰도 오버레이 생성."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    e = int(EDGE_IGNORE_FRAC * w)
    bags: List[float] = []
    shown = 0
    for d in dets:
        if d.conf < conf_min:
            continue
        shown += 1
        col = PALETTE_BGR.get(d.class_name, (200, 200, 80))
        if d.mask is not None and d.mask.shape == (h, w):
            vis[d.mask] = (vis[d.mask] * 0.55 + np.array(col, dtype=np.float32) * 0.45).astype(np.uint8)
        x1, y1, x2, y2 = d.bbox_xyxy
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cv2.putText(
            vis,
            f"{d.class_name} {d.conf:.2f}",
            (max(2, x1), max(16, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            col,
            1,
            cv2.LINE_AA,
        )
        if d.class_name == BAG_CLASS and e < 0.5 * (x1 + x2) < w - e:
            bags.append(d.conf)

    if shade_edges:
        for x0, x1 in ((0, e), (w - e, w)):
            vis[:, x0:x1] = (vis[:, x0:x1].astype(np.float32) * (1.0 - EDGE_SHADE)).astype(np.uint8)

    best = max(bags) if bags else 0.0
    txt = (
        f"{model_tag}  trash_bag {best:.2f}" if bags else f"{model_tag}  trash_bag -"
    ) + f"  ({shown} obj, {infer_ms:.0f} ms)"
    cv2.rectangle(vis, (0, 0), (w, 26), (0, 0, 0), -1)
    hdr_col = (80, 230, 80) if best >= conf_min else (200, 200, 200)
    cv2.putText(vis, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.58, hdr_col, 2, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# 상주형 단일 인지 노드
# ---------------------------------------------------------------------------
class EchoPerceptionNode(Node):
    """RF-DETR / YOLO 공통 상주 인지 노드 (모델 1회 로드)."""

    def __init__(self) -> None:
        super().__init__("echo_trash_perception_node")

        # ROS 2 파라미터 선언
        self.declare_parameter("model", os.environ.get("ECHO_VP_MODEL", "prod"))
        self.declare_parameter("conf_threshold", float(os.environ.get("ECHO_VISION_CONF", "0.70")))
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("debug_hz", 5.0)
        self.declare_parameter("save_viz_dir", os.environ.get("ECHO_SAVE_LIVE_FRAMES", ""))
        self.declare_parameter("device", "cuda")

        model_spec = str(self.get_parameter("model").value)
        self.conf_threshold = float(self.get_parameter("conf_threshold").value)
        self.publish_debug_image = bool(self.get_parameter("publish_debug_image").value)
        self.debug_hz = max(0.5, float(self.get_parameter("debug_hz").value))
        self.save_viz_dir = str(self.get_parameter("save_viz_dir").value).strip()
        device = str(self.get_parameter("device").value)

        # 모델 1회 로드 (BaseSegPerceptor 단일 어댑터)
        self.weights_path, self.model_meta = resolve_model_spec(model_spec)
        t_load = time.perf_counter()
        internal_conf = min(self.conf_threshold, MIN_INTERNAL_CONF)
        self.perceptor = create_perceptor(
            model_path=str(self.weights_path),
            conf_threshold=internal_conf,
            target_class_name=BAG_CLASS,
            device=device,
        )
        self.perceptor.load()
        self.load_ms = round(1000.0 * (time.perf_counter() - t_load), 1)
        self.model_tag = "RF-DETR" if self.weights_path.suffix.lower() == ".pth" else "YOLO"

        # 스레드 안전 상태 버퍼
        self._infer_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._latest_rgb: Optional[Tuple[float, Image]] = None
        self._latest_depth: Optional[Tuple[float, Image]] = None
        self._latest_info: Optional[Tuple[float, CameraInfo]] = None
        self._last_debug_ts: float = 0.0

        # 콜백 그룹 분리: 구독은 서비스 대기 중에도 계속 최신 프레임 수신
        self._sub_cg = MutuallyExclusiveCallbackGroup()
        self._srv_cg = ReentrantCallbackGroup()
        self._timer_cg = MutuallyExclusiveCallbackGroup()

        self.create_subscription(
            Image, TOPIC_RGB, self._on_rgb, qos_profile_sensor_data, callback_group=self._sub_cg
        )
        self.create_subscription(
            Image, TOPIC_DEPTH, self._on_depth, qos_profile_sensor_data, callback_group=self._sub_cg
        )
        self.create_subscription(
            CameraInfo, TOPIC_INFO, self._on_info, qos_profile_sensor_data, callback_group=self._sub_cg
        )

        self.debug_pub = self.create_publisher(Image, TOPIC_DEBUG_OUT, 2)
        self.infer_srv = self.create_service(
            InferPerception, SRV_INFER, self._handle_infer, callback_group=self._srv_cg
        )
        if self.publish_debug_image:
            self.create_timer(1.0 / self.debug_hz, self._debug_tick, callback_group=self._timer_cg)

        self.get_logger().info(
            f"[PERCEPTION] 상주 노드 기동 완료 | model={self.model_meta['alias']} ({self.model_tag}, "
            f"{self.weights_path.name}) | load={self.load_ms:.0f}ms | conf={self.conf_threshold:.2f} | "
            f"debug={self.publish_debug_image} ({self.debug_hz:.1f}Hz) | srv={SRV_INFER}"
        )

    # ------------------------------------------------------------------
    # 센서 구독 콜백
    # ------------------------------------------------------------------
    def _on_rgb(self, msg: Image) -> None:
        with self._frame_lock:
            self._latest_rgb = (time.monotonic(), msg)

    def _on_depth(self, msg: Image) -> None:
        with self._frame_lock:
            self._latest_depth = (time.monotonic(), msg)

    def _on_info(self, msg: CameraInfo) -> None:
        with self._frame_lock:
            self._latest_info = (time.monotonic(), msg)

    def _predict_locked(self, rgb_u8: np.ndarray, min_conf: Optional[float] = None) -> Tuple[List[RawDetection], float]:
        """GPU 추론 직렬화 (디버그 타이머와 서비스 호출 간 충돌 방지)."""
        with self._infer_lock:
            orig_conf = self.perceptor.conf_threshold
            if min_conf is not None and min_conf < orig_conf:
                self.perceptor.conf_threshold = float(min_conf)
            try:
                t0 = time.perf_counter()
                dets = self.perceptor.predict_raw(rgb_u8)
                ms = 1000.0 * (time.perf_counter() - t0)
                return dets, ms
            finally:
                self.perceptor.conf_threshold = orig_conf

    # ------------------------------------------------------------------
    # 디버그 오버레이 발행 (구 yolo_view.py 통합)
    # ------------------------------------------------------------------
    def _debug_tick(self) -> None:
        with self._frame_lock:
            item = self._latest_rgb
        if item is None:
            return
        ts, msg = item
        if ts <= self._last_debug_ts:
            return
        self._last_debug_ts = ts
        try:
            bgr = imgmsg_to_bgr(msg)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            dets, ms = self._predict_locked(rgb)
            vis = draw_overlay(bgr, dets, self.conf_threshold, self.model_tag, ms, shade_edges=True)
            self.debug_pub.publish(bgr_to_imgmsg(vis, msg.header))
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"[PERCEPTION] debug tick error: {exc}")

    # ------------------------------------------------------------------
    # 통합 추론 서비스 (/echo_trash/perception/infer)
    # ------------------------------------------------------------------
    def _handle_infer(self, request: InferPerception.Request, response: InferPerception.Response):
        mode = (request.mode or "").strip().lower()
        try:
            req = json.loads(request.request_json) if request.request_json else {}
        except Exception as exc:  # noqa: BLE001
            response.success = False
            response.result_json = "{}"
            response.message = f"invalid request_json: {exc}"
            return response

        try:
            if mode == "detect_3d":
                result = self._mode_detect_3d(req)
            elif mode == "segment_frames":
                result = self._mode_segment_frames(req)
            elif mode == "infer_image":
                result = self._mode_infer_image(req)
            else:
                response.success = False
                response.result_json = "{}"
                response.message = f"unknown mode: {mode!r} (expected detect_3d|segment_frames|infer_image)"
                return response
            response.success = True
            response.result_json = json.dumps(result, ensure_ascii=False)
            response.message = str(result.get("message", "ok"))
            return response
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"[PERCEPTION] mode={mode} failed: {exc}")
            response.success = False
            response.result_json = json.dumps({"error": str(exc)}, ensure_ascii=False)
            response.message = f"perception error: {exc}"
            return response

    def _grab_latest_rgbd(
        self,
        timeout_s: float = 5.0,
        require_after: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]]:
        """구독 중인 RGB + Depth + CameraInfo 최신 세트 확보."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._frame_lock:
                r, d, i = self._latest_rgb, self._latest_depth, self._latest_info
            if r is not None and d is not None and i is not None:
                if require_after is None or (r[0] >= require_after and d[0] >= require_after):
                    k = i[1].k
                    return imgmsg_to_bgr(r[1]), imgmsg_to_depth(d[1]), (float(k[0]), float(k[4]), float(k[2]), float(k[5]))
            time.sleep(0.03)
        return None

    def _save_evidence(self, tag: str, bgr: np.ndarray, vis: np.ndarray, meta: Dict[str, Any]) -> None:
        if not self.save_viz_dir:
            return
        sd = Path(self.save_viz_dir)
        (sd / "raw").mkdir(parents=True, exist_ok=True)
        (sd / "vis").mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
        cv2.imwrite(str(sd / "raw" / f"{ts}_{tag}.png"), bgr)
        cv2.imwrite(str(sd / "vis" / f"{ts}_{tag}_overlay.png"), vis)
        log_path = sd / "perception_calls.jsonl"
        rec = {"ts": ts, "tag": tag, **{k: v for k, v in meta.items() if k != "pts_world"}}
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # Mode 1: detect_3d (구 yolo_detect.py 추론+3D 투영 대체)
    # ------------------------------------------------------------------
    def _mode_detect_3d(self, req: Dict[str, Any]) -> Dict[str, Any]:
        conf_min = float(req.get("conf_threshold", self.conf_threshold))
        door = req.get("door", 0)
        zone = req.get("zone_xy")
        require_fresh = bool(req.get("require_fresh", True))
        timeout_s = float(req.get("grab_timeout_s", 5.0))
        cam_world = req.get("cam_world_matrix")
        if cam_world is None:
            raise ValueError("cam_world_matrix (4x4) is required for detect_3d")
        M = np.asarray(cam_world, dtype=float).reshape(4, 4)

        t_req = time.monotonic() if require_fresh else None
        grabbed = self._grab_latest_rgbd(timeout_s=timeout_s, require_after=t_req)
        if grabbed is None and require_fresh:
            # 신선 프레임 대기 실패 시 기존 버퍼라도 1회 시도
            grabbed = self._grab_latest_rgbd(timeout_s=0.5, require_after=None)
        if grabbed is None:
            return {
                "found": False,
                "weights": self.weights_path.name,
                "model_meta": self.model_meta,
                "message": "손목 카메라 토픽 못 받음 (wrist_cam_ros.py 실행 확인)",
            }

        bgr, depth, K = grabbed
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dets, infer_ms = self._predict_locked(rgb, min_conf=min(conf_min, MIN_INTERNAL_CONF))
        H, W = bgr.shape[:2]
        e0, e1 = EDGE_IGNORE_FRAC * W, (1.0 - EDGE_IGNORE_FRAC) * W

        vis = draw_overlay(bgr, dets, conf_min, self.model_tag, infer_ms, shade_edges=True)

        def _in_view(d_: RawDetection) -> bool:
            cx_ = 0.5 * (d_.bbox_xyxy[0] + d_.bbox_xyxy[2])
            return e0 < cx_ < e1

        others = [
            [d_.class_name, round(float(d_.conf), 2)]
            for d_ in dets
            if d_.class_name != BAG_CLASS and _in_view(d_)
        ]
        cand = [
            (i, float(d_.conf))
            for i, d_ in enumerate(dets)
            if d_.class_name == BAG_CLASS and float(d_.conf) >= conf_min and _in_view(d_)
        ]

        out_dir = Path(req.get("out_dir") or DEFAULT_OUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        img_rgb_path = out_dir / f"door{door}_rgb.png"
        img_vis_path = out_dir / f"door{door}_yolo.png"
        cv2.imwrite(str(img_rgb_path), bgr)
        cv2.imwrite(str(img_vis_path), vis)

        res: Dict[str, Any] = {
            "found": False,
            "weights": self.weights_path.name,
            "model_meta": self.model_meta,
            "infer_ms": round(infer_ms, 1),
            "cam_xyz": np.round(M[3, :3], 3).tolist(),
            "others": others,
            "n_bags": len(cand),
            "image": str(img_vis_path),
            "message": "봉투 감지 없음",
        }
        if not cand:
            self._save_evidence(f"door{door}_detect_none", bgr, vis, res)
            return res

        i_best, conf = max(cand, key=lambda x: x[1])
        m = dets[i_best].mask.astype(np.float32)
        if m.shape != (depth.shape[0], depth.shape[1]):
            m = cv2.resize(m, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)
        m_bin = m > 0.5
        m_bin = cv2.erode(m_bin.astype(np.uint8), np.ones((MASK_ERODE_PX, MASK_ERODE_PX), np.uint8)) > 0
        m_bin[:, :int(e0)] = False
        m_bin[:, int(e1):] = False

        vs, us = np.nonzero(m_bin)
        d_vals = depth[vs, us]
        ok = np.isfinite(d_vals) & (d_vals > 0.05) & (d_vals < 5.0)
        if int(ok.sum()) < 20:
            res["message"] = "유효 depth 픽셀 부족 (<20)"
            self._save_evidence(f"door{door}_detect_lowdepth", bgr, vis, res)
            return res

        fx, fy, cx, cy = K
        z = d_vals[ok]
        u = us[ok].astype(float)
        v = vs[ok].astype(float)
        # USD 카메라(-Z 전방, +Y 상방) → 월드 좌표
        P_usdcam = np.column_stack([(u - cx) / fx * z, -(v - cy) / fy * z, -z, np.ones_like(z)])
        Pw = (P_usdcam @ M)[:, :3]
        wx, wy = float(np.median(Pw[:, 0])), float(np.median(Pw[:, 1]))
        cam_xy = M[3, :2]
        h_vec = np.array([wx, wy]) - cam_xy
        h_vec = h_vec / max(1e-6, float(np.linalg.norm(h_vec)))
        wx, wy = wx + h_vec[0] * BIAS_CORR_M, wy + h_vec[1] * BIAS_CORR_M

        Pw_above = Pw[Pw[:, 2] > 0.02]
        if len(Pw_above) >= 20:
            P_full, c_xy, width_m = complete_back(Pw_above, cam_xy)
        else:
            P_full, c_xy, width_m = Pw_above, np.array([wx, wy]), 0.0
        Ps = voxel_downsample(P_full, SEND_VOXEL_M) if len(P_full) > 0 else np.empty((0, 3))

        res.update(
            found=True,
            conf=round(conf, 3),
            world_xy=[round(wx, 3), round(wy, 3)],
            center_xy=np.round(c_xy, 3).tolist(),
            width_m=round(width_m, 3),
            top_z=round(float(np.percentile(Pw[:, 2], 95)), 3),
            depth_m=round(float(np.median(z)), 3),
            mask_px=int(ok.sum()),
            n_pts=int(len(Ps)),
            pts_world=np.round(Ps, 4).tolist(),
            message="봉투 감지",
        )
        if zone and len(zone) >= 2:
            res["from_zone_cm"] = round(100.0 * math.hypot(wx - float(zone[0]), wy - float(zone[1])), 1)
        self._save_evidence(f"door{door}_detect", bgr, vis, res)
        return res

    # ------------------------------------------------------------------
    # Mode 2: segment_frames (vision_pick용 .npz 프레임 세그멘테이션)
    # ------------------------------------------------------------------
    def _mode_segment_frames(self, req: Dict[str, Any]) -> Dict[str, Any]:
        frames_file = str(req["frames_file"])
        target_xy = req.get("target_xy_world")
        target = (float(target_xy[0]), float(target_xy[1])) if target_xy else None
        bag_class = str(req.get("bag_class", BAG_CLASS))
        conf_min = float(req.get("conf_threshold", self.conf_threshold))
        target_radius_m = float(req.get("target_radius_m", 0.25))

        try:
            from echo_trash_manipulation.vision_pick.config import VisionPickConfig
            from echo_trash_manipulation.vision_pick.frame_io import load_frames, save_segs
            from echo_trash_manipulation.vision_pick.perception_yolo import extract_segmentation_points
            from echo_trash_manipulation.vision_pick.transforms import transform_points
        except ImportError:
            from src.part3_perception.vision_pick.config import VisionPickConfig
            from src.part3_perception.vision_pick.frame_io import load_frames, save_segs
            from src.part3_perception.vision_pick.perception_yolo import extract_segmentation_points
            from src.part3_perception.vision_pick.transforms import transform_points

        cfg = VisionPickConfig().perception
        frames = load_frames(frames_file)
        t0 = time.perf_counter()
        segs = []
        for frame in frames:
            H, W = frame.rgb_u8.shape[:2]
            raw_dets, _ = self._predict_locked(frame.rgb_u8, min_conf=min(conf_min, MIN_INTERNAL_CONF))
            candidates = []
            for det in raw_dets:
                if det.class_name != bag_class or det.conf < conf_min:
                    continue
                area = float(np.sum(det.mask))
                bg_pen = 0.2 if area > (0.45 * H * W) else 1.0
                candidates.append((det.conf * bg_pen, det))
            candidates.sort(key=lambda x: x[0], reverse=True)

            chosen = None
            first_ok, near_best = None, None
            for _, det in candidates:
                m_raw = det.mask
                if m_raw.shape != (H, W):
                    m_raw = cv2.resize(m_raw.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
                seg = extract_segmentation_points(
                    frame=frame,
                    raw_mask=m_raw,
                    cfg=cfg,
                    conf=det.conf,
                    class_id=det.class_id,
                    bbox_xyxy=det.bbox_xyxy,
                )
                if seg is None or len(seg.pts_opt) < cfg.min_eroded_pixels:
                    continue
                pts_w = transform_points(frame.T_world_cam_opt, seg.pts_opt)
                if int(np.sum(pts_w[:, 2] >= 0.05)) < cfg.min_eroded_pixels:
                    continue
                if target is None:
                    chosen = seg
                    break
                if first_ok is None:
                    first_ok = seg
                dist = float(np.linalg.norm(np.median(pts_w[:, :2], axis=0) - np.asarray(target, dtype=np.float64)))
                if dist <= target_radius_m and (near_best is None or dist < near_best[0]):
                    near_best = (dist, seg)
            if chosen is None:
                chosen = near_best[1] if near_best is not None else first_ok
            segs.append(chosen)

        segs_file = save_segs(frames_file.replace("_frames.npz", "_segs.npz"), segs)
        total_ms = round(1000.0 * (time.perf_counter() - t0), 1)
        return {
            "segs_file": segs_file,
            "n_frames": len(frames),
            "n_detected": sum(1 for s in segs if s is not None),
            "infer_ms": total_ms,
            "weights": self.weights_path.name,
            "model_meta": self.model_meta,
            "message": "ok",
        }

    # ------------------------------------------------------------------
    # Mode 3: infer_image (단위테스트·오프라인 이미지 직접 주입 추론)
    # ------------------------------------------------------------------
    def _mode_infer_image(self, req: Dict[str, Any]) -> Dict[str, Any]:
        image_path = Path(str(req["image_path"]))
        if not image_path.is_file():
            raise FileNotFoundError(f"image not found: {image_path}")
        conf_min = float(req.get("conf_threshold", self.conf_threshold))
        save_overlay = str(req.get("save_overlay_path", "")).strip()

        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise RuntimeError(f"cv2.imread failed: {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dets, infer_ms = self._predict_locked(rgb, min_conf=min(conf_min, MIN_INTERNAL_CONF))
        H, W = bgr.shape[:2]
        e0, e1 = EDGE_IGNORE_FRAC * W, (1.0 - EDGE_IGNORE_FRAC) * W

        filtered = [d for d in dets if d.conf >= conf_min]
        det_list = []
        for d in filtered:
            cx = 0.5 * (d.bbox_xyxy[0] + d.bbox_xyxy[2])
            det_list.append(
                {
                    "class_name": d.class_name,
                    "class_id": int(d.class_id),
                    "conf": round(float(d.conf), 4),
                    "bbox_xyxy": [int(v) for v in d.bbox_xyxy],
                    "mask_px": int(np.sum(d.mask)) if d.mask is not None else 0,
                    "in_view": bool(e0 < cx < e1),
                }
            )
        vis = draw_overlay(bgr, dets, conf_min, self.model_tag, infer_ms, shade_edges=True)
        if save_overlay:
            out_p = Path(save_overlay)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_p), vis)

        return {
            "image_path": str(image_path),
            "shape": [H, W],
            "conf_threshold": conf_min,
            "infer_ms": round(infer_ms, 1),
            "n_detections": len(det_list),
            "detections": det_list,
            "overlay_path": save_overlay,
            "weights": self.weights_path.name,
            "model_meta": self.model_meta,
            "message": "ok",
        }


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EchoPerceptionNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
