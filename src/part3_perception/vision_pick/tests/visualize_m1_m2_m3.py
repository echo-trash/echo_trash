#!/usr/bin/env python3
"""M1 + M2 + M3 종합 시각화 리포트 생성기 (4-패널 PNG + Isaac Sim 뷰포트 3D 마커).

패널 구성:
1. [M1] RGB + Aligned Depth 엣지 정합 오버레이
2. [M2] YOLO-Seg + 적응형 침식(빨강) + 유효 깊이(초록) + 추정 TCP 이미지 투영
3. [M3] 월드 XY 탑뷰: 3D 점군(높이 컬러) + 2D PCA 장축/단축 + 2FGP20 손가락 감싸기 폭(0.33m) + GT 비교
4. [M3] 월드 XZ 측면 프로파일: 점군 높이 + z_surface(75%) + z_g(파지 높이) + 바닥 클램핑선 + Min-Z 경계

실행:
    python3 src/part3_perception/vision_pick/tests/visualize_m1_m2_m3.py --host 10.10.0.2 --port 8226
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import zlib
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402
from src.part3_perception.vision_pick.config import VisionPickConfig  # noqa: E402
from src.part3_perception.vision_pick.grasp_pose_estimator import (  # noqa: E402
    compute_world_xy_pca,
    estimate_grasp_single_frame,
    fuse_multiframe_estimates,
    normalize_pi_yaw,
)
from src.part3_perception.vision_pick.perception_yolo import YoloSegPerceptor  # noqa: E402
from src.part3_perception.vision_pick.sensor_interface import (  # noqa: E402
    SensorFrame,
    filter_valid_depth,
    make_alignment_overlay_image,
)
from src.part3_perception.vision_pick.transforms import (  # noqa: E402
    invert_se3,
    transform_points,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="M1+M2+M3 종합 4-패널 시각화 리포트 생성")
    ap.add_argument("--host", default="10.10.0.2")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--out", default=str(REPO_ROOT / "captures/vision_pick/m1_m2_m3_viz_report.png"))
    args = ap.parse_args()

    cfg = VisionPickConfig()
    perceptor = YoloSegPerceptor(cfg.perception)
    perceptor.load()

    # 현재 Isaac Sim 씬에서 N=5 프레임 취득 (test_m2_m3_isaac.py로 씬이 올라와 있다고 가정, 없으면 안내)
    estimates = []
    first_frame = None
    first_seg = None
    gt_pts_world = None
    T_wb_last = None
    T_wa_last = None

    for _ in range(cfg.estimator.num_frames):
        grab_code = """
import builtins, sys, json, base64, zlib, numpy as np, omni.usd
from pxr import Usd, UsdGeom
from isaacsim.core.simulation_manager import SimulationManager

if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.config import VisionPickConfig
from vision_pick.sensor_interface import IsaacD455SensorInterface
from vision_pick.transforms import physx_pose7_xyzw_to_mat

cfg = VisionPickConfig()
sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view(cfg.robot.base_link_path)
lnks = list(v.shared_metatype.link_names)
Tl = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
T_world_arm = physx_pose7_xyzw_to_mat(Tl[lnks.index(cfg.robot.arm_base_link_name)])

sensor = getattr(builtins, "_vp_sensor", None)
if sensor is None:
    sensor = IsaacD455SensorInterface(cfg.camera, cfg.robot)
    sensor.initialize()
    builtins._vp_sensor = sensor
frame = sensor.capture(v)

st = omni.usd.get_context().get_stage()
bag_body = st.GetPrimAtPath("/World/test_bags/bag02/body")
gt_pts = np.zeros((0, 3), dtype=np.float32)
if bag_body.IsValid():
    bv = sv.create_rigid_body_view("/World/test_bags/bag02/body")
    btf = bv.get_transforms().reshape(-1).astype(float)
    T_cur = physx_pose7_xyzw_to_mat(btf)
    T0 = np.array(UsdGeom.Xformable(bag_body).ComputeLocalToWorldTransform(0), dtype=float).T
    U_s, _, Vt_s = np.linalg.svd(T0[:3, :3])
    R_pure = U_s @ Vt_s
    if np.linalg.det(R_pure) < 0:
        U_s[:, -1] *= -1.0
        R_pure = U_s @ Vt_s
    T0_pure = np.eye(4, dtype=float)
    T0_pure[:3, :3] = R_pure
    T0_pure[:3, 3] = T0[:3, 3]
    T0_inv = np.linalg.inv(T0_pure)
    arr = []
    for p in Usd.PrimRange(bag_body):
        if p.IsA(UsdGeom.Mesh) and p.IsActive():
            raw = UsdGeom.Mesh(p).GetPointsAttr().Get()
            if raw:
                pts = np.array(raw, dtype=float)
                M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), dtype=float).T
                pl = (T0_inv @ M @ np.hstack([pts, np.ones((len(pts), 1))]).T).T[:, :3]
                arr.append((T_cur @ np.hstack([pl, np.ones((len(pl), 1))]).T).T[:, :3])
    if arr:
        gt_pts = np.vstack(arr).astype(np.float32)

payload = {
    "rgb_shape": list(frame.rgb_u8.shape),
    "K": frame.K.tolist(),
    "T_world_cam_opt": frame.T_world_cam_opt.tolist(),
    "T_base_cam_opt": frame.T_base_cam_opt.tolist(),
    "T_world_base": frame.T_world_base.tolist(),
    "T_world_arm": T_world_arm.tolist(),
    "timestamp_s": frame.timestamp_s,
    "rgb_b64": base64.b64encode(zlib.compress(frame.rgb_u8.tobytes(), 6)).decode("ascii"),
    "depth_b64": base64.b64encode(zlib.compress(frame.depth_m.tobytes(), 6)).decode("ascii"),
    "gt_pts_shape": list(gt_pts.shape),
    "gt_pts_b64": base64.b64encode(zlib.compress(gt_pts.tobytes(), 6)).decode("ascii"),
}
print("VIZ_JSON:" + json.dumps(payload))
"""
        r = exec_remote(grab_code, host=args.host, port=args.port, timeout=20.0)
        if r.get("traceback"):
            raise RuntimeError("\n".join(r["traceback"]))
        line = [l for l in r.get("output", "").splitlines() if l.startswith("VIZ_JSON:")][-1]
        d = json.loads(line[len("VIZ_JSON:"):])

        H, W, _ = d["rgb_shape"]
        rgb_u8 = np.frombuffer(zlib.decompress(base64.b64decode(d["rgb_b64"])), dtype=np.uint8).reshape(H, W, 3)
        depth_m = np.frombuffer(zlib.decompress(base64.b64decode(d["depth_b64"])), dtype=np.float32).reshape(H, W)
        _, valid_mask, valid_ratio = filter_valid_depth(depth_m, cfg.camera.min_depth_m, cfg.camera.max_depth_m)
        frame = SensorFrame(
            rgb_u8=rgb_u8,
            depth_m=depth_m,
            valid_mask=valid_mask,
            valid_ratio=valid_ratio,
            K=np.array(d["K"], dtype=np.float64),
            T_world_cam_opt=np.array(d["T_world_cam_opt"], dtype=np.float64),
            T_base_cam_opt=np.array(d["T_base_cam_opt"], dtype=np.float64),
            T_world_base=np.array(d["T_world_base"], dtype=np.float64),
            timestamp_s=float(d["timestamp_s"]),
        )
        T_wa = np.array(d["T_world_arm"], dtype=np.float64)
        T_wb_last, T_wa_last = frame.T_world_base, T_wa
        if gt_pts_world is None and d["gt_pts_shape"][0] > 0:
            gt_pts_world = np.frombuffer(
                zlib.decompress(base64.b64decode(d["gt_pts_b64"])), dtype=np.float32
            ).reshape(d["gt_pts_shape"]).astype(np.float64)

        seg = perceptor.detect(frame)
        if seg is None:
            continue
        est = estimate_grasp_single_frame(frame, seg, T_wa, cfg.estimator)
        if est is None:
            continue
        estimates.append(est)
        if first_frame is None:
            first_frame, first_seg = frame, seg
        time.sleep(0.05)

    fused = fuse_multiframe_estimates(estimates, T_wb_last, T_wa_last, cfg.estimator)
    assert fused is not None and first_frame is not None and first_seg is not None

    # 월드 3D 점군 복원
    pts_w = transform_points(first_frame.T_world_cam_opt, first_seg.pts_opt)
    pts_w = pts_w[pts_w[:, 2] >= (cfg.estimator.floor_z_m + cfg.estimator.floor_point_margin_m)]

    # 1) M1 정합 오버레이
    m1_overlay = make_alignment_overlay_image(first_frame.rgb_u8, first_frame.depth_m, first_frame.valid_mask)

    # 2) M2 마스크 + 추정 파지 중심 & 단축 방향을 이미지 평면에 재투영
    import cv2
    m2_vis = first_frame.rgb_u8.copy()
    removed = first_seg.raw_mask & (~first_seg.eroded_mask)
    m2_vis[removed] = (m2_vis[removed].astype(np.float32) * 0.35 + np.array([255, 50, 50]) * 0.65).astype(np.uint8)
    m2_vis[first_seg.valid_depth_mask] = (
        m2_vis[first_seg.valid_depth_mask].astype(np.float32) * 0.55 + np.array([40, 230, 80]) * 0.45
    ).astype(np.uint8)
    x1, y1, x2, y2 = first_seg.bbox_xyxy
    cv2.rectangle(m2_vis, (x1, y1), (x2, y2), (255, 220, 0), 2)

    # 추정 3D TCP & 단축 양 끝을 이미지에 투영
    T_opt_w = invert_se3(first_frame.T_world_cam_opt)
    yaw = fused.yaw_world_rad
    u_minor = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    p_c = fused.pos_world_m
    p_l = p_c - u_minor * 0.165
    p_r = p_c + u_minor * 0.165
    proj_pts = transform_points(T_opt_w, np.stack([p_c, p_l, p_r], axis=0))
    uv = (first_frame.K @ proj_pts.T).T
    uv = (uv[:, :2] / uv[:, 2:3]).astype(int)
    cv2.line(m2_vis, tuple(uv[1]), tuple(uv[2]), (0, 255, 255), 3)
    cv2.circle(m2_vis, tuple(uv[0]), 7, (255, 230, 0), -1)
    cv2.circle(m2_vis, tuple(uv[1]), 6, (0, 200, 255), -1)
    cv2.circle(m2_vis, tuple(uv[2]), 6, (0, 200, 255), -1)

    # 3) Matplotlib 4-패널 종합 리포트
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=130)
    fig.patch.set_facecolor("#181a1f")

    # Panel 1: M1 Alignment
    ax = axes[0, 0]
    ax.imshow(m1_overlay)
    ax.set_title(
        f"M1: RGB-Depth Alignment (Valid={first_frame.valid_ratio*100:.1f}%, Yellow=0px Overlap)",
        color="white", fontsize=11, pad=8,
    )
    ax.axis("off")

    # Panel 2: M2 Perception + Projected Grasp
    ax = axes[0, 1]
    ax.imshow(m2_vis)
    ax.set_title(
        f"M2: YOLO v6 (conf={first_seg.conf:.2f}) + Erode({first_seg.erode_kernel_px}px) + Projected Jaw",
        color="white", fontsize=11, pad=8,
    )
    ax.axis("off")

    # Panel 3: M3 Top-Down XY + 2D PCA + 2FGP20 Jaw Footprint
    ax = axes[1, 0]
    ax.set_facecolor("#22252c")
    step = max(1, len(pts_w) // 3500)
    sc = ax.scatter(pts_w[::step, 0], pts_w[::step, 1], c=pts_w[::step, 2], cmap="viridis", s=4, alpha=0.85)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("World Z (m)", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.get_yticklabels(), color="white")

    # PCA 장축/단축 및 2FGP20 손가락 패드 위치(폭 0.33m)
    u_major = np.array([-np.sin(yaw), np.cos(yaw)])
    u_min2 = np.array([np.cos(yaw), np.sin(yaw)])
    ax.arrow(p_c[0], p_c[1], u_min2[0] * 0.14, u_min2[1] * 0.14, head_width=0.015, color="#00ff88", lw=2.2, label="Minor (Jaw Close)")
    ax.arrow(p_c[0], p_c[1], u_major[0] * 0.18, u_major[1] * 0.18, head_width=0.015, color="#ffaa00", lw=1.8, label="Major Axis")

    # 2FGP20 열린 양쪽 핑거 패드 (내측 0.33m, 패드 길이 0.09m)
    for sgn in (-1.0, 1.0):
        pad_c = p_c[:2] + sgn * u_min2 * (cfg.estimator.max_gripper_open_m * 0.5)
        p1 = pad_c - u_major * 0.045
        p2 = pad_c + u_major * 0.045
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#00e5ff", lw=5, solid_capstyle="round",
                label="2FGP20 Open Pads (0.33m)" if sgn < 0 else None)

    ax.scatter([p_c[0]], [p_c[1]], c="yellow", s=110, edgecolors="black", zorder=6, label="Est TCP")
    if gt_pts_world is not None and len(gt_pts_world) > 0:
        gt_c = 0.5 * (gt_pts_world.min(axis=0) + gt_pts_world.max(axis=0))
        ax.scatter([gt_c[0]], [gt_c[1]], c="red", marker="x", s=100, lw=2.5, zorder=7, label="GT BBox Center")

    ax.set_aspect("equal", "box")
    ax.set_xlabel("World X (m)", color="white")
    ax.set_ylabel("World Y (m)", color="white")
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, facecolor="#181a1f", labelcolor="white")
    ax.set_title(
        f"M3 Top-View XY: Yaw={np.degrees(yaw):.1f}°, Width={fused.width_minor_m*100:.1f}cm, Std={np.max(fused.std_pos_world_m)*100:.2f}cm",
        color="white", fontsize=11, pad=8,
    )

    # Panel 4: M3 Side Profile XZ (높이·클램핑·카메라 Min-Z)
    ax = axes[1, 1]
    ax.set_facecolor("#22252c")
    ax.scatter(pts_w[::step, 0], pts_w[::step, 2], c="#4fc3f7", s=3, alpha=0.55, label="3D Bag Points")
    cam_z = float(first_frame.T_world_cam_opt[2, 3])
    ax.axhline(fused.z_surface_m, color="#ffeb3b", ls="--", lw=1.8, label=f"z_surface (p75) = {fused.z_surface_m:.3f}m")
    ax.axhline(fused.pos_world_m[2], color="#00ff88", ls="-", lw=2.2, label=f"z_grasp (TCP) = {fused.pos_world_m[2]:.3f}m")
    ax.axhline(cfg.estimator.floor_z_m + cfg.estimator.finger_floor_clearance_m, color="#ff5252", ls=":", lw=1.8,
               label=f"Floor Clamp = {cfg.estimator.floor_z_m + cfg.estimator.finger_floor_clearance_m:.3f}m")
    ax.axhline(cam_z - cfg.camera.min_depth_m, color="#ff9800", ls="-.", lw=1.6,
               label=f"D455 Min-Z Cutoff = {cam_z - cfg.camera.min_depth_m:.3f}m (Cam z={cam_z:.2f}m)")
    ax.scatter([p_c[0]], [p_c[2]], c="yellow", s=110, edgecolors="black", zorder=6)
    ax.set_ylim(-0.02, max(0.55, cam_z - cfg.camera.min_depth_m + 0.08))
    ax.set_xlabel("World X (m)", color="white")
    ax.set_ylabel("World Z (m)", color="white")
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, facecolor="#181a1f", labelcolor="white")
    ax.set_title("M3 Side Profile XZ: Surface Height, Grasp Z & Safety Bounds", color="white", fontsize=11, pad=8)

    fig.suptitle(
        f"Echo Trash vision_pick (M1+M2+M3) | Est TCP World = [{p_c[0]:.3f}, {p_c[1]:.3f}, {p_c[2]:.3f}] m | Stable={fused.is_stable}",
        color="white", fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_p), facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"REPORT_SAVED: {out_p}")


if __name__ == "__main__":
    main()
