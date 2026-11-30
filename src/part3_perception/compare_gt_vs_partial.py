"""GT 전체(360°) 점군 vs 카메라 앞면 부분 점군의 grasp_planner 결과 비교 및 시각화.

Isaac Sim 없이도 실제 `grasp_planner.classify_and_extract_targets()`에
1) 360° 전체 표면 점군(GT)과
2) 가상 Depth 카메라 Z-버퍼로 관측한 앞면 부분 점군(`extract_bag_pointcloud_in_base_link`)
을 각각 넣어 형태 분류, 중심(X) 편향, 폭, 닫힘 축 오차를 정량 비교하고 PNG로 저장합니다.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "part3_perception"))
sys.path.insert(0, str(REPO_ROOT / "assets" / "robot" / "mobile_manipulator" / "demo_bag_pick"))

from depth_to_pointcloud import (  # noqa: E402
    CameraIntrinsics,
    extract_bag_pointcloud_in_base_link,
    voxel_downsample,
)
from grasp_planner import classify_and_extract_targets  # noqa: E402
from test_depth_to_pointcloud import _make_camera_to_base_tf  # noqa: E402


def _sample_ellipsoid(center: np.ndarray, radii: np.ndarray, n_u: int = 80, n_v: int = 50) -> np.ndarray:
    u = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
    v = np.linspace(0.05, np.pi - 0.05, n_v)
    uu, vv = np.meshgrid(u, v)
    x = center[0] + radii[0] * np.sin(vv) * np.cos(uu)
    y = center[1] + radii[1] * np.sin(vv) * np.sin(uu)
    z = center[2] + radii[2] * np.cos(vv)
    pts = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    return pts[pts[:, 2] >= 0.025]


def _render_depth_and_mask(
    pts_full_base: np.ndarray,
    intr: CameraIntrinsics,
    T_base_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """3D 표면 점군을 Z-버퍼로 래스터화해 실제 카메라 앞면만 보이는 Depth + Mask 생성."""
    T_cam_base = np.linalg.inv(T_base_cam)
    pts_cam = pts_full_base @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
    in_front = pts_cam[:, 2] > 0.15
    pts_cam = pts_cam[in_front]

    u = np.round(pts_cam[:, 0] * intr.fx / pts_cam[:, 2] + intr.cx).astype(int)
    v = np.round(pts_cam[:, 1] * intr.fy / pts_cam[:, 2] + intr.cy).astype(int)
    valid = (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
    u, v, z = u[valid], v[valid], pts_cam[valid, 2]

    depth_m = np.full((intr.height, intr.width), np.inf, dtype=np.float64)
    mask = np.zeros((intr.height, intr.width), dtype=bool)

    # 가까운 점 우선(Z-buffer) + 3x3 스플랫으로 앞면만 기록
    order = np.argsort(z)[::-1]  # 먼 점부터 덮어써서 가장 가까운 앞면이 남도록
    for idx in order:
        ui, vi, zi = int(u[idx]), int(v[idx]), float(z[idx])
        v0, v1 = max(0, vi - 1), min(intr.height, vi + 2)
        u0, u1 = max(0, ui - 1), min(intr.width, ui + 2)
        patch = depth_m[v0:v1, u0:u1]
        closer = zi < patch
        patch[closer] = zi
        mask[v0:v1, u0:u1] |= closer

    depth_m[~mask] = 3.0
    return depth_m, mask


def main() -> None:
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    cam_pos = np.array([0.30, 0.0, 0.55])
    T_base_cam = _make_camera_to_base_tf(cam_pos, pitch_down_deg=25.0)

    cases = [
        ("1. Standing Pouch (20L)", _sample_ellipsoid(np.array([0.82, 0.0, 0.18]), np.array([0.13, 0.12, 0.18]))),
        ("2. Lying Elongated", _sample_ellipsoid(np.array([0.82, 0.0, 0.10]), np.array([0.09, 0.19, 0.09]))),
        ("3. Slumped Blob", _sample_ellipsoid(np.array([0.82, 0.0, 0.10]), np.array([0.18, 0.17, 0.10]))),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), dpi=130)
    print(
        f"{'Case':<24} | {'GT w':>6} | {'Raw dX':>7} {'Raw w':>6} | "
        f"{'Comp dX':>7} {'Comp w':>6} | {'Comp morph':<15}"
    )
    print("-" * 92)

    for ax, (name, pts_dense) in zip(axes, cases):
        gt_pts = voxel_downsample(pts_dense)
        depth_m, mask = _render_depth_and_mask(pts_dense, intr, T_base_cam)
        raw_pts = extract_bag_pointcloud_in_base_link(
            depth_m, mask, intr, T_base_cam, complete_back_symmetry=False
        )
        comp_pts = extract_bag_pointcloud_in_base_link(
            depth_m, mask, intr, T_base_cam, complete_back_symmetry=True
        )

        gt_res = classify_and_extract_targets(gt_pts)
        raw_res = classify_and_extract_targets(raw_pts)
        comp_res = classify_and_extract_targets(comp_pts)

        gt_t = gt_res["targets"][0]
        raw_t = raw_res["targets"][0]
        comp_t = comp_res["targets"][0]
        raw_dx_cm = (raw_t[0][0] - gt_t[0][0]) * 100.0
        comp_dx_cm = (comp_t[0][0] - gt_t[0][0]) * 100.0

        print(
            f"{name:<24} | {gt_t[3]*100:5.1f}cm | {raw_dx_cm:+6.2f}cm {raw_t[3]*100:5.1f}cm | "
            f"{comp_dx_cm:+6.2f}cm {comp_t[3]*100:5.1f}cm | {comp_res['morphology']:<15}"
        )

        # Top-down X-Y 비교 플롯 (GT vs 보정 전 vs 보정 후)
        ax.scatter(gt_pts[:, 0], gt_pts[:, 1], c="lightgray", s=16, label="GT Full 360°")
        ax.scatter(comp_pts[:, 0], comp_pts[:, 1], c="dodgerblue", s=16, alpha=0.75, label=f"Completed ({len(comp_pts)})")
        ax.scatter([gt_t[0][0]], [gt_t[0][1]], c="green", marker="*", s=180, zorder=5, label="GT Target")
        ax.scatter([raw_t[0][0]], [raw_t[0][1]], c="red", marker="X", s=90, alpha=0.6, zorder=6, label="Before (Raw)")
        ax.scatter([comp_t[0][0]], [comp_t[0][1]], c="navy", marker="P", s=110, zorder=7, label="After (Symmetry)")

        for t, col in ((gt_t, "green"), (comp_t, "navy")):
            p0, u_ax = t[0][:2], t[1][:2]
            ax.plot([p0[0] - 0.12 * u_ax[0], p0[0] + 0.12 * u_ax[0]],
                    [p0[1] - 0.12 * u_ax[1], p0[1] + 0.12 * u_ax[1]], color=col, linewidth=2)

        ax.set_title(
            f"{name}\n"
            f"dX: {raw_dx_cm:+.1f}cm -> {comp_dx_cm:+.1f}cm | "
            f"w: {raw_t[3]*100:.1f} -> {comp_t[3]*100:.1f}cm (GT {gt_t[3]*100:.1f})"
        )
        ax.set_xlabel("X forward (m)  [Camera at X=0.30]")
        ax.set_ylabel("Y left (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")

    plt.tight_layout()
    out_path = REPO_ROOT / "captures" / "part3_gt_vs_partial_planner.png"
    os.makedirs(out_path.parent, exist_ok=True)
    plt.savefig(out_path)
    print(f"\nSAVED: {out_path}")


if __name__ == "__main__":
    main()
