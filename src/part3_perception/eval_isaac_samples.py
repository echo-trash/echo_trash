"""captures/isaac_samples/*.npz 실제 Isaac Sim 샘플 일괄 평가 및 시각화.

새 쓰레기봉투 모델이나 시점 샘플을 captures/isaac_samples/에 추가하면
이 스크립트 한 번으로 GT vs Raw Partial vs 보정 후(Completed) 결과를 일괄 비교합니다.
"""

from __future__ import annotations

import glob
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
    FLOOR_MARGIN_M,
    CameraIntrinsics,
    extract_bag_pointcloud_in_base_link,
    voxel_downsample,
)
from grasp_planner import classify_and_extract_targets  # noqa: E402


def main() -> None:
    sample_dir = REPO_ROOT / "captures" / "isaac_samples"
    npz_files = sorted(glob.glob(str(sample_dir / "*.npz")))
    if not npz_files:
        print("No .npz samples found in", sample_dir)
        return

    n = len(npz_files)
    fig, axes = plt.subplots(n, 3, figsize=(14, 3.8 * n), dpi=120)
    if n == 1:
        axes = axes[None, :]

    print(
        f"{'Sample':<26} | {'GT morph':<15} | {'Comp morph':<15} | "
        f"{'Raw dX':>7} {'Comp dX':>8} | {'GT w':>6} {'Raw w':>6} {'Comp w':>6}"
    )
    print("-" * 108)

    for row, path in enumerate(npz_files):
        name = Path(path).stem
        d = np.load(path)
        rgb = d["rgb"]
        depth_m = d["depth_m"]
        mask = d["mask"]
        intr = CameraIntrinsics.from_camera_info_k(d["K"], int(d["width"]), int(d["height"]))
        T_base_cam = d["T_base_cam"]
        gt_raw = d["gt_pts_base"].astype(np.float64)
        gt_pts = voxel_downsample(gt_raw[gt_raw[:, 2] >= FLOOR_MARGIN_M])

        raw_pts = extract_bag_pointcloud_in_base_link(
            depth_m, mask, intr, T_base_cam, complete_back_symmetry=False
        )
        comp_pts = extract_bag_pointcloud_in_base_link(
            depth_m, mask, intr, T_base_cam, complete_back_symmetry=True
        )

        gt_res = classify_and_extract_targets(gt_pts)
        raw_res = classify_and_extract_targets(raw_pts)
        comp_res = classify_and_extract_targets(comp_pts)

        gt_t, raw_t, comp_t = gt_res["targets"][0], raw_res["targets"][0], comp_res["targets"][0]
        raw_dx = (raw_t[0][0] - gt_t[0][0]) * 100.0
        comp_dx = (comp_t[0][0] - gt_t[0][0]) * 100.0

        print(
            f"{name:<26} | {gt_res['morphology']:<15} | {comp_res['morphology']:<15} | "
            f"{raw_dx:+6.2f}cm {comp_dx:+7.2f}cm | "
            f"{gt_t[3]*100:5.1f}cm {raw_t[3]*100:5.1f}cm {comp_t[3]*100:5.1f}cm"
        )

        # Col 0: RGB + Mask
        axes[row, 0].imshow(rgb)
        axes[row, 0].contour(mask.astype(float), levels=[0.5], colors="red", linewidths=1.3)
        axes[row, 0].set_title(f"{name}\nRGB + Mask ({int(mask.sum())} px)")
        axes[row, 0].axis("off")

        # Col 1: Top-down X-Y
        ax = axes[row, 1]
        ax.scatter(gt_pts[:, 0], gt_pts[:, 1], c="lightgray", s=12, label="GT 360°")
        ax.scatter(comp_pts[:, 0], comp_pts[:, 1], c="dodgerblue", s=12, alpha=0.7, label=f"Comp ({len(comp_pts)})")
        ax.scatter([gt_t[0][0]], [gt_t[0][1]], c="green", marker="*", s=140, zorder=5, label="GT")
        ax.scatter([raw_t[0][0]], [raw_t[0][1]], c="red", marker="X", s=80, alpha=0.6, zorder=6, label="Raw")
        ax.scatter([comp_t[0][0]], [comp_t[0][1]], c="navy", marker="P", s=95, zorder=7, label="Comp")
        ax.set_title(f"Top-Down X-Y | dX: {raw_dx:+.1f} -> {comp_dx:+.1f}cm\nw: {raw_t[3]*100:.1f} -> {comp_t[3]*100:.1f}cm (GT {gt_t[3]*100:.1f})")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6.5, loc="upper right")

        # Col 2: Side X-Z
        ax2 = axes[row, 2]
        ax2.scatter(gt_pts[:, 0], gt_pts[:, 2], c="lightgray", s=12)
        ax2.scatter(comp_pts[:, 0], comp_pts[:, 2], c="dodgerblue", s=12, alpha=0.7)
        ax2.scatter([gt_t[0][0]], [gt_t[0][2]], c="green", marker="*", s=140, zorder=5)
        ax2.scatter([comp_t[0][0]], [comp_t[0][2]], c="navy", marker="P", s=95, zorder=7)
        ax2.axhline(FLOOR_MARGIN_M, color="gray", linestyle="--", linewidth=0.8)
        ax2.set_title(f"Side X-Z | morph: {comp_res['morphology']}")
        ax2.set_aspect("equal", adjustable="box")
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_png = sample_dir / "all_samples_eval.png"
    plt.savefig(out_png)
    print(f"\nSAVED: {out_png}")


if __name__ == "__main__":
    main()
