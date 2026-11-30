"""captures/corridor_continuous_log.json 결과를 발표/검증용 시각화 PNG로 생성합니다.

사용 예시:
  python3 src/part3_perception/plot_corridor_continuous.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = REPO_ROOT / "captures" / "corridor_continuous_log.json"
OUT_PNG = REPO_ROOT / "docs" / "images" / "perception_track_a" / "06_corridor_continuous_telemetry.png"


def main() -> None:
    data = json.loads(LOG_PATH.read_text(encoding="utf-8"))
    steps = data["steps"]

    dists = [s["true_dist_m"] for s in steps]
    dx = [s["error_pc_vs_gt"]["dXYZ_cm"][0] for s in steps]
    dy = [s["error_pc_vs_gt"]["dXYZ_cm"][1] for s in steps]
    dz = [s["error_pc_vs_gt"]["dXYZ_cm"][2] for s in steps]
    w_pc = [s["pc"]["width_cm"] for s in steps]
    w_gt = [s["gt"]["width_cm"] for s in steps]
    safe_pc = [s["pc"]["safe_cands"] for s in steps]
    safe_gt = [s["gt"]["safe_cands"] for s in steps]
    lookat_idx = next((i for i, s in enumerate(steps) if s["lookat_used"]), None)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)

    # 1) PC vs GT 위치 오차 추이
    ax = axes[0]
    ax.plot(dists, dx, "o-", label="dX (depth err)", linewidth=2)
    ax.plot(dists, dy, "s-", label="dY (lateral err)", linewidth=2)
    ax.plot(dists, dz, "^-", label="dZ (height err)", linewidth=2)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    if lookat_idx is not None:
        ax.axvline(dists[lookat_idx], color="crimson", linestyle=":", linewidth=1.8, label="Look-At ON (1.10m)")
    ax.invert_xaxis()
    ax.set_xlabel("True Distance to Bag (m)")
    ax.set_ylabel("PC - GT Error (cm)")
    ax.set_title("1. Target Position Error During Approach")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2) 폭 추정 & 안전 파지 후보 수
    ax = axes[1]
    ax.plot(dists, w_pc, "o-", color="#1f77b4", label="PC Width (cm)", linewidth=2)
    ax.plot(dists, w_gt, "--", color="#2ca02c", label="GT Width (cm)", linewidth=2)
    if lookat_idx is not None:
        ax.axvline(dists[lookat_idx], color="crimson", linestyle=":", linewidth=1.8)
    ax.invert_xaxis()
    ax.set_xlabel("True Distance to Bag (m)")
    ax.set_ylabel("Estimated Width (cm)")
    ax.set_title("2. Bag Width & Safe Grasp Candidates")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.bar([d - 0.015 for d in dists], safe_pc, width=0.025, alpha=0.35, color="#ff7f0e", label="PC Safe Cands")
    ax2.bar([d + 0.015 for d in dists], safe_gt, width=0.025, alpha=0.25, color="#2ca02c", label="GT Safe Cands")
    ax2.set_ylabel("Safe Candidates (#)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower left")

    # 3) 최종 스텝(0.80m) 측면(X-Z) IK 목표 지점 비교 (PC vs GT)
    ax = axes[2]
    last = steps[-1]
    ws = data["arm_workspace"]
    sh = ws["shoulder_in_base_m"]
    c_min, c_max = ws["chassis_aabb_min"], ws["chassis_aabb_max"]

    # 차체 & M0609 도달 반경 (0.90m)
    ax.add_patch(plt.Rectangle((c_min[0], max(0.0, c_min[2])), c_max[0] - c_min[0], c_max[2], color="#dddddd", ec="#666666", label="AMR Chassis"))
    theta = np.linspace(-np.pi / 2, np.pi / 2, 120)
    ax.plot(sh[0] + ws["reach_max_m"] * np.cos(theta), sh[2] + ws["reach_max_m"] * np.sin(theta), "--", color="#888888", linewidth=1.2, label="M0609 Reach (0.90m)")
    ax.scatter([sh[0]], [sh[2]], c="black", marker="s", s=50, zorder=5, label="Arm Shoulder")

    for tag, ik, col, mk in [
        ("PC", last["pc"]["top_ik_targets"], "#1f77b4", "o"),
        ("GT", last["gt"]["top_ik_targets"], "#d62728", "x"),
    ]:
        pts = [ik["ik_hover_xyz"], ik["ik_pre_grasp_xyz"], ik["ik_grasp_xyz"], ik["ik_lift_xyz"]]
        xs = [p[0] for p in pts]
        zs = [p[2] for p in pts]
        ax.plot(xs[:3], zs[:3], linestyle="-" if tag == "PC" else "--", color=col, linewidth=1.8, label=f"{tag} IK Path")
        ax.scatter(xs, zs, c=col, marker=mk, s=55, zorder=6)
        ax.scatter([ik["tcp_grasp_xyz"][0]], [ik["tcp_grasp_xyz"][2]], c=col, marker="*", s=110, zorder=7)

    # 라벨
    pc_ik = last["pc"]["top_ik_targets"]
    for name, key in [("Hover", "ik_hover_xyz"), ("Pre", "ik_pre_grasp_xyz"), ("Grasp", "ik_grasp_xyz"), ("TCP", "tcp_grasp_xyz")]:
        p = pc_ik[key]
        ax.annotate(name, (p[0] + 0.02, p[2] + 0.015), fontsize=8, color="#1f77b4")

    ax.set_xlim(-0.5, 1.15)
    ax.set_ylim(0.0, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("base_link X (m)")
    ax.set_ylabel("base_link Z (m)")
    ax.set_title("3. Final (0.80m) Side View: PC vs GT IK Targets")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG)
    print(f"Saved -> {OUT_PNG}")


if __name__ == "__main__":
    main()
