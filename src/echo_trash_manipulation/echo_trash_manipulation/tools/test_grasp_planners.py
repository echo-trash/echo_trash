"""3종 파지 플래너(vision_pick / depth_3d_pca / pointcloud_surface) 공통 인터페이스 단독 테스트."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
REPO_ROOT = _THIS.parents[4]
_PKG_PARENT = _THIS.parents[2]
for _p in (str(REPO_ROOT), str(_PKG_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from echo_trash_manipulation.planners import GRASP_PLANNERS, create_grasp_planner  # noqa: E402
from echo_trash_manipulation.planners import depth_3d_pca as _d3p  # noqa: E402
from echo_trash_manipulation.planners.pointcloud_surface.closed_loop_grasp import (  # noqa: E402
    wrist_surface_grasp as _wsg,
)


def _draw_gripper_pads_3d(ax, gx: float, gy: float, gz: float, close_yaw_rad: float, width_m: float, approach_vec=None) -> None:
    """3D 플롯 위에 그리퍼 닫힘축(양쪽 손가락 패드)과 접근축을 직관적으로 표시."""
    ux, uy = math.cos(close_yaw_rad), math.sin(close_yaw_rad)
    half = max(0.06, 0.5 * width_m)
    p1 = np.array([gx - half * ux, gy - half * uy, gz])
    p2 = np.array([gx + half * ux, gy + half * uy, gz])
    # 두 손가락을 잇는 닫힘축 (양쪽 패드가 안쪽으로 오므라드는 선)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="#E53935", lw=3.0, label="Gripper Close Axis (Finger-to-Finger)")
    # 양쪽 집게 손가락 패드 (수직 바)
    for pt, lbl in ((p1, "Finger Pads (Clamp)"), (p2, None)):
        ax.plot([pt[0], pt[0]], [pt[1], pt[1]], [pt[2] - 0.04, pt[2] + 0.04], color="#B71C1C", lw=5.0, label=lbl)
    ax.scatter([gx], [gy], [gz], c="#FFD600", edgecolors="black", s=95, marker="o", zorder=10, label="TCP Grasp Point")
    if approach_vec is not None:
        av = np.asarray(approach_vec, dtype=float)
        av = av / max(float(np.linalg.norm(av)), 1e-6)
        start = np.array([gx, gy, gz]) - 0.14 * av
        ax.quiver(start[0], start[1], start[2], 0.14 * av[0], 0.14 * av[1], 0.14 * av[2],
                  color="#1E88E5", linewidth=2.4, arrow_length_ratio=0.25, label="Approach Dir")


def _save_planner_visuals(pts: np.ndarray, results: list, out_dir: Path) -> list[str]:
    """각 파지 플래너별 개별 3D 동작 시각화 PNG 생성."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved: list[str] = []
    res_map = {r["planner_name"]: r for r in results}

    # 1) depth_3d_pca 개별 시각화 (좌: 3D 점군+파지점+그리퍼 패드+접근축 / 우: XZ Pre-IK 필터)
    r3 = res_map["depth_3d_pca"]
    cands_3d, _ = _d3p.generate_grasp_candidates(pts)
    valid_3d, _ = _d3p.pre_ik_safety_filter(cands_3d)
    fig = plt.figure(figsize=(12.2, 5.0), dpi=150)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=pts[:, 2], cmap="viridis", s=5, alpha=0.38)
    gx, gy, gz = r3["grasp_xyz_base"]
    yaw = math.radians(r3["closing_yaw_deg"])
    appr = valid_3d[0]["ax"] if valid_3d else np.array([0.0, 0.0, -1.0])
    _draw_gripper_pads_3d(ax1, gx, gy, gz, yaw, r3["width_m"], approach_vec=appr)
    ax1.set_title(f"depth_3d_pca — 3D Grasp Pose\nwidth={r3['width_m']*100:.1f}cm, close_yaw={r3['closing_yaw_deg']:.1f}°, z={gz:.3f}m", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Base X (m)")
    ax1.set_ylabel("Base Y (m)")
    ax1.set_zlabel("Base Z (m)")
    ax1.view_init(elev=28, azim=-55)
    ax1.legend(fontsize=7.5, loc="upper left")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(pts[:, 0], pts[:, 2], c="#607D8B", s=6, alpha=0.35, label="Bag Surface (XZ)")
    if cands_3d:
        rej_pts = np.array([c["tcp_grasp"] for c in cands_3d])
        ax2.scatter(rej_pts[:, 0], rej_pts[:, 2], c="#EF9A9A", s=24, marker="o", alpha=0.7, label=f"All Candidates ({len(cands_3d)})")
    if valid_3d:
        val_pts = np.array([c["tcp_grasp"] for c in valid_3d])
        ax2.scatter(val_pts[:, 0], val_pts[:, 2], c="#2E7D32", s=85, marker="*", zorder=6, label=f"Pre-IK Valid ({len(valid_3d)})")
    ax2.axhline(0.0, color="#37474F", lw=1.2)
    ax2.set_title(f"depth_3d_pca — Side View & Pre-IK Filter\nz={gz:.3f}m, valid={len(valid_3d)}/{len(cands_3d)} ({r3['elapsed_ms']}ms)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Base X (m)")
    ax2.set_ylabel("Base Z (m)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    p3 = out_dir / "planner_depth_3d_pca.png"
    fig.savefig(str(p3))
    plt.close(fig)
    saved.append(str(p3))

    # 2) pointcloud_surface (changro) 개별 시각화 (좌: 3D 점군+선택 슬라이스+그리퍼 패드 / 우: 높이×각도 스코어)
    rp = res_map["pointcloud_surface"]
    cands_pc, top_z, body_top = _wsg.analyze(pts)
    fig = plt.figure(figsize=(12.2, 5.0), dpi=150)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    gx, gy, gz = rp["grasp_xyz_base"]
    yaw = math.radians(rp["closing_yaw_deg"])
    in_slice = np.abs(pts[:, 2] - gz) <= 0.015
    ax1.scatter(pts[~in_slice, 0], pts[~in_slice, 1], pts[~in_slice, 2], c="#90A4AE", s=4, alpha=0.28)
    ax1.scatter(pts[in_slice, 0], pts[in_slice, 1], pts[in_slice, 2], c="#00C853", s=18, alpha=0.95, label=f"Selected Slice (z={gz:.2f}m)")
    _draw_gripper_pads_3d(ax1, gx, gy, gz, yaw, rp["width_m"], approach_vec=np.array([0.0, 0.0, -1.0]))
    ax1.set_title(f"pointcloud_surface (changro) — 3D Slice Grasp\nwidth={rp['width_m']*100:.1f}cm, close_yaw={rp['closing_yaw_deg']:.1f}°, z={gz:.2f}m", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Base X (m)")
    ax1.set_ylabel("Base Y (m)")
    ax1.set_zlabel("Base Z (m)")
    ax1.view_init(elev=28, azim=-55)
    ax1.legend(fontsize=7.5, loc="upper left")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    if cands_pc:
        zs = np.array([c["z"] for c in cands_pc], dtype=float)
        ths = np.array([c["theta"] for c in cands_pc], dtype=float)
        scs = np.array([c["score"] for c in cands_pc], dtype=float)
        surf = ax2.plot_trisurf(ths, zs, scs, cmap="plasma", alpha=0.82, edgecolor="none")
        ax2.scatter(ths, zs, scs, c=scs, cmap="plasma", s=16, alpha=0.9)
        b0 = cands_pc[0]
        ax2.scatter([b0["theta"]], [b0["z"]], [b0["score"] + 0.08], s=140, c="#00E676", edgecolors="black", marker="*", zorder=10,
                    label=f"Peak (θ={b0['theta']:.0f}°, z={b0['z']:.2f}m, score={b0['score']:.2f})")
        fig.colorbar(surf, ax=ax2, shrink=0.65, pad=0.08, label="Grasp Score")
    ax2.set_title(f"pointcloud_surface — 3D Score Landscape\n(θ × Slice Z → Score, {len(cands_pc)} cands, {rp['elapsed_ms']}ms)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Closing Angle θ (deg)")
    ax2.set_ylabel("Slice Height Z (m)")
    ax2.set_zlabel("Grasp Score")
    ax2.view_init(elev=30, azim=-130)
    ax2.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    pp = out_dir / "planner_pointcloud_surface.png"
    fig.savefig(str(pp))
    plt.close(fig)
    saved.append(str(pp))

    return saved


def _synth_bag_surface(cx: float = 0.68, cy: float = 0.04, yaw_deg: float = 28.0) -> np.ndarray:
    """실물 20L 종량제 봉투 3D 표면 점군 생성 (base_link 기준)."""
    rng = np.random.default_rng(7)
    n_side, n_top = 900, 300
    a, b, h = 0.135, 0.095, 0.34
    th = rng.uniform(0.0, 2.0 * np.pi, n_side)
    z = rng.uniform(0.03, h * 0.92, n_side)
    scale = 1.0 - 0.35 * (z / h) ** 1.6
    lx = a * scale * np.cos(th) + rng.normal(0.0, 0.004, n_side)
    ly = b * scale * np.sin(th) + rng.normal(0.0, 0.004, n_side)

    th_t = rng.uniform(0.0, 2.0 * np.pi, n_top)
    r_t = np.sqrt(rng.uniform(0.0, 1.0, n_top))
    lx_t = r_t * a * 0.65 * np.cos(th_t)
    ly_t = r_t * b * 0.65 * np.sin(th_t)
    z_t = h - 0.04 * (r_t ** 2) + rng.normal(0.0, 0.004, n_top)

    lx_all = np.concatenate([lx, lx_t])
    ly_all = np.concatenate([ly, ly_t])
    z_all = np.concatenate([z, z_t])
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    wx = cx + c * lx_all - s * ly_all
    wy = cy + s * lx_all + c * ly_all
    return np.column_stack([wx, wy, z_all])


def main() -> int:
    ap = argparse.ArgumentParser(description="3종 파지 플래너 공통 인터페이스 단독 검증")
    ap.add_argument("--out-dir", default="docs/evidence/manipulation")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pts = _synth_bag_surface()
    results = []
    for name in GRASP_PLANNERS:
        planner = create_grasp_planner(name)
        res = planner.plan(pts)
        results.append(asdict(res))
        print(
            f"[{name}] ok={res.ok} | xyz={res.grasp_xyz_base} | yaw={res.closing_yaw_deg}° | "
            f"width={res.width_m*100:.1f}cm | valid={res.n_valid}/{res.n_candidates} | {res.elapsed_ms:.1f}ms"
        )

    saved_pngs = _save_planner_visuals(pts, results, out_dir)
    (out_dir / "grasp_planners_unit_report.json").write_text(
        json.dumps({"n_points": int(len(pts)), "results": results, "figures": saved_pngs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md = [
        "# Echo Trash — 3종 파지 플래너 공통 인터페이스 단독 검증 리포트",
        "",
        "| 플래너 | 성공 | 파지 중심 (base_link, m) | 닫힘 Yaw | 폭 (cm) | 유효/후보 | 연산 (ms) |",
        "| :--- | :-: | :--- | :-: | :-: | :-: | :-: |",
    ]
    for r in results:
        md.append(
            f"| `{r['planner_name']}` | `{r['ok']}` | `{r['grasp_xyz_base']}` | `{r['closing_yaw_deg']}°` | "
            f"`{r['width_m']*100:.1f}` | `{r['n_valid']}/{r['n_candidates']}` | `{r['elapsed_ms']}` |"
        )
    md += [
        "",
        "## 플래너별 시각화 산출물",
        "- `vision_pick`: `manipulation_pca_ik_reposition.png`",
        "- `depth_3d_pca`: `planner_depth_3d_pca.png`",
        "- `pointcloud_surface`: `planner_pointcloud_surface.png`",
    ]
    (out_dir / "grasp_planners_unit_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    assert all(r["ok"] for r in results), "One or more grasp planners failed!"
    print(f"[PASS] All {len(results)} grasp planners verified -> {out_dir / 'grasp_planners_unit_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
