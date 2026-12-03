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


def _save_planner_visuals(pts: np.ndarray, results: list, out_dir: Path) -> list[str]:
    """각 파지 플래너별 개별 동작 시각화 PNG 생성 (XY 탑뷰 + 알고리즘 핵심 분석 패널)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved: list[str] = []
    res_map = {r["planner_name"]: r for r in results}

    # 1) depth_3d_pca 개별 시각화 (XY 파지축 + XZ 측면 접근/Pre-IK 후보 필터)
    r3 = res_map["depth_3d_pca"]
    cands_3d, _ = _d3p.generate_grasp_candidates(pts)
    valid_3d, _ = _d3p.pre_ik_safety_filter(cands_3d)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    ax1.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], cmap="viridis", s=7, alpha=0.65)
    gx, gy, gz = r3["grasp_xyz_base"]
    yaw = math.radians(r3["closing_yaw_deg"])
    ax1.scatter([gx], [gy], c="red", s=80, marker="x", linewidths=2.5, label="Selected Grasp")
    ax1.arrow(gx, gy, 0.11 * math.cos(yaw), 0.11 * math.sin(yaw), head_width=0.014, color="#E53935", lw=2.2, label="Gripper Close Axis")
    ax1.set_aspect("equal")
    ax1.set_title(f"depth_3d_pca — XY Top View\nwidth={r3['width_m']*100:.1f}cm, yaw={r3['closing_yaw_deg']:.1f}°", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Base X (m)")
    ax1.set_ylabel("Base Y (m)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="upper left")

    ax2.scatter(pts[:, 0], pts[:, 2], c="#607D8B", s=6, alpha=0.35, label="Bag Surface (XZ)")
    if cands_3d:
        rej_pts = np.array([c["tcp_grasp"] for c in cands_3d])
        ax2.scatter(rej_pts[:, 0], rej_pts[:, 2], c="#EF9A9A", s=24, marker="o", alpha=0.7, label=f"All Candidates ({len(cands_3d)})")
    if valid_3d:
        val_pts = np.array([c["tcp_grasp"] for c in valid_3d])
        ax2.scatter(val_pts[:, 0], val_pts[:, 2], c="#2E7D32", s=85, marker="*", zorder=6, label=f"Pre-IK Valid ({len(valid_3d)})")
    ax2.axhline(0.0, color="#37474F", lw=1.2)
    ax2.set_title(f"depth_3d_pca — Side View & Pre-IK Filter\nz={gz:.3f}m, valid={len(valid_3d)}/{len(cands_3d)} ({r3['elapsed_ms']}ms)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Base X (m)")
    ax2.set_ylabel("Base Z (m)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    p3 = out_dir / "planner_depth_3d_pca.png"
    fig.savefig(str(p3))
    plt.close(fig)
    saved.append(str(p3))

    # 2) pointcloud_surface (changro) 개별 시각화 (XY 단면 파지축 + 높이×각도 스코어 분포)
    rp = res_map["pointcloud_surface"]
    cands_pc, top_z, body_top = _wsg.analyze(pts)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    ax1.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], cmap="viridis", s=7, alpha=0.65)
    gx, gy, gz = rp["grasp_xyz_base"]
    yaw = math.radians(rp["closing_yaw_deg"])
    ax1.scatter([gx], [gy], c="red", s=80, marker="x", linewidths=2.5, label="Best Slice Grasp")
    ax1.arrow(gx, gy, 0.11 * math.cos(yaw), 0.11 * math.sin(yaw), head_width=0.014, color="#E53935", lw=2.2, label="Gripper Close Axis")
    ax1.set_aspect("equal")
    ax1.set_title(f"pointcloud_surface (changro) — XY Top View\nwidth={rp['width_m']*100:.1f}cm, yaw={rp['closing_yaw_deg']:.1f}°", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Base X (m)")
    ax1.set_ylabel("Base Y (m)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="upper left")

    if cands_pc:
        zs = [c["z"] for c in cands_pc]
        ths = [c["theta"] for c in cands_pc]
        scs = [c["score"] for c in cands_pc]
        sc = ax2.scatter(ths, zs, c=scs, cmap="plasma", s=38, alpha=0.9)
        ax2.scatter([cands_pc[0]["theta"]], [cands_pc[0]["z"]], s=140, facecolors="none", edgecolors="#00E676", linewidths=2.5, label=f"Best (score={cands_pc[0]['score']:.2f})")
        fig.colorbar(sc, ax=ax2, label="Grasp Score")
    ax2.axhline(body_top, color="#FF7043", linestyle="--", lw=1.2, label=f"Body Top ({body_top:.2f}m)")
    ax2.set_title(f"pointcloud_surface — Height Slice × Angle Score\n{len(cands_pc)} cands ({rp['elapsed_ms']}ms)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Closing Angle θ (deg)")
    ax2.set_ylabel("Slice Height Z (m)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="upper right")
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
