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

    (out_dir / "grasp_planners_unit_report.json").write_text(
        json.dumps({"n_points": int(len(pts)), "results": results}, ensure_ascii=False, indent=2),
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
    (out_dir / "grasp_planners_unit_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    assert all(r["ok"] for r in results), "One or more grasp planners failed!"
    print(f"[PASS] All {len(results)} grasp planners verified -> {out_dir / 'grasp_planners_unit_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
