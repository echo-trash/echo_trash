"""2단계 DoD 검증: M2 물체 가설 추정기 (접근 중 폭 구간·공분산 수렴 + GT 폭 포함률 리포트)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from closed_loop_grasp.config import GraspSystemConfig
from closed_loop_grasp.hypothesis import ObjectHypothesisEstimator
from closed_loop_grasp.replay_log import render_synthetic_ellipsoid_observation
from closed_loop_grasp.world_model import WorldModelBuilder


def _gt_ellipsoid_width(radii_xy: tuple[float, float], yaw_rad: float, theta_rad: float) -> float:
    """회전된 타원체의 방향 theta에서의 정확한 지름(폭)."""
    rel = theta_rad - yaw_rad
    rx, ry = radii_xy
    return 2.0 * float(np.sqrt((rx * np.cos(rel)) ** 2 + (ry * np.sin(rel)) ** 2))


def run_step2_dod() -> None:
    cfg = GraspSystemConfig()

    # 케이스 1: 20L 서 있는 봉투 (접근 + 다중 시점 수렴 검증)
    bag_center = np.array([0.72, 0.0, 0.14], dtype=float)
    bag_radii = (0.11, 0.095, 0.14)
    bag_yaw = 0.25

    approach_cams = [
        np.array([-0.10, 0.00, 0.45], dtype=float),  # 원거리 정면
        np.array([0.15, 0.28, 0.52], dtype=float),   # 좌측 사선 접근
        np.array([0.35, -0.26, 0.58], dtype=float),  # 우측 사선 접근
        np.array([0.52, 0.05, 0.68], dtype=float),   # 근접 고각
    ]

    wm = WorldModelBuilder(cfg)
    est = ObjectHypothesisEstimator(cfg)

    interval_widths = []
    cov_traces = []
    inclusion_rates = []

    for i, cpos in enumerate(approach_cams):
        obs = render_synthetic_ellipsoid_observation(
            center_base=bag_center,
            radii_xyz=bag_radii,
            cam_pos_base=cpos,
            timestamp_s=float(i) * 0.5,
            yaw_rad=bag_yaw,
        )
        snap = wm.update(obs)
        hyp = est.estimate(snap)
        assert hyp is not None

        mean_int = float(np.mean(hyp.width_hi_m - hyp.width_lo_m))
        cov_tr = float(np.trace(hyp.center_cov_xy))
        gt_widths = np.array([_gt_ellipsoid_width(bag_radii[:2], bag_yaw, th) for th in hyp.thetas_rad])
        # 복셀 해상도(0.025m) 1칸 내 포함 여부 체크
        in_interval = (hyp.width_lo_m - cfg.world.voxel_size_m <= gt_widths) & (gt_widths <= hyp.width_hi_m)
        inc_rate = float(np.mean(in_interval))

        interval_widths.append(mean_int)
        cov_traces.append(cov_tr)
        inclusion_rates.append(inc_rate)

    # DoD 검증:
    # 1) 접근하면서 폭 구간 폭과 중심 공분산 trace가 감소
    assert interval_widths[-1] < interval_widths[0], f"Interval did not shrink: {interval_widths}"
    assert cov_traces[-1] < cov_traces[0], f"Covariance trace did not shrink: {cov_traces}"
    # 2) 최종 GT 폭 포함률 >= 85%
    assert inclusion_rates[-1] >= 0.85, f"GT width inclusion too low: {inclusion_rates[-1]:.2%}"

    print("[Step 2 DoD PASS] M2 ObjectHypothesis Estimator")
    print("  - Interval width (w_hi - w_lo) convergence (cm):", [round(x * 100, 2) for x in interval_widths])
    print("  - Center cov trace convergence (cm^2)          :", [round(x * 1e4, 2) for x in cov_traces])
    print(f"  - GT width inclusion rate (w_lo <= gt <= w_hi) : {inclusion_rates[-1] * 100:.1f}% (all steps: {[round(r*100,1) for r in inclusion_rates]})")
    print(f"  - Height est={hyp.height_m:.3f} m (GT={2*bag_radii[2]:.3f} m), center_err={np.linalg.norm(hyp.center_xy - bag_center[:2])*100:.2f} cm")


if __name__ == "__main__":
    run_step2_dod()
