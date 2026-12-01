"""3단계 DoD 검증: M3 후보 생성기 + M4 평가기 단위 테스트 및 평가 속도 리포트."""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from closed_loop_grasp.candidate_gen import GraspCandidateGenerator, make_housing_pose
from closed_loop_grasp.config import GraspSystemConfig
from closed_loop_grasp.evaluator import GraspEvaluator
from closed_loop_grasp.hypothesis import ObjectHypothesisEstimator
from closed_loop_grasp.replay_log import render_synthetic_ellipsoid_observation
from closed_loop_grasp.types import Grasp, GraspTolerance, GraspType
from closed_loop_grasp.world_model import WorldModelBuilder


def _build_scene(cfg: GraspSystemConfig, radii: tuple[float, float, float]):
    bag_c = np.array([0.74, 0.0, radii[2]], dtype=float)
    wm = WorldModelBuilder(cfg)
    est = ObjectHypothesisEstimator(cfg)
    cams = [
        np.array([0.10, 0.00, 0.50], dtype=float),
        np.array([0.30, 0.28, 0.58], dtype=float),
        np.array([0.35, -0.25, 0.62], dtype=float),
    ]
    snap = None
    hyp = None
    for i, cp in enumerate(cams):
        obs = render_synthetic_ellipsoid_observation(bag_c, radii, cp, float(i) * 0.5)
        snap = wm.update(obs)
        hyp = est.estimate(snap)
    assert snap is not None and hyp is not None
    return snap, hyp


def run_step3_dod() -> None:
    cfg = GraspSystemConfig()
    gen = GraspCandidateGenerator(cfg)
    ev = GraspEvaluator(cfg)

    # 1) 일반 20L 봉투: 감싸기 + 꼬집기 모두 생성되고, 상위 통과 후보는 감싸기(ENVELOPE) 우선
    snap_norm, hyp_norm = _build_scene(cfg, (0.10, 0.095, 0.14))
    cands_norm = gen.generate(hyp_norm, snap_norm)
    n_env = sum(1 for c in cands_norm if c.grasp_type == GraspType.ENVELOPE)
    n_pinch = sum(1 for c in cands_norm if c.grasp_type == GraspType.PINCH)
    assert n_env > 0 and n_pinch > 0, f"Expected both envelope and pinch, got env={n_env}, pinch={n_pinch}"

    t0 = time.perf_counter()
    scored_norm = ev.evaluate_batch(cands_norm, snap_norm, hyp_norm)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    passed = [s for s in scored_norm if s.hard_reject_reason is None]
    assert len(passed) > 0, f"No candidates passed! Reasons: {Counter(s.hard_reject_reason for s in scored_norm)}"
    assert passed[0].grasp.grasp_type == GraspType.ENVELOPE, "Envelope should outrank pinch on normal bag"
    assert len(passed[0].score_breakdown) >= 6, "Explainable score breakdown missing"

    # 2) 개구(0.33m)보다 넓은 초대형 물체: 감싸기 0개, 꼬집기만 남아야 함 (M3 DoD)
    snap_wide, hyp_wide = _build_scene(cfg, (0.21, 0.20, 0.15))
    cands_wide = gen.generate(hyp_wide, snap_wide)
    n_env_wide = sum(1 for c in cands_wide if c.grasp_type == GraspType.ENVELOPE)
    n_pinch_wide = sum(1 for c in cands_wide if c.grasp_type == GraspType.PINCH)
    assert n_env_wide == 0 and n_pinch_wide > 0, f"Wide object should have 0 envelope & >0 pinch, got {n_env_wide}, {n_pinch_wide}"

    # 3) M4 단위 테스트: 의도적 탈락 사유 3종 검증 (바닥 충돌 / 개구 초과 / 허공 파지)
    tcp_in_h = np.array(cfg.gripper.tcp_in_housing, dtype=float)
    tol = GraspTolerance(0.1, 0.1, 0.01)

    def _custom_grasp(tcp: np.ndarray, gtype: GraspType = GraspType.ENVELOPE) -> Grasp:
        ax = np.array([0.0, 0.0, -1.0])
        T_g = make_housing_pose(tcp, ax, np.array([0.0, 1.0, 0.0]), tcp_in_h)
        assert T_g is not None
        T_pre = T_g.copy()
        T_pre[:3, 3] -= ax * 0.15
        return Grasp(
            grasp_id=999,
            grasp_type=gtype,
            T_grasp_base=T_g,
            T_pre_base=T_pre,
            tcp_grasp_base=tcp,
            approach_dir=ax,
            closing_axis=np.array([0.0, 1.0, 0.0]),
            closing_theta_rad=np.pi / 2,
            pre_open_width_m=0.28,
            pre_slide_m=0.03,
            entry_depth_frac=0.4,
            tolerance=tol,
            symmetry_group_id=999,
        )

    rng = np.random.default_rng(0)
    # (a) 바닥에 박히는 후보 (봉투와 겹치지 않는 옆 바닥에서 바닥 관통만 단독 검증)
    g_floor = _custom_grasp(np.array([0.74, 0.35, 0.01]))
    s_floor = ev.evaluate_one(g_floor, snap_norm, hyp_norm, rng)
    assert s_floor.hard_reject_reason is not None and "floor_collision" in s_floor.hard_reject_reason, s_floor.hard_reject_reason

    # (b) 개구보다 넓은 물체에 감싸기 시도
    g_wide = _custom_grasp(np.array([0.74, 0.0, 0.14]))
    s_wide = ev.evaluate_one(g_wide, snap_wide, hyp_wide, rng)
    assert s_wide.hard_reject_reason == "width_exceeds_open", s_wide.hard_reject_reason

    # (c) 허공을 집는 후보 (물체에서 멀리 떨어진 빈 공간)
    g_empty = _custom_grasp(np.array([0.74, 0.55, 0.25]))
    s_empty = ev.evaluate_one(g_empty, snap_norm, hyp_norm, rng)
    assert s_empty.hard_reject_reason == "empty_grasp_volume", s_empty.hard_reject_reason

    reasons = Counter(s.hard_reject_reason for s in scored_norm)
    print("[Step 3 DoD PASS] M3 CandidateGen & M4 Evaluator")
    print(f"  - Normal bag cands : total={len(cands_norm)} (env={n_env}, pinch={n_pinch}), passed={len(passed)}")
    print(f"  - Wide bag cands   : env={n_env_wide} (0 expected), pinch={n_pinch_wide} (>0 expected)")
    print(f"  - Eval latency     : {dt_ms:.1f} ms for {len(cands_norm)} candidates ({dt_ms/max(1,len(cands_norm)):.2f} ms/cand)")
    print(f"  - Best grasp       : type={passed[0].grasp.grasp_type.value}, score={passed[0].total_score:.3f}, breakdown={passed[0].score_breakdown}")
    print(f"  - Reject reasons   : {dict(reasons)}")
    print(f"  - Unit test rejects: floor='{s_floor.hard_reject_reason}', wide='{s_wide.hard_reject_reason}', empty='{s_empty.hard_reject_reason}'")


if __name__ == "__main__":
    run_step3_dod()
