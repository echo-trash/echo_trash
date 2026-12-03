"""4단계 DoD 검증: M5 운동학 검증 (기존 PCA 단일 기준 대비 IK 통과율 비교 + AMR 가상 베이스 재배치 개선)."""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from closed_loop_grasp.candidate_gen import GraspCandidateGenerator
from closed_loop_grasp.config import GraspSystemConfig
from closed_loop_grasp.evaluator import GraspEvaluator
from closed_loop_grasp.hypothesis import ObjectHypothesisEstimator
from closed_loop_grasp.kinematics import KinematicsVerifier, M0609AnalyticBackend, ReachabilityMap
from closed_loop_grasp.replay_log import render_synthetic_ellipsoid_observation
from closed_loop_grasp.world_model import WorldModelBuilder


def _run_pipeline_at_bag_pos(cfg: GraspSystemConfig, verifier: KinematicsVerifier, bag_xy: tuple[float, float]):
    bag_c = np.array([bag_xy[0], bag_xy[1], 0.14], dtype=float)
    wm = WorldModelBuilder(cfg)
    est = ObjectHypothesisEstimator(cfg)
    for i, off in enumerate(((-0.55, 0.0, 0.50), (-0.35, 0.25, 0.58), (-0.30, -0.22, 0.62))):
        obs = render_synthetic_ellipsoid_observation(bag_c, (0.10, 0.095, 0.14), bag_c + np.array(off), float(i) * 0.5)
        snap = wm.update(obs)
        hyp = est.estimate(snap)
    assert snap is not None and hyp is not None

    gen = GraspCandidateGenerator(cfg)
    ev = GraspEvaluator(cfg)
    cands = gen.generate(hyp, snap)
    scored = ev.evaluate_batch(cands, snap, hyp, reachability_score_fn=verifier.reachability_score)
    q_cur = np.radians([0.0, 35.0, 95.0, 0.0, 50.0, 0.0])
    verified = verifier.verify_batch(scored, q_cur)
    return snap, hyp, scored, verified


def run_step4_dod() -> None:
    cfg = GraspSystemConfig()
    backend = M0609AnalyticBackend(cfg)

    t0 = time.perf_counter()
    rmap = ReachabilityMap.build(backend, cfg)
    rmap_ms = (time.perf_counter() - t0) * 1000.0
    reachable_cells = int(np.sum(rmap.scores > 0.0))
    assert reachable_cells > 50, f"Reachability map too sparse: {reachable_cells}"

    verifier = KinematicsVerifier(backend, cfg, rmap=rmap)

    # 1) 정상 스윗스팟 위치 (x=0.72m): 다중 후보 + 허용 오차 IK 통과율 확인
    _, hyp_ok, scored_ok, ver_ok = _run_pipeline_at_bag_pos(cfg, verifier, (0.72, 0.05))
    feasible_ok = [s for s in ver_ok if s.ik_feasible]
    assert len(feasible_ok) >= 2, f"Expected >=2 IK feasible candidates at sweet spot, got {len(feasible_ok)}"

    # 기존 단일 고정 자세(허용 오차 0, 대칭 쌍 미사용) 시뮬레이션과 비교
    single_pose_pass = 0
    for s in ver_ok[:1]:
        _, ok_raw, _ = backend.ik(s.grasp.T_grasp_base, np.radians([0.0, 45.0, 90.0, 0.0, 45.0, 0.0]), iters=40)
        single_pose_pass = int(ok_raw)

    # 2) 너무 먼 위치 (x=1.25m, M0609 리치 초과): IK 불가 -> AMR 가상 베이스 재배치(BASE_ALIGN) 제안 검증
    _, hyp_far, scored_far, ver_far = _run_pipeline_at_bag_pos(cfg, verifier, (1.25, 0.15))
    feasible_far = [s for s in ver_far if s.ik_feasible]
    align_req = verifier.suggest_base_alignment(ver_far, hyp_far.center_xy)
    assert align_req is not None, "Expected BASE_ALIGN request for out-of-reach bag"
    assert align_req.delta_base_xy[0] > 0.25, f"Expected forward shift >0.25m, got {align_req.delta_base_xy}"

    # 가상 베이스 이동 후 실제 재평가 시 IK 통과 수 증가 확인
    dx, dy = align_req.delta_base_xy
    new_bag_xy = (1.25 - dx, 0.15 - dy)
    _, _, _, ver_after = _run_pipeline_at_bag_pos(cfg, verifier, new_bag_xy)
    feasible_after = [s for s in ver_after if s.ik_feasible]
    assert len(feasible_after) > len(feasible_far), f"BASE_ALIGN did not improve IK count: {len(feasible_far)} -> {len(feasible_after)}"

    rej_m4 = Counter(s.hard_reject_reason for s in scored_ok)
    print("[Step 4 DoD PASS] M5 Kinematics & Reachability Map")
    print(f"  - Reachability map   : {reachable_cells}/{rmap.scores.size} cells reachable (built in {rmap_ms:.0f} ms)")
    print(f"  - Sweet spot (0.72m) : IK feasible={len(feasible_ok)}/{len(ver_ok)} (best manip={feasible_ok[0].manipulability:.4f}, single-pose baseline={single_pose_pass})")
    print(f"  - Body/M4 rejects    : {dict(rej_m4)}")
    print(f"  - Out-of-reach(1.25m): before BASE_ALIGN IK={len(feasible_far)} -> req={align_req.delta_base_xy}, yaw={np.degrees(align_req.delta_yaw_rad):.1f}deg -> after IK={len(feasible_after)}")


if __name__ == "__main__":
    run_step4_dod()
