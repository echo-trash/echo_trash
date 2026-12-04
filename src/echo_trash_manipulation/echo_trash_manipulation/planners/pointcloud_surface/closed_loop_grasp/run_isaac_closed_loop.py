"""Isaac Sim 라이브 폐루프 파지 실행 CLI (M1~M6 + Replicator Mock / YOLO seg 선택).

사용 예시:
  # 1) 현재 열린 Isaac Sim 씬에서 Replicator Mock 마스크로 저속 Dry-run (접근+COMMIT만 검증)
  python3 src/part3_perception/closed_loop_grasp/run_isaac_closed_loop.py --host 127.0.0.1 --dry-run

  # 2) 실제 물리 파지 + 관측 로그 자동 저장 (이후 오프라인 재생 튜닝 가능)
  python3 src/part3_perception/closed_loop_grasp/run_isaac_closed_loop.py --host 10.10.0.2 --record-dir logs/isaac_run_01

  # 3) YOLOv8-seg 실전 마스크 모드
  python3 src/part3_perception/closed_loop_grasp/run_isaac_closed_loop.py --host 10.10.0.2 --mask-mode yolo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PART3_DIR = Path(__file__).resolve().parents[1]
if str(_PART3_DIR) not in sys.path:
    sys.path.insert(0, str(_PART3_DIR))

from closed_loop_grasp.config import GraspSystemConfig
from closed_loop_grasp.executor import ClosedLoopGraspExecutor
from closed_loop_grasp.isaac_adapter import (
    IsaacAmrBaseController,
    IsaacArmActuator,
    IsaacObservationSource,
    IsaacRemoteSession,
    ReplicatorMaskProvider,
    YoloMaskProvider,
)
from closed_loop_grasp.kinematics import KinematicsVerifier, ReachabilityMap
from closed_loop_grasp.replay_log import AttemptLogger, ObservationRecorder


def main() -> int:
    ap = argparse.ArgumentParser(description="Run M1~M6 Closed-Loop Grasp on live Isaac Sim")
    ap.add_argument("--host", default="127.0.0.1", help="Isaac Sim host IP (local 127.0.0.1 or MSI 10.10.0.x)")
    ap.add_argument("--port", type=int, default=8226, help="Isaac Sim remote exec port")
    ap.add_argument("--arm-root", default="/World/arm_amr", help="Arm AMR root prim path")
    ap.add_argument("--bag-prim", default="/World/trash_bag", help="Target trashbag prim path (for Replicator mock mask)")
    ap.add_argument("--mask-mode", choices=("replicator", "yolo"), default="replicator")
    ap.add_argument("--yolo-weights", default=str(_PART3_DIR / "models" / "echo_trash_yolov8n_seg_v2.pt"))
    ap.add_argument("--rmap-cache", default=str(_PART3_DIR / "closed_loop_grasp" / "rmap_cache.npz"))
    ap.add_argument("--record-dir", default="", help="Optional directory to save Observation replay log + attempts.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="Verify approach + COMMIT without closing gripper")
    ap.add_argument("--setup-scene", action="store_true", help="Auto-build empty floor + Arm AMR + 20L bag scene first")
    ap.add_argument("--bag-xy", type=float, nargs=2, default=[0.75, 0.0], metavar=("X", "Y"), help="Bag XY in base_link for --setup-scene")
    ap.add_argument("--obstacle-prims", default="/World/Wall", help="장애물 prim 경로 (쉼표 구분, 없는 prim 은 무시). 빈 문자열이면 장애물 없음")
    ap.add_argument("--max-retries", type=int, default=None, help="실패 후 재시도 횟수 상한 (0 = 한 번만 시도). 기본 None = 잡힐 때까지")
    ap.add_argument("--list-top", type=int, default=0, help="첫 계획 때 파지 후보 상위 N개를 표로 출력·저장 (0 = 끔)")
    ap.add_argument("--remote-repo", default="", help="Repo path on remote Isaac Sim PC (defaults to local repo root)")
    args = ap.parse_args()

    cfg = GraspSystemConfig()
    if args.max_retries is not None:
        cfg.executor.max_retries = args.max_retries
    session = IsaacRemoteSession(host=args.host, port=args.port)
    if args.setup_scene:
        print(f"[Isaac] Building default scene on {args.host}:{args.port} (bag_xy={args.bag_xy})...")
        session.setup_default_scene(
            bag_xy=(args.bag_xy[0], args.bag_xy[1]),
            arm_root=args.arm_root,
            bag_prim=args.bag_prim,
            remote_repo_root=args.remote_repo or None,
        )
    print(f"[Isaac] Connecting to {args.host}:{args.port} (arm={args.arm_root}, bag={args.bag_prim})...")
    backend = session.attach(arm_root=args.arm_root, bag_prim=args.bag_prim)

    rmap_path = Path(args.rmap_cache)
    if rmap_path.exists():
        print(f"[M5] Loading ReachabilityMap cache: {rmap_path}")
        rmap = ReachabilityMap.load(rmap_path)
    else:
        print("[M5] Building offline ReachabilityMap from USD kinematics (1-time ~8s)...")
        rmap = ReachabilityMap.build(backend, cfg)
        rmap.save(rmap_path)
        print(f"[M5] Saved ReachabilityMap cache -> {rmap_path}")

    verifier = KinematicsVerifier(backend, cfg, rmap=rmap)

    if args.mask_mode == "yolo":
        mask_provider = YoloMaskProvider(Path(args.yolo_weights))
    else:
        mask_provider = ReplicatorMaskProvider(target_label="trash_bag")

    recorder = ObservationRecorder(Path(args.record_dir) / "obs_log") if args.record_dir else None
    logger = AttemptLogger(Path(args.record_dir) / "attempts.jsonl") if args.record_dir else None

    obstacle_prims = [p.strip() for p in args.obstacle_prims.split(",") if p.strip()]
    obs_src = IsaacObservationSource(session, mask_provider, recorder=recorder, cfg=cfg, obstacle_prims=obstacle_prims)
    if obstacle_prims:
        # 월드 모델(M1) 생성 전에 장애물 AABB 를 한 번 받아 환경 레이어에 들어가게 함 (이 관측은 기록하지 않음)
        _rec, obs_src.recorder = obs_src.recorder, None
        obs_src.get_observation()
        obs_src.recorder = _rec
        print(f"[Obstacles] {len(cfg.world.obstacle_aabbs)} box(es) in base_link: "
              + ", ".join(f"{tuple(round(v, 3) for v in lo)}~{tuple(round(v, 3) for v in hi)}" for lo, hi in cfg.world.obstacle_aabbs))
    arm = IsaacArmActuator(session, cfg)
    amr = IsaacAmrBaseController(session)

    executor = ClosedLoopGraspExecutor(cfg, obs_src, arm, amr, verifier, logger=logger)
    if args.list_top > 0:
        _install_candidate_report(executor, args.list_top, Path(args.record_dir) if args.record_dir else None)
    result = executor.run_cycle(dry_run=args.dry_run)

    if recorder is not None:
        meta_path = recorder.finalize(extra_meta={"host": args.host, "mask_mode": args.mask_mode, "dry_run": args.dry_run})
        print(f"[Log] Replay log saved -> {meta_path}")

    for ev in executor.trace:
        print(f"  [Trace] {ev['stage']:14s} | {ev['event']} | { {k: v for k, v in ev.items() if k not in ('t', 'stage', 'event')} }")
    print(f"[Result] stage={result.stage.value}, success={result.success}, failure={result.failure_type.value}, msg={result.message}")
    return 0 if result.success else 1


def _install_candidate_report(executor, top_n: int, out_dir) -> None:
    """첫 _plan_candidates 결과(M3 후보 → M4 점수 → M5 IK)를 점수순 표로 출력하고 candidates.json 으로 저장."""
    import json
    import math

    orig = executor._plan_candidates
    done = {"v": False}

    def wrapped(wm, hyp, q_cur, now_s):
        verified, feasible = orig(wm, hyp, q_cur, now_s)
        if not done["v"]:
            done["v"] = True
            rows = []
            for s in sorted(verified, key=lambda s: (s.ik_feasible is True, s.hard_reject_reason is None, s.total_score), reverse=True):
                g = s.grasp
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(g.approach_dir[2])))))   # 0° = 수직 하강
                rows.append({
                    "id": g.grasp_id, "type": g.grasp_type.value, "score": round(float(s.total_score), 3),
                    "tcp_xyz_m": [round(float(v), 3) for v in g.tcp_grasp_base],
                    "close_theta_deg": round(math.degrees(g.closing_theta_rad), 1), "approach_tilt_deg": round(tilt, 1),
                    "open_w_m": round(float(g.pre_open_width_m), 3), "entry_frac": round(float(g.entry_depth_frac), 2),
                    "ik": s.ik_feasible, "manip": round(float(s.manipulability), 3),
                    "reject": s.hard_reject_reason or s.kinematics_reject_reason,
                    "wall_clear_m": s.score_breakdown.get("wall_clear_m"), "wall_pen": s.score_breakdown.get("wall_proximity_pen"),
                    "overlap": s.score_breakdown.get("view_overlap"), "backoff_m": s.score_breakdown.get("wall_backoff_m"),
                })
            from collections import Counter
            rej = Counter(r["reject"] for r in rows)
            print(f"\n[Candidates] 총 {len(rows)}개, IK 통과 {len(feasible)}개, 탈락 사유: {dict(rej)}")
            if hyp is not None:
                import numpy as _np
                print(f"[Hypothesis] 중심 xy {_np.round(hyp.center_xy, 3).tolist()} 높이 {hyp.height_m:.3f} m, 폭 하한/상한(최소 θ) {float(_np.min(hyp.width_lo_m)):.3f}/{float(_np.min(hyp.width_hi_m)):.3f} m, 관측비율 {hyp.observed_ratio:.2f}")
            print(f"{'#':>2} {'id':>4} {'type':8} {'score':>6} {'TCP x,y,z (m)':>22} {'닫힘θ°':>6} {'기울기°':>6} {'개구m':>6} {'IK':>5} {'벽이격':>6} {'벽벌점':>6} {'겹침':>5} {'물림m':>5}  사유")
            for i, r in enumerate(rows[:top_n]):
                x, y, z = r["tcp_xyz_m"]
                print(f"{i+1:>2} {r['id']:>4} {r['type']:8} {r['score']:>6.2f} {x:>7.3f},{y:>6.3f},{z:>6.3f} {r['close_theta_deg']:>6.1f} {r['approach_tilt_deg']:>6.1f} {r['open_w_m']:>6.3f} {str(r['ik']):>5} {r['wall_clear_m'] if r['wall_clear_m'] is not None else '-':>6} {r['wall_pen'] if r['wall_pen'] is not None else '-':>6} {r['overlap'] if r['overlap'] is not None else '-':>5} {r['backoff_m'] if r['backoff_m'] is not None else '-':>5}  {r['reject'] or '-'}")
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "candidates.json").write_text(json.dumps({"reject_counts": {str(k): v for k, v in rej.items()}, "candidates": rows}, ensure_ascii=False, indent=1))
        return verified, feasible

    executor._plan_candidates = wrapped


if __name__ == "__main__":
    raise SystemExit(main())
