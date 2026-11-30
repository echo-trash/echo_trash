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
    ap.add_argument("--remote-repo", default="", help="Repo path on remote Isaac Sim PC (defaults to local repo root)")
    args = ap.parse_args()

    cfg = GraspSystemConfig()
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

    obs_src = IsaacObservationSource(session, mask_provider, recorder=recorder)
    arm = IsaacArmActuator(session, cfg)
    amr = IsaacAmrBaseController(session)

    executor = ClosedLoopGraspExecutor(cfg, obs_src, arm, amr, verifier, logger=logger)
    result = executor.run_cycle(dry_run=args.dry_run)

    if recorder is not None:
        meta_path = recorder.finalize(extra_meta={"host": args.host, "mask_mode": args.mask_mode, "dry_run": args.dry_run})
        print(f"[Log] Replay log saved -> {meta_path}")

    for ev in executor.trace:
        print(f"  [Trace] {ev['stage']:14s} | {ev['event']} | { {k: v for k, v in ev.items() if k not in ('t', 'stage', 'event')} }")
    print(f"[Result] stage={result.stage.value}, success={result.success}, failure={result.failure_type.value}, msg={result.message}")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
