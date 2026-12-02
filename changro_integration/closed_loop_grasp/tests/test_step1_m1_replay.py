"""1단계 DoD 검증: 로그 기록/재생 + M1 월드 모델 (3시점 융합 겹침 오차, free/unknown 구분, 바닥 RANSAC)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from closed_loop_grasp.config import GraspSystemConfig
from closed_loop_grasp.replay_log import (
    ObservationRecorder,
    ReplayObservationSource,
    render_synthetic_ellipsoid_observation,
)
from closed_loop_grasp.types import VoxelState
from closed_loop_grasp.world_model import WorldModelBuilder


def run_step1_dod() -> None:
    cfg = GraspSystemConfig()
    # 20L 서 있는 봉투 합성 (중심 x=0.72, y=0.0, z=0.14, 반지름 0.11x0.10x0.14m)
    bag_center = np.array([0.72, 0.0, 0.14], dtype=float)
    bag_radii = (0.11, 0.10, 0.14)

    # 서로 다른 3개 시점 (원거리 정면, 좌측 사선, 근접 고각)
    cam_poses = [
        np.array([0.10, 0.00, 0.50], dtype=float),
        np.array([0.25, 0.35, 0.55], dtype=float),
        np.array([0.45, -0.25, 0.65], dtype=float),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        log_dir = Path(tmp) / "demo_log"
        rec = ObservationRecorder(log_dir)

        wm_live = WorldModelBuilder(cfg)
        for i, cpos in enumerate(cam_poses):
            obs = render_synthetic_ellipsoid_observation(
                center_base=bag_center,
                radii_xyz=bag_radii,
                cam_pos_base=cpos,
                timestamp_s=float(i) * 0.5,
            )
            rec.record(obs)
            snap_live = wm_live.update(obs)
        rec.finalize(extra_meta={"bag_center": bag_center.tolist()})

        # 로그 재생으로 M1 결과 100% 재현 확인
        replay = ReplayObservationSource(log_dir)
        wm_replay = WorldModelBuilder(cfg)
        snap_replay = None
        while True:
            obs = replay.get_observation()
            if obs is None:
                break
            snap_replay = wm_replay.update(obs)

        assert snap_replay is not None
        assert snap_replay.num_frames_fused == 3, f"Expected 3 fused frames, got {snap_replay.num_frames_fused}"
        assert np.array_equal(snap_live.obj_state, snap_replay.obj_state), "Replay obj_state mismatch!"
        assert np.allclose(snap_live.floor_plane.normal, snap_replay.floor_plane.normal, atol=1e-6)
        assert abs(snap_live.floor_plane.d - snap_replay.floor_plane.d) < 1e-6

        n_unknown = int(np.sum(snap_replay.obj_state == VoxelState.UNKNOWN))
        n_free = int(np.sum(snap_replay.obj_state == VoxelState.FREE))
        n_occ = int(np.sum(snap_replay.obj_state == VoxelState.OCCUPIED_OBJ))
        n_env = int(np.sum(snap_replay.env_state == VoxelState.OCCUPIED_ENV))

        assert n_unknown > 0 and n_free > 0 and n_occ > 20, (n_unknown, n_free, n_occ)
        assert snap_replay.mean_overlap_err_m < 0.03, f"Overlap error too high: {snap_replay.mean_overlap_err_m}"
        assert abs(snap_replay.floor_plane.d) < 0.015, f"Floor plane d error: {snap_replay.floor_plane.d}"

        print("[Step 1 DoD PASS] M1 WorldModel & Replay Log")
        print(f"  - Replay determinism : 100% EXACT MATCH ({snap_replay.num_frames_fused} frames)")
        print(f"  - Voxel breakdown    : UNKNOWN={n_unknown}, FREE={n_free}, OCCUPIED_OBJ={n_occ}, ENV={n_env}")
        print(f"  - Multi-view overlap : mean={snap_replay.mean_overlap_err_m * 100:.2f} cm (< 3.0 cm)")
        print(f"  - Floor RANSAC       : normal={np.round(snap_replay.floor_plane.normal, 4)}, d={snap_replay.floor_plane.d:.4f} m")


if __name__ == "__main__":
    run_step1_dod()
