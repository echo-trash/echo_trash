#!/usr/bin/env python3
"""Isaac Sim 없이 회귀 테스트 파이프라인을 점검하기 위한 합성 샘플 생성기.

각 에셋을 타원체(AssetSpec.synth_radii)로 근사하고, 시나리오의 자세/시점 그대로
Z-버퍼 래스터화로 Depth + Mask 를 만들어 Isaac 캡처와 동일한 .npz 형식으로 저장합니다.
수치 자체는 실제 봉투와 다르므로 평가기/지표 동작 확인용으로만 씁니다.

사용 예시:
  python3 src/part3_perception/regression/make_synthetic_suite.py --suite default
  python3 src/part3_perception/regression/eval_partial_regression.py captures/regression/synthetic_default
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from scenarios import SUITES, lookat_T_base_cam_optical, sample_name, view_eye_position  # noqa: E402


def ellipsoid_surface(radii: np.ndarray, n_u: int = 160, n_v: int = 100) -> np.ndarray:
    u = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
    v = np.linspace(0.0, np.pi, n_v)
    uu, vv = np.meshgrid(u, v)
    return np.stack(
        (radii[0] * np.sin(vv) * np.cos(uu), radii[1] * np.sin(vv) * np.sin(uu), radii[2] * np.cos(vv)), axis=-1
    ).reshape(-1, 3)


def render_depth_mask(pts_base: np.ndarray, K: np.ndarray, W: int, H: int, T_base_cam: np.ndarray):
    """점군 Z-버퍼 래스터화 (가장 가까운 면만 남김) + 바닥(z=0) 평면 깊이."""
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    T_cam_base = np.linalg.inv(T_base_cam)
    pc = pts_base @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
    pc = pc[pc[:, 2] > 0.1]
    u = np.round(pc[:, 0] * fx / pc[:, 2] + cx).astype(int)
    v = np.round(pc[:, 1] * fy / pc[:, 2] + cy).astype(int)
    ok = (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
    u, v, z = u[ok], v[ok], pc[ok, 2]

    depth = np.full((H, W), np.inf)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            np.minimum.at(depth, (v + dv, u + du), z)
    mask = np.isfinite(depth)

    # 바닥 평면 깊이 (마스크 밖 배경)
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    rays_cam = np.stack(((uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, dtype=float)), axis=-1)
    rays_base_z = rays_cam @ T_base_cam[2, :3]
    cam_z = T_base_cam[2, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(rays_base_z < -1e-6, -cam_z / rays_base_z, 10.0)
    floor_depth = np.clip(t_floor, 0.1, 10.0)
    depth = np.where(mask, np.minimum(depth, floor_depth), floor_depth)
    return depth.astype(np.float32), mask


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="default", choices=sorted(SUITES))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--noise-m", type=float, default=0.002, help="깊이 가우시안 노이즈 표준편차 (m)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    suite = SUITES[args.suite]()
    out = args.out or REPO_ROOT / "captures" / "regression" / f"synthetic_{suite.name}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    W, H = suite.image_wh
    f = W * 18.0 / 20.955
    K = np.array([f, 0, W / 2.0, 0, f, H / 2.0, 0, 0, 1], dtype=np.float64)

    names = []
    for asset in suite.assets:
        local = ellipsoid_surface(np.asarray(asset.synth_radii, float))
        for pose in suite.poses:
            R = Rotation.from_euler("xyz", pose.rot_deg, degrees=True).as_matrix()
            pts = local @ R.T
            bmin, bmax = pts.min(0), pts.max(0)
            c = (bmin + bmax) / 2
            pts = pts + np.array([suite.bag_xy[0] - c[0], suite.bag_xy[1] - c[1], -bmin[2]])
            bmin, bmax = pts.min(0), pts.max(0)
            center = (bmin + bmax) / 2
            for view in suite.views:
                eye = view_eye_position(center, view)
                T = lookat_T_base_cam_optical(eye, center)
                depth, mask = render_depth_mask(pts, K, W, H, T)
                depth = depth + rng.normal(0.0, args.noise_m, depth.shape).astype(np.float32)
                name = sample_name(asset.name, pose.name, view.name)
                meta = {"asset": asset.name, "pose": pose.name, "view": view.name, "synthetic": True,
                        "eye": eye.tolist(), "center": center.tolist(), "bbox_min": bmin.tolist(), "bbox_max": bmax.tolist()}
                np.savez_compressed(
                    out / f"{name}.npz",
                    rgb=np.repeat((mask * 200).astype(np.uint8)[..., None], 3, axis=2),
                    depth_m=depth, mask=mask, K=K, width=np.int32(W), height=np.int32(H),
                    T_base_cam=T, gt_pts_base=pts.astype(np.float32), meta_json=np.array(json.dumps(meta)),
                )
                names.append(name)
                print(f"{name}: mask_px={int(mask.sum())}")

    (out / "manifest.json").write_text(json.dumps({
        "suite": suite.to_dict(), "samples": names, "source": {"synthetic": True, "noise_m": args.noise_m},
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {len(names)} samples -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
