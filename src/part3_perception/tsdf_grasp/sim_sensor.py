"""오프라인 Depth 센서: GT 점(메쉬 정점)을 원판 스플랫 Z-버퍼로 래스터화해 임의 시점 depth + mask 생성.

NBV 가 고른 '아직 캡처하지 않은 시점'을 Isaac 없이 평가할 때 사용한다.
바닥(z=0) 평면은 배경 depth 로 함께 그린다 (TSDF 빈 공간 깎기에 필요).
Isaac 라이브 루프에서는 이 클래스 대신 원격 렌더(`isaac_nbv_loop.py`)가 같은 DepthView 를 돌려준다.
"""

from __future__ import annotations

import numpy as np

from tsdf import DepthView


class PointSplatSensor:
    def __init__(self, gt_pts: np.ndarray, K: np.ndarray, W: int = 640, H: int = 480,
                 splat_radius_m: float = 0.008, noise_m: float = 0.002, seed: int = 0):
        self.pts = np.asarray(gt_pts, float)
        self.K = np.asarray(K, float).reshape(-1)
        self.W, self.H = int(W), int(H)
        self.r = float(splat_radius_m)
        self.noise = float(noise_m)
        self.rng = np.random.default_rng(seed)

    def render(self, T_base_cam: np.ndarray) -> DepthView:
        fx, fy, cx, cy = self.K[0], self.K[4], self.K[2], self.K[5]
        W, H = self.W, self.H
        Tcb = np.linalg.inv(T_base_cam)
        pc = self.pts @ Tcb[:3, :3].T + Tcb[:3, 3]
        pc = pc[pc[:, 2] > 0.05]
        z = pc[:, 2]
        u = pc[:, 0] * fx / z + cx
        v = pc[:, 1] * fy / z + cy
        r_px = fx * self.r / z
        R = int(np.ceil(min(r_px.max(), 25)))
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        depth = np.full((H, W), np.inf)
        for du in range(-R, R + 1):
            for dv in range(-R, R + 1):
                rr = np.hypot(du, dv)
                sel = r_px >= rr
                uu, vv = ui[sel] + du, vi[sel] + dv
                ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                np.minimum.at(depth, (vv[ok], uu[ok]), z[sel][ok])
        mask = np.isfinite(depth)

        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        rays = np.stack(((uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, float)), -1)
        rz = rays @ T_base_cam[2, :3]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_floor = np.where(rz < -1e-6, -T_base_cam[2, 3] / rz, 10.0)
        floor = np.clip(t_floor, 0.1, 10.0)
        depth = np.where(mask, np.minimum(depth, floor), floor)
        mask &= depth < floor - 1e-4
        if self.noise > 0:
            depth = depth + self.rng.normal(0.0, self.noise, depth.shape)
        return DepthView(depth=depth.astype(np.float32), fx=fx, fy=fy, cx=cx, cy=cy,
                         T_world_cam=np.asarray(T_base_cam, float), convention="opencv", mask=mask)
