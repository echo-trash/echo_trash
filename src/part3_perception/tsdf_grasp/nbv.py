"""파지 중심(grasp-aware) Next-Best-View 선택.

각 후보 카메라 포즈에서 저해상도 광선을 쏴서 '이 시점에서 찍으면 아직 모르는 봉투 칸(unknown ∩ hull)을
얼마나 볼 수 있는가'를 계산한다 (Isler et al. 2016 의 occlusion-aware volumetric information 방식).

- 광선은 관측된 점유 칸(이미 본 표면)에 닿으면 멈춘다.
- unknown hull 칸을 지날 때마다 실제 표면일 확률(p_occ)만큼 가시도(visibility)가 줄어든다.
- 상위 파지 후보의 '관측 안 된 접점' 주변 칸은 가중치를 크게 준다 → 파지에 필요한 뒷면을 먼저 본다.
- 효용 = 정보 이득 × exp(-이동 각도 / 기준각) (팔을 크게 휘두르는 시점은 감점).

후보 시점은 봉투 중심 기준 (거리, 내림각, 방위각) 격자 중 팔 도달 범위 안에 있는 것만 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from scipy.ndimage import binary_dilation

from tsdf import TSDFVolume

# M0609 어깨(스탠드 상단) 기준 손목 카메라 도달 근사 (test_corridor_scan_approach_pick.py 와 같은 기준)
SHOULDER_BASE = np.array([0.0, 0.0, 0.670])
CAM_REACH_MAX_M = 1.05
CAM_Z_RANGE_M = (0.20, 1.45)


@dataclass
class ViewCandidate:
    name: str
    T_base_cam: np.ndarray          # opencv optical frame → base_link
    range_m: float = 0.0
    elev_deg: float = 0.0
    azim_deg: float = 0.0


@dataclass
class NBVParams:
    ray_stride_px: int = 16
    p_occ_unknown: float = 0.12     # unknown hull 칸 하나가 실제 표면일 확률 (hull 은 과대 근사이므로 낮게)
    roi_weight: float = 5.0         # 불확실한 접점 주변 칸 가중치
    roi_radius_m: float = 0.04
    roi_top_grasps: int = 3
    move_scale_rad: float = 1.5
    min_new_view_deg: float = 12.0  # 이미 찍은 시점과 이보다 가까우면 후보 제외


def lookat_T(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """camera_optical_frame(x 오른쪽, y 아래, z 전방) → base_link (regression/scenarios.py 와 동일)."""
    fwd = np.asarray(target, float) - np.asarray(eye, float)
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(fwd @ up)) > 0.98:
        up = np.array([1.0, 0.0, 0.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, fwd, eye
    return T


def generate_candidates(center: np.ndarray,
                        ranges: Sequence[float] = (0.60, 0.80),
                        elevs_deg: Sequence[float] = (20, 40, 60, 80),
                        azims_deg: Sequence[float] = (-75, -45, -20, 0, 20, 45, 75),
                        reach_check: bool = True) -> List[ViewCandidate]:
    """봉투 중심 기준 시점 격자. 방위각 0° = 로봇(-X) 쪽에서 바라봄."""
    out = []
    for r in ranges:
        for el in elevs_deg:
            for az in azims_deg:
                e, a = np.radians(el), np.radians(az)
                eye = center + np.array([-r * np.cos(e) * np.cos(a), -r * np.cos(e) * np.sin(a), r * np.sin(e)])
                if reach_check:
                    if np.linalg.norm(eye - SHOULDER_BASE) > CAM_REACH_MAX_M:
                        continue
                    if not (CAM_Z_RANGE_M[0] <= eye[2] <= CAM_Z_RANGE_M[1]):
                        continue
                out.append(ViewCandidate(f"r{r:.2f}_e{el:.0f}_a{az:+.0f}", lookat_T(eye, center), r, el, az))
    return out


def _roi_weights(vol: TSDFVolume, grasps, prm: NBVParams) -> np.ndarray:
    """unknown hull 칸 가중치 볼륨: 기본 1, 상위 파지의 관측 안 된 접점 주변은 roi_weight."""
    unk_hull = vol.unknown_mask() & vol.hull_mask()
    w = unk_hull.astype(np.float32)
    if grasps:
        roi = np.zeros(len(w), bool)
        for g in grasps[: prm.roi_top_grasps]:
            for c in g.contacts:
                d = np.linalg.norm(vol.centers - c, axis=1)
                roi |= d <= prm.roi_radius_m
        w[roi & unk_hull] = prm.roi_weight
    return w


def view_gain(vol: TSDFVolume, T_base_cam: np.ndarray, K: np.ndarray, W: int, H: int,
              roi_w: np.ndarray, prm: NBVParams) -> float:
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    us = np.arange(prm.ray_stride_px // 2, W, prm.ray_stride_px)
    vs = np.arange(prm.ray_stride_px // 2, H, prm.ray_stride_px)
    U, V = np.meshgrid(us, vs)
    d_cam = np.stack([(U - cx) / fx, (V - cy) / fy, np.ones_like(U, float)], -1).reshape(-1, 3)
    d = d_cam @ T_base_cam[:3, :3].T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = T_base_cam[:3, 3]
    # 광선-볼륨 AABB 교차 구간
    lo, hi = vol.origin, vol.origin + vol.dims * vol.voxel
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / d
        t2 = (hi - o) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmax > np.maximum(tmin, 0.0))
    if not hit.any():
        return 0.0
    d, tmin, tmax = d[hit], np.maximum(tmin[hit], 0.0), tmax[hit]
    n_steps = int(np.ceil(float((tmax - tmin).max()) / vol.voxel)) + 1
    t = tmin[:, None] + np.arange(n_steps)[None, :] * vol.voxel
    inside = t <= tmax[:, None]
    P = o + t[..., None] * d[:, None, :]
    flat = vol.index_of(P.reshape(-1, 3)).reshape(t.shape)
    flat[~inside] = -1
    ok = flat >= 0
    fi = np.where(ok, flat, 0)
    obs_occ = ok & (vol.weight[fi] > 0) & (vol.tsdf[fi] < 0.0)
    g = np.where(ok, roi_w[fi], 0.0)
    is_unk = g > 0
    # 첫 관측 점유 칸 이후는 가려짐
    blocked = np.cumsum(obs_occ, axis=1) > 0
    k_unk = np.cumsum(is_unk, axis=1) - is_unk        # 이 칸 이전까지 지난 unknown hull 칸 수
    vis = (1.0 - prm.p_occ_unknown) ** k_unk
    return float((g * vis * ~blocked).sum())


def _view_dir(T: np.ndarray, center: np.ndarray) -> np.ndarray:
    v = center - T[:3, 3]
    return v / max(np.linalg.norm(v), 1e-9)


def select_next_best_view(vol: TSDFVolume, candidates: List[ViewCandidate], K: np.ndarray, W: int, H: int,
                          grasps=None, current_T: Optional[np.ndarray] = None,
                          taken_T: Sequence[np.ndarray] = (), params: Optional[NBVParams] = None):
    """반환: (best ViewCandidate 또는 None, [(name, gain, utility), ...] 효용 내림차순)."""
    prm = params or NBVParams()
    roi_w = _roi_weights(vol, grasps or [], prm)
    occ = vol.object_mask()
    center = vol.centers[occ].mean(0) if occ.any() else vol.origin + 0.5 * vol.dims * vol.voxel
    cos_min = np.cos(np.radians(prm.min_new_view_deg))
    taken_dirs = [_view_dir(T, center) for T in taken_T]
    cur_dir = _view_dir(current_T, center) if current_T is not None else None

    scored = []
    for c in candidates:
        vd = _view_dir(c.T_base_cam, center)
        if any(float(vd @ td) > cos_min for td in taken_dirs):
            continue
        gain = view_gain(vol, c.T_base_cam, K, W, H, roi_w, prm)
        move = float(np.arccos(np.clip(vd @ cur_dir, -1, 1))) if cur_dir is not None else 0.0
        util = gain * np.exp(-move / prm.move_scale_rad)
        scored.append((c, gain, util))
    scored.sort(key=lambda x: x[2], reverse=True)
    best = scored[0][0] if scored and scored[0][2] > 0 else None
    return best, [(c.name, round(g, 1), round(u, 1)) for c, g, u in scored]
