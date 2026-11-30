"""다중 시점 Depth → TSDF 융합 + 마스크 기반 Visual Hull (numpy/scipy 만 사용).

왜 TSDF 인가:
- 점군을 그냥 합치면 '어디가 비어 있고 어디가 아직 안 보였는지' 정보가 사라진다.
- TSDF 는 칸(복셀)마다 "가장 가까운 표면까지의 부호 거리"와 "관측 가중치"를 누적한다.
  가중치 0 = 한 번도 안 보인 칸(unknown), 양수 거리 = 카메라에서 본 빈 공간, 0 근처 = 표면.

왜 Visual Hull 을 같이 쓰는가:
- 앞면만 본 봉투의 뒷면은 TSDF 로는 unknown 이라 폭·중심을 알 수 없다.
- 시점마다 "마스크 밖으로 투영되는 칸"과 "관측 표면보다 앞에 있는 칸"은 봉투일 수 없으므로 깎아낸다(carving).
  남은 칸(hull)은 봉투가 있을 수 있는 최대 영역 = 폭의 '상한'이다.
  관측된 표면은 '하한'이므로, 두 경계 사이 간격이 곧 파지 불확실성이고 NBV 가 줄여야 할 대상이다.
- 시점이 1개뿐이면 그림자(가려진 영역)가 끝없이 뒤로 이어지므로 두께 사전값(실루엣 폭 비례)으로 자른다.

좌표계: 모든 입력/출력은 base_link(또는 world) 기준, 단위 m.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

# 마스크 경계 처리: 봉투 표면 증거는 침식한 마스크에서만, '봉투 아님' 깎기는 팽창한 마스크 밖에서만
OBJ_ERODE_PX = 2
KEEP_DILATE_PX = 3
# 단일 시점 그림자 두께 사전값 = 실루엣 폭 × 비율 (클램프)
THICK_PRIOR_RATIO = 1.15
THICK_PRIOR_MIN_M = 0.12
THICK_PRIOR_MAX_M = 0.40


@dataclass
class DepthView:
    """한 시점의 depth 관측.

    depth: (H, W) 이미지 평면까지의 거리 [m] (Isaac `distance_to_image_plane`, RealSense z-depth 와 같음)
    T_world_cam: 4x4 카메라→월드 변환
    convention: "opencv" (+Z 앞, +Y 아래: ROS optical frame, 회귀 캡처 npz 의 T_base_cam) 또는
                "opengl" (-Z 앞, +Y 위: USD 카메라 prim)
    mask: (H, W) bool, 대상 봉투 픽셀 (None = 전체를 대상으로 간주)
    """
    depth: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    T_world_cam: np.ndarray
    convention: str = "opencv"
    mask: Optional[np.ndarray] = None

    @classmethod
    def from_npz(cls, path) -> "DepthView":
        d = np.load(path)
        K = np.asarray(d["K"], dtype=float).reshape(-1)
        return cls(depth=d["depth_m"].astype(np.float32), fx=K[0], fy=K[4], cx=K[2], cy=K[5],
                   T_world_cam=np.asarray(d["T_base_cam"], float), convention="opencv",
                   mask=d["mask"].astype(bool))

    @property
    def cam_pos(self) -> np.ndarray:
        return np.asarray(self.T_world_cam, float)[:3, 3]

    def project(self, P_world: np.ndarray):
        """월드 점 → (u, v, z_depth). z_depth 는 광축 방향 깊이."""
        Tcw = np.linalg.inv(self.T_world_cam)
        pc = P_world @ Tcw[:3, :3].T + Tcw[:3, 3]
        if self.convention == "opengl":
            z = -pc[:, 2]
            zs = np.maximum(z, 1e-6)
            u = self.fx * pc[:, 0] / zs + self.cx
            v = -self.fy * pc[:, 1] / zs + self.cy
        else:
            z = pc[:, 2]
            zs = np.maximum(z, 1e-6)
            u = self.fx * pc[:, 0] / zs + self.cx
            v = self.fy * pc[:, 1] / zs + self.cy
        return u, v, z

    def masked_points_world(self, erode_px: int = OBJ_ERODE_PX) -> np.ndarray:
        """마스크 픽셀 역투영 (볼륨 범위 초기화용)."""
        m = self.mask if self.mask is not None else np.ones_like(self.depth, bool)
        if erode_px > 0:
            m = binary_erosion(m, iterations=erode_px)
        vv, uu = np.nonzero(m & np.isfinite(self.depth) & (self.depth > 0.02))
        z = self.depth[vv, uu].astype(float)
        x = (uu - self.cx) * z / self.fx
        y = (vv - self.cy) * z / self.fy
        if self.convention == "opengl":
            pc = np.stack([x, -y, -z], 1)
        else:
            pc = np.stack([x, y, z], 1)
        T = np.asarray(self.T_world_cam, float)
        return pc @ T[:3, :3].T + T[:3, 3]


def bounds_from_view(view: DepthView, margin_xy: float = 0.25, margin_top: float = 0.10, floor_z: float = 0.01):
    """첫 시점 마스크 점군 bbox 에 여유를 붙여 TSDF 범위를 정한다 (뒷면은 안 보였으므로 수평 여유를 크게)."""
    P = view.masked_points_world()
    if len(P) < 20:
        raise ValueError("마스크 점이 너무 적어 볼륨 범위를 정할 수 없습니다")
    lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
    bmin = np.array([lo[0] - margin_xy, lo[1] - margin_xy, floor_z])
    bmax = np.array([hi[0] + margin_xy, hi[1] + margin_xy, hi[2] + margin_top])
    return bmin, bmax


class TSDFVolume:
    def __init__(self, bounds_min, bounds_max, voxel_size: float = 0.005, trunc_m: float = 0.015,
                 max_weight: float = 64.0):
        self.voxel = float(voxel_size)
        self.trunc = float(trunc_m)
        self.max_weight = float(max_weight)
        self.origin = np.asarray(bounds_min, dtype=float)
        self.dims = np.ceil((np.asarray(bounds_max, dtype=float) - self.origin) / self.voxel).astype(int)
        n = int(np.prod(self.dims))
        self.tsdf = np.ones(n, dtype=np.float32)
        self.weight = np.zeros(n, dtype=np.float32)
        self.n_views = np.zeros(n, dtype=np.uint8)       # 봉투 마스크 픽셀로 '표면 근처' 관측된 시점 수
        self.hull_support = np.zeros(n, dtype=np.uint8)  # 봉투일 수 있다고 지지한 시점 수 (표면/그림자)
        self.hull_carved = np.zeros(n, dtype=bool)       # 어느 한 시점이라도 '봉투 아님'으로 깎은 칸
        ii = np.stack(np.meshgrid(*[np.arange(d) for d in self.dims], indexing="ij"), -1).reshape(-1, 3)
        self.centers = self.origin + (ii + 0.5) * self.voxel
        self.n_integrated = 0
        self.cam_positions: list = []

    # ------------------------------------------------------------------ 융합
    def integrate(self, view: DepthView, max_depth_m: float = 4.0) -> dict:
        u, v, z = view.project(self.centers)
        H, W = view.depth.shape
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        in_fov = (z > 0.02) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        idx = np.nonzero(in_fov)[0]
        ui, vi, z = ui[idx], vi[idx], z[idx]
        d = view.depth[vi, ui].astype(float)
        valid = np.isfinite(d) & (d > 0.02)
        d = np.where(valid & (d > max_depth_m), max_depth_m, d)   # 먼 배경은 max 까지 빈 공간으로만 사용

        mask = view.mask if view.mask is not None else np.ones((H, W), bool)
        m_obj = binary_erosion(mask, iterations=OBJ_ERODE_PX) if OBJ_ERODE_PX > 0 else mask
        m_keep = binary_dilation(mask, iterations=KEEP_DILATE_PX) if KEEP_DILATE_PX > 0 else mask
        pix_obj = m_obj[vi, ui]
        pix_keep = m_keep[vi, ui]

        sdf = d - z                                       # 양수 = 표면 앞(빈 공간), 음수 = 표면 뒤
        # --- 1) TSDF 갱신: 표면 뒤 trunc 너머(가려진 칸)는 갱신하지 않음
        upd = valid & (sdf > -self.trunc)
        iu, su = idx[upd], sdf[upd]
        obs = np.minimum(1.0, su / self.trunc).astype(np.float32)
        w_old = self.weight[iu]
        self.tsdf[iu] = (self.tsdf[iu] * w_old + obs) / (w_old + 1.0)
        self.weight[iu] = np.minimum(w_old + 1.0, self.max_weight)
        near = valid & (np.abs(sdf) < self.trunc) & pix_obj
        inear = idx[near]
        self.n_views[inear] = np.minimum(self.n_views[inear].astype(int) + 1, 255).astype(np.uint8)

        # --- 2) Visual hull 깎기
        thick = self._thickness_prior(view, mask)
        free_in_front = valid & (sdf > self.trunc)                         # 관측 표면보다 확실히 앞
        outside_mask = valid & ~pix_keep                                   # 봉투 실루엣 밖
        too_deep = valid & pix_keep & (sdf < -(self.trunc + thick))        # 두께 사전값보다 뒤
        carve = free_in_front | outside_mask | too_deep
        self.hull_carved[idx[carve]] = True
        support = valid & pix_keep & ~carve
        isup = idx[support]
        self.hull_support[isup] = np.minimum(self.hull_support[isup].astype(int) + 1, 255).astype(np.uint8)

        self.n_integrated += 1
        self.cam_positions.append(view.cam_pos.copy())
        return {"updated_voxels": int(len(iu)), "surface_voxels": int(near.sum()),
                "carved_voxels": int(carve.sum()), "thick_prior_m": round(thick, 3)}

    def _thickness_prior(self, view: DepthView, mask: np.ndarray) -> float:
        """시선에 수직인 실루엣 폭 × 비율 = 그림자 쪽으로 봉투가 이어질 수 있는 최대 두께."""
        P = view.masked_points_world()
        if len(P) < 20:
            return THICK_PRIOR_MAX_M
        fwd = P.mean(0) - view.cam_pos
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        a = np.cross(fwd, [0.0, 0.0, 1.0])
        if np.linalg.norm(a) < 1e-3:
            a = np.array([1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(fwd, a)
        wa = np.ptp(np.percentile(P @ a, [2, 98]))       # 수평 실루엣 폭
        if abs(float(fwd[2])) < 0.7:
            # 옆/비스듬히 본 시점: 시선 방향 두께 ≈ 수평 폭 (높이는 두께와 무관)
            w = wa
        else:
            # 거의 위에서 본 시점: 시선 방향 두께 = 높이, 수평 두 축 중 큰 값으로 상한
            w = max(wa, np.ptp(np.percentile(P @ b, [2, 98])))
        return float(np.clip(THICK_PRIOR_RATIO * w, THICK_PRIOR_MIN_M, THICK_PRIOR_MAX_M))

    # ------------------------------------------------------------------ 상태
    def grid(self, arr: np.ndarray) -> np.ndarray:
        return arr.reshape(tuple(self.dims))

    def unknown_mask(self) -> np.ndarray:
        """한 번도 관측되지 않은 칸 (가려졌거나 시야 밖)."""
        return self.weight == 0

    def free_mask(self) -> np.ndarray:
        return (self.weight > 0) & (self.tsdf > 0.5)

    def observed_occupied_mask(self) -> np.ndarray:
        return (self.weight > 0) & (self.tsdf < 0.0)

    def hull_mask(self) -> np.ndarray:
        """봉투가 있을 수 있는 영역 (상한). 관측 표면 뒤쪽 unknown 포함."""
        return (self.hull_support > 0) & ~self.hull_carved

    def object_mask(self) -> np.ndarray:
        """파지 기하 계산에 쓰는 점유 격자 = hull 중 '확실히 빈 공간'이 아닌 칸."""
        return self.hull_mask() & ~self.free_mask()

    def frontier_mask(self) -> np.ndarray:
        """안 보인 hull 칸 중 빈 공간과 맞닿은 칸 = 숨은 표면이 있을 수 있는 경계 (NBV 대상)."""
        unk = self.grid(self.unknown_mask() & self.hull_mask())
        fr = self.grid(self.free_mask() | self.hull_carved)
        return (unk & binary_dilation(fr)).reshape(-1)

    def index_of(self, P: np.ndarray):
        ii = np.floor((np.asarray(P) - self.origin) / self.voxel).astype(int)
        inside = np.all((ii >= 0) & (ii < self.dims), axis=1)
        flat = np.full(len(ii), -1, dtype=np.int64)
        flat[inside] = np.ravel_multi_index(ii[inside].T, tuple(self.dims))
        return flat

    def lookup(self, arr: np.ndarray, P: np.ndarray, outside=False) -> np.ndarray:
        f = self.index_of(P)
        out = np.full(len(f), outside, dtype=arr.dtype)
        m = f >= 0
        out[m] = arr[f[m]]
        return out

    # ------------------------------------------------------------------ 표면 추출
    def observed_surface(self, min_weight: float = 1.0):
        """봉투 마스크로 관측된 TSDF 0-교차 표면: points (N,3), normals (N,3, 바깥 방향), n_views (N,)."""
        T = self.grid(self.tsdf).astype(float)
        Wt = self.grid(self.weight)
        valid = Wt >= min_weight
        sign = T > 0
        zc = np.zeros_like(valid)
        for ax in range(3):
            for sh in (1, -1):
                zc |= valid & np.roll(valid, sh, axis=ax) & (sign != np.roll(sign, sh, axis=ax))
        zc &= np.abs(T) < 0.6
        zc[[0, -1], :, :] = False
        zc[:, [0, -1], :] = False
        zc[:, :, [0, -1]] = False
        zc &= self.grid(self.n_views) > 0                # 배경(바닥·벽) 표면 제외
        gx, gy, gz = np.gradient(T, self.voxel)
        idx = np.nonzero(zc.reshape(-1))[0]
        g = np.stack([gx.reshape(-1)[idx], gy.reshape(-1)[idx], gz.reshape(-1)[idx]], 1)
        gn = np.linalg.norm(g, axis=1)
        keep = gn > 1e-6
        idx, g, gn = idx[keep], g[keep], gn[keep]
        nrm = g / gn[:, None]
        pts = self.centers[idx] - nrm * (self.tsdf[idx][:, None] * self.trunc)
        return pts, nrm, self.n_views[idx].astype(int)

    def hull_surface(self):
        """object_mask 경계 중 '관측되지 않은' 칸 = 가설 표면: points, normals(바깥), 없음 표시용 n_views=0."""
        occ = self.grid(self.object_mask())
        boundary = occ & ~binary_erosion(occ)
        boundary &= self.grid(self.unknown_mask())
        idx = np.nonzero(boundary.reshape(-1))[0]
        if len(idx) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
        from scipy.ndimage import gaussian_filter

        f = gaussian_filter(occ.astype(np.float32), 1.0)
        gx, gy, gz = np.gradient(f, self.voxel)
        g = -np.stack([gx.reshape(-1)[idx], gy.reshape(-1)[idx], gz.reshape(-1)[idx]], 1)
        gn = np.linalg.norm(g, axis=1)
        keep = gn > 1e-6
        idx, g, gn = idx[keep], g[keep], gn[keep]
        return self.centers[idx], g / gn[:, None], np.zeros(len(idx), int)

    def completed_surface(self):
        """관측 표면 + 가설(hull) 표면. 반환: points, normals, observed(bool)."""
        p1, n1, _ = self.observed_surface()
        p2, n2, _ = self.hull_surface()
        pts = np.vstack([p1, p2]) if len(p2) else p1
        nrm = np.vstack([n1, n2]) if len(p2) else n1
        observed = np.concatenate([np.ones(len(p1), bool), np.zeros(len(p2), bool)])
        return pts, nrm, observed
