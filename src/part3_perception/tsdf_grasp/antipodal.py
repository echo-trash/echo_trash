"""TSDF + Visual Hull 위에서 평행 그리퍼 Antipodal 파지 후보 샘플링.

아이디어 (GPD / Dex-Net 계열 antipodal 샘플링을 봉투·수평 닫힘 축에 맞게 단순화):
1. 표면 점 p 와 바깥 법선 n 을 고르고, 닫힘 축 u = -n 의 수평 성분 (Part 4 플래너가 닫힘 축을 수평으로 씀).
2. p 에서 u 방향으로 점유 격자(object_mask)를 따라가 봉투를 빠져나가는 점 q 를 찾는다 → 현(chord).
3. p, q 의 법선이 마찰 원뿔(cone_deg) 안에서 서로 마주 보면 antipodal 후보.
4. p/q 가 실제 관측된 표면인지, hull 가설 표면인지로 신뢰도와 중심 불확실성(σ)을 계산한다.
   - 관측 표면 = 폭 하한, hull 표면 = 폭 상한. 그 사이 어딘가에 실제 뒷면이 있다.
   - 벌림 폭은 상한(hull)으로 잡아 손가락이 봉투를 치지 않게 하고, 중심은 두 구간의 가운데로 추정한다.
5. 손가락 기둥 충돌, 바닥 여유, 높이 선호, 로봇 쪽 접근 가능성으로 점수를 매긴다.

출력 `AntipodalGrasp.to_planner_target()` 은 grasp_planner.classify_and_extract_targets() 의
targets 원소 `(target_xyz, closing_axis_xy, bonus, width_m)` 형식이라 Part 4 후보 생성기에 그대로 넣을 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.spatial import cKDTree

from gripper import ParallelGripper
from tsdf import TSDFVolume

# 플래너와 동일한 규약 (grasp_planner.py)
PLANNER_MAX_OPEN_M = 0.350          # 2FGP20 실제 최대 벌림
PLANNER_MIN_OPEN_M = 0.240          # pre_slide 0.055 m 상한 → 최소 벌림
PLANNER_OPEN_MARGIN_M = 0.055       # 벌림 = 폭 + 0.055
MIN_GRASP_Z_M = 0.090               # FLOOR_CLEARANCE_GRASP_M + 0.085


def planner_opening(width_m: float) -> float:
    """grasp_planner.generate_grasp_candidates() 의 pre_slide 계산과 같은 벌림 폭."""
    pre_slide = float(np.clip((PLANNER_MAX_OPEN_M - (width_m + PLANNER_OPEN_MARGIN_M)) * 0.5, 0.0, 0.055))
    return PLANNER_MAX_OPEN_M - 2.0 * pre_slide


@dataclass
class AntipodalParams:
    cone_deg: float = 30.0              # 마찰 원뿔 반각 (비닐 봉투 μ≈0.5~0.6 → 27~31°)
    n_samples: int = 800                # 표면 샘플 수
    height_pref: float = 0.40           # 선호 상대 높이 (Part 4 서 있는 봉투 슬라이스 0.32~0.46 과 맞춤)
    slab_half_m: float = 0.012          # 관측 하한 계산용 현 주변 띠 반폭
    finger_col_half_m: float = 0.05     # 손가락 기둥(접근 경로) 반폭
    finger_col_height_m: float = 0.22   # 접촉 높이 위로 확인할 손가락 진입 경로 높이
    max_collision_frac: float = 0.02
    slide_max_m: float = 0.08          # 지름 현 탐색 범위 (닫힘 축 수직 방향)
    nms_dist_m: float = 0.02
    nms_ang_deg: float = 15.0
    top_k: int = 10
    seed: int = 0


@dataclass
class AntipodalGrasp:
    center: np.ndarray                  # 추정 파지 중심 (관측 하한·hull 상한 구간의 가운데)
    closing_axis: np.ndarray            # 수평 단위 벡터 (3,)
    width_hull_m: float                 # 폭 상한 (벌림 계산용)
    width_est_m: float                  # 추정 폭
    opening_m: float                    # 플래너 규약 벌림 폭
    sigma_center_m: float               # 닫힘 축 방향 중심 불확실성 (1σ 근사)
    observed_frac: float                # 두 접점 중 실제 관측된 비율 (0, 0.5, 1)
    antipodal_cos: float                # 두 법선의 원뿔 정렬도 (1 = 완벽)
    collision_frac: float
    rel_height: float
    score: float
    contacts: np.ndarray = field(default_factory=lambda: np.zeros((2, 3)))   # hull 기준 접점 p, q

    def to_planner_target(self, bonus: Optional[float] = None):
        """(target_xyz, closing_axis_xy, bonus, width_m) — grasp_planner targets 원소 형식."""
        b = float(self.score) if bonus is None else float(bonus)
        return (self.center.copy(), self.closing_axis.copy(), b, float(self.width_hull_m))

    def as_dict(self) -> dict:
        return {
            "center": [round(float(v), 4) for v in self.center],
            "closing_axis": [round(float(v), 4) for v in self.closing_axis],
            "width_hull_cm": round(self.width_hull_m * 100, 1),
            "width_est_cm": round(self.width_est_m * 100, 1),
            "opening_cm": round(self.opening_m * 100, 1),
            "sigma_center_cm": round(self.sigma_center_m * 100, 2),
            "observed_frac": self.observed_frac,
            "antipodal_cos": round(self.antipodal_cos, 3),
            "collision_frac": round(self.collision_frac, 3),
            "rel_height": round(self.rel_height, 2),
            "score": round(self.score, 3),
        }


def _march_chord(vol: TSDFVolume, occ: np.ndarray, p: np.ndarray, u: np.ndarray, max_len: float):
    """p 바깥쪽에서 출발해 u 방향으로 점유 구간 [s_in, s_out] 을 찾는다 (p 기준 거리, m)."""
    step = vol.voxel * 0.5
    s = np.arange(-3 * vol.voxel, max_len, step)
    P = p[None, :] + s[:, None] * u[None, :]
    inside = vol.lookup(occ, P, outside=False)
    if not inside.any():
        return None
    i_in = int(np.argmax(inside))
    after = ~inside[i_in:]
    if not after.any():
        return None                                     # 볼륨 끝까지 점유 → 폭 미정
    i_out = i_in + int(np.argmax(after))
    return float(s[i_in]), float(s[i_out])


def _slide_to_widest(vol: TSDFVolume, occ: np.ndarray, a: np.ndarray, b: np.ndarray, u: np.ndarray,
                     slide_max: float, max_len: float):
    """현 a-b 를 닫힘 축에 수직(수평)으로 1 cm 씩 밀어 hull 폭이 최대인 현을 찾는다 (동률이면 원래 위치 우선)."""
    v = np.array([-u[1], u[0], 0.0])
    c = 0.5 * (a + b)
    best = (float((b - a) @ u), 0.0, a, b)
    for o in np.arange(-slide_max, slide_max + 1e-9, 0.01):
        if abs(o) < 1e-9:
            continue
        start = c + o * v - u * (0.5 * max_len)
        ch = _march_chord(vol, occ, start, u, max_len + 0.05)
        if ch is None:
            continue
        w = ch[1] - ch[0]
        if w > best[0] + 0.004 or (w > best[0] - 1e-9 and abs(o) < abs(best[1])):
            best = (w, o, start + ch[0] * u, start + ch[1] * u)
    return best[2], best[3]


def sample_antipodal_grasps(vol: TSDFVolume, gripper: Optional[ParallelGripper] = None,
                            params: Optional[AntipodalParams] = None,
                            robot_xy: Optional[np.ndarray] = None) -> List[AntipodalGrasp]:
    gripper = gripper or ParallelGripper()
    prm = params or AntipodalParams()
    rng = np.random.default_rng(prm.seed)
    robot_xy = np.zeros(2) if robot_xy is None else np.asarray(robot_xy, float)

    occ = vol.object_mask()
    if not occ.any():
        return []
    pts, nrm, observed = vol.completed_surface()
    if len(pts) < 20:
        return []
    tree = cKDTree(pts)
    obs_pts = pts[observed]
    obs_tree = cKDTree(obs_pts) if len(obs_pts) else None

    occ_pts = vol.centers[occ]
    z_lo, z_hi = float(occ_pts[:, 2].min()), float(occ_pts[:, 2].max())
    height = max(0.05, z_hi - z_lo)
    obj_xy = occ_pts[:, :2].mean(0)
    out = obj_xy - robot_xy
    out = out / max(np.linalg.norm(out), 1e-9)

    cos_cone = np.cos(np.radians(prm.cone_deg))
    nxy = np.linalg.norm(nrm[:, :2], axis=1)
    # 수평 닫힘 축이므로 법선이 수평에서 cone 이내로 누운 표면만 접점 후보
    ok = (nxy >= cos_cone) & (pts[:, 2] >= MIN_GRASP_Z_M - 0.03)
    cand_idx = np.nonzero(ok)[0]
    if len(cand_idx) == 0:
        return []
    if len(cand_idx) > prm.n_samples:
        # 관측 표면 우선 (가설 표면만 고르면 신뢰도가 낮은 후보만 쌓임)
        w = np.where(observed[cand_idx], 3.0, 1.0)
        cand_idx = rng.choice(cand_idx, prm.n_samples, replace=False, p=w / w.sum())

    max_len = PLANNER_MAX_OPEN_M + 0.05
    grasps: List[AntipodalGrasp] = []
    for i in cand_idx:
        p, n = pts[i], nrm[i]
        u = -np.array([n[0], n[1], 0.0]) / nxy[i]
        chord = _march_chord(vol, occ, p, u, max_len)
        if chord is None:
            continue
        s_in, s_out = chord
        a, b = p + s_in * u, p + s_out * u
        # 같은 방향의 평행한 현 중 hull 폭이 가장 넓은 현(= 지름)으로 옆으로 밀어 맞춤.
        # 앞면만 보이면 '양 끝이 다 보이는 앞쪽 짧은 현'이 뽑히기 쉬운데, 이는 봉투를 뒤로 밀어내는 약한 파지다.
        a, b = _slide_to_widest(vol, occ, a, b, u, prm.slide_max_m, max_len)
        w_hull = float((b - a) @ u)
        if w_hull < gripper.min_close_m + 0.005 or w_hull + 0.02 > PLANNER_MAX_OPEN_M:
            continue                                    # 최소 간격보다 좁으면 닫아도 못 쥠
        # 반대 접점 법선 (가장 가까운 표면 점)
        dp, jp = tree.query(a)
        dq, jq = tree.query(b)
        if dp > 2.5 * vol.voxel or dq > 2.5 * vol.voxel:
            continue
        n, nq = nrm[jp], nrm[jq]
        cos_p = float(-n @ u) / max(np.linalg.norm(n), 1e-9)
        cos_q = float(nq @ u) / max(np.linalg.norm(nq), 1e-9)
        if cos_p < cos_cone or cos_q < cos_cone:
            continue
        c_hull = 0.5 * (a + b)
        if c_hull[2] < MIN_GRASP_Z_M:
            continue

        # ---- 관측 하한 구간 → 중심 추정과 불확실성
        v = np.array([-u[1], u[0], 0.0])
        obs_a = obs_b = False
        lo_est, hi_est = -0.5 * w_hull, 0.5 * w_hull    # c_hull 기준 접점 추정 위치
        sig_a = sig_b = vol.voxel
        if obs_tree is not None:
            obs_a = obs_tree.query(a)[0] <= 2.0 * vol.voxel
            obs_b = obs_tree.query(b)[0] <= 2.0 * vol.voxel
            near = obs_tree.query_ball_point(c_hull, r=0.5 * w_hull + 0.02)
            if near:
                Q = obs_pts[near] - c_hull
                band = (np.abs(Q[:, 2]) <= prm.slab_half_m) & (np.abs(Q @ v) <= prm.slab_half_m)
                s_obs = Q[band] @ u
            else:
                s_obs = np.zeros(0)
            # 접점이 관측되지 않았으면 실제 접점은 [관측된 가장 바깥, hull 경계] 사이 어딘가
            if not obs_a:
                inner = float(s_obs.min()) if len(s_obs) else 0.0
                inner = min(max(inner, lo_est), 0.0)
                lo_est, sig_a = 0.5 * (lo_est + inner), 0.5 * (inner - lo_est) + vol.voxel
            if not obs_b:
                inner = float(s_obs.max()) if len(s_obs) else 0.0
                inner = max(min(inner, hi_est), 0.0)
                hi_est, sig_b = 0.5 * (hi_est + inner), 0.5 * (hi_est - inner) + vol.voxel
        else:
            sig_a = sig_b = 0.25 * w_hull
        center = c_hull + 0.5 * (lo_est + hi_est) * u
        w_est = hi_est - lo_est
        sigma_c = 0.5 * float(np.hypot(sig_a, sig_b))
        opening = planner_opening(w_hull)
        if opening < w_hull + 0.01:
            continue                                    # 벌려도 봉투 상한 폭을 못 넘김 → 하강 중 충돌

        # ---- 손가락 진입 기둥 충돌 (닫히기 전 벌린 손가락이 지나갈 공간)
        col = 0.0
        for sgn in (-1.0, 1.0):
            s_f = sgn * (0.5 * opening + 0.5 * gripper.finger_thick_m)
            ls = np.arange(-prm.finger_col_half_m, prm.finger_col_half_m + 1e-9, 0.015)
            zs = np.arange(-0.03, prm.finger_col_height_m + 1e-9, 0.015)
            L, Z = np.meshgrid(ls, zs, indexing="ij")
            P = center + s_f * u + L.reshape(-1, 1) * v + Z.reshape(-1, 1) * np.array([0, 0, 1.0])
            col += vol.lookup(occ, P, outside=False).mean() * 0.5
        if col > prm.max_collision_frac:
            continue

        rel_h = (center[2] - z_lo) / height
        obs_frac = 0.5 * (float(obs_a) + float(obs_b))
        ap_cos = 0.5 * (cos_p + cos_q)
        squeeze_ok = w_est >= gripper.min_close_m + gripper.squeeze_margin_m
        reach = abs(float(u[:2] @ out))                 # 닫힘 축이 로봇 방향과 평행하면 측면 접근 필요
        score = (1.0 * ap_cos + 0.5 * obs_frac - 10.0 * sigma_c - 0.6 * abs(rel_h - prm.height_pref)
                 - 0.3 * reach ** 2 - 2.0 * col - (0.0 if squeeze_ok else 0.3))
        grasps.append(AntipodalGrasp(
            center=center, closing_axis=u, width_hull_m=w_hull, width_est_m=w_est, opening_m=opening,
            sigma_center_m=sigma_c, observed_frac=obs_frac, antipodal_cos=ap_cos, collision_frac=col,
            rel_height=rel_h, score=score, contacts=np.stack([a, b]),
        ))

    grasps.sort(key=lambda g: g.score, reverse=True)
    # 비최대 억제: 같은 위치·같은 축 중복 제거
    kept: List[AntipodalGrasp] = []
    cos_nms = np.cos(np.radians(prm.nms_ang_deg))
    for g in grasps:
        if all(np.linalg.norm(g.center - k.center) > prm.nms_dist_m or abs(float(g.closing_axis @ k.closing_axis)) < cos_nms
               for k in kept):
            kept.append(g)
        if len(kept) >= prm.top_k:
            break
    return kept
