"""M3 파지 후보 생성기 (감싸기 기본 + 꼬집기 폴백 + coarse-to-fine + 대칭 동치 ID).

- 감싸기(ENVELOPE): (닫는 방향 θ × 접근 기울기 × 접근 축 회전 × 진입 깊이) 격자 생성
  -> 조기 가지치기(폭/바닥) -> 상위 후보 주변 정밀화(coarse-to-fine).
- 꼬집기(PINCH): 2D 높이맵 국소 최대값·곡률 시드 + 국소 PCA 닫힘 방향.
- 180° 대칭 그리퍼(2FGP20) 쌍을 동일 `symmetry_group_id`로 묶어 M5에서 IK가 풀리는 쪽 선택.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .config import GraspSystemConfig
from .types import (
    Grasp,
    GraspTolerance,
    GraspType,
    ObjectHypothesis,
    WorldModelSnapshot,
)


def make_housing_pose(
    tcp_pos: np.ndarray,
    approach_dir: np.ndarray,
    closing_axis_hint: np.ndarray,
    tcp_in_housing: np.ndarray,
    flip_180: bool = False,
) -> Optional[np.ndarray]:
    """접근 축(+X)과 닫힘 축(Y)으로 정규직교 Housing 변환행렬(4x4) 생성."""
    x_ax = approach_dir / max(1e-8, float(np.linalg.norm(approach_dir)))
    y_ax = closing_axis_hint - float(np.dot(closing_axis_hint, x_ax)) * x_ax
    yn = float(np.linalg.norm(y_ax))
    if yn < 1e-4:
        return None
    y_ax = y_ax / yn
    z_ax = np.cross(x_ax, y_ax)
    if z_ax[2] < 0.0:
        y_ax = -y_ax
        z_ax = -z_ax
    if flip_180:
        y_ax = -y_ax
        z_ax = -z_ax
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
    T[:3, 3] = tcp_pos - T[:3, :3] @ tcp_in_housing
    return T


class GraspCandidateGenerator:
    """M3 후보 생성기."""

    def __init__(self, cfg: GraspSystemConfig) -> None:
        self.cfg = cfg
        self._tcp_in_housing = np.array(cfg.gripper.tcp_in_housing, dtype=float)

    def _interp_width_interval(self, hyp: ObjectHypothesis, theta_rad: float) -> Tuple[float, float]:
        """임의 각도 theta_rad [0, pi)에 대한 (w_lo, w_hi) 보간 조회."""
        th = theta_rad % np.pi
        idx = int(np.argmin(np.abs(hyp.thetas_rad - th)))
        return float(hyp.width_lo_m[idx]), float(hyp.width_hi_m[idx])

    def _make_pair(
        self,
        next_id: int,
        sym_group_id: int,
        grasp_type: GraspType,
        tcp_grasp: np.ndarray,
        approach_dir: np.ndarray,
        closing_axis: np.ndarray,
        theta_rad: float,
        pre_open_w: float,
        entry_depth_frac: float,
    ) -> List[Grasp]:
        """단일 후보(또는 180° 대칭 쌍) 생성 및 조기 바닥 가지치기."""
        ccfg = self.cfg.candidate
        gcfg = self.cfg.gripper
        tol = GraspTolerance(
            roll_rad=float(np.radians(ccfg.tol_roll_deg)),
            tilt_rad=float(np.radians(ccfg.tol_tilt_deg)),
            pos_m=ccfg.tol_pos_m,
        )
        # 감싸기는 완전 최대 개구(pre_slide_m=0.0)로 진입해 몸통을 쪼지 않고 양옆으로 감싸도록 보장
        if grasp_type == GraspType.ENVELOPE:
            pre_slide_m = 0.0
        else:
            pre_slide_m = float(
                np.clip(0.5 * (gcfg.raw_max_open_m - pre_open_w), 0.0, gcfg.max_finger_slide_m * 0.5)
            )

        flips = (False, True) if gcfg.is_symmetric_180 else (False,)
        out: List[Grasp] = []
        gid = next_id
        for fl in flips:
            T_g = make_housing_pose(tcp_grasp, approach_dir, closing_axis, self._tcp_in_housing, flip_180=fl)
            if T_g is None:
                continue
            T_pre = T_g.copy()
            T_pre[:3, 3] = T_g[:3, 3] - approach_dir * ccfg.pre_standoff_m
            # 조기 바닥 가지치기 (TCP z가 바닥 아래면 즉시 제외)
            if tcp_grasp[2] < ccfg.floor_clearance_grasp_m:
                continue
            out.append(
                Grasp(
                    grasp_id=gid,
                    grasp_type=grasp_type,
                    T_grasp_base=T_g,
                    T_pre_base=T_pre,
                    tcp_grasp_base=tcp_grasp.copy(),
                    approach_dir=approach_dir / max(1e-8, float(np.linalg.norm(approach_dir))),
                    closing_axis=T_g[:3, 1].copy(),
                    closing_theta_rad=float(theta_rad % np.pi),
                    pre_open_width_m=float(pre_open_w),
                    pre_slide_m=pre_slide_m,
                    entry_depth_frac=float(entry_depth_frac),
                    tolerance=tol,
                    symmetry_group_id=sym_group_id,
                )
            )
            gid += 1
        return out

    def _generate_envelope(
        self,
        hyp: ObjectHypothesis,
        start_id: int,
        start_sym_id: int,
        prev_best: Optional[Grasp] = None,
    ) -> Tuple[List[Grasp], int, int]:
        """감싸기(ENVELOPE) 후보 생성 (coarse-to-fine + 직전 최고 후보 시드 유지)."""
        ccfg = self.cfg.candidate
        gcfg = self.cfg.gripper
        gid = start_id
        sym_id = start_sym_id

        # 차체 중심 -> 물체 중심 수평 방향 (접근 기준선)
        out_xy = hyp.center_xy.copy()
        on = float(np.linalg.norm(out_xy))
        out_dir = out_xy / on if on > 1e-4 else np.array([1.0, 0.0], dtype=float)

        # 1) 거친 격자(Coarse) 생성 + 조기 폭 가지치기
        n_theta = max(3, int(round(180.0 / ccfg.coarse_theta_step_deg)))
        coarse_thetas = np.linspace(0.0, np.pi, n_theta, endpoint=False)

        coarse_seeds: List[Tuple[float, float, float, float, float]] = []  # (prior_rank, th, tilt_deg, roll_deg, depth_f)
        for th in coarse_thetas:
            w_lo, w_hi = self._interp_width_interval(hyp, float(th))
            # 조기 가지치기: 개구 폭 < w_hi + 마진이면 감싸기 불가
            if gcfg.max_open_width_m < (w_hi + ccfg.width_hard_margin_m):
                continue
            width_margin = gcfg.max_open_width_m - w_hi
            for tilt_deg in ccfg.coarse_tilt_deg:
                for roll_deg in ccfg.coarse_roll_deg:
                    for df in ccfg.coarse_depth_fracs:
                        # 사전 순위: 폭 여유가 크고, 더 깊게(중간 이하까지) 감싸며, 적당히 수직인 후보 우선
                        rank = 2.0 * width_margin + 0.5 * (1.0 - df) - 0.005 * abs(tilt_deg - 25.0)
                        coarse_seeds.append((rank, float(th), float(tilt_deg), float(roll_deg), float(df)))

        # 직전 사이클 1등 후보가 감싸기이고 폭 조건을 만족하면 시드에 보존
        if prev_best is not None and prev_best.grasp_type == GraspType.ENVELOPE:
            _, w_hi_p = self._interp_width_interval(hyp, prev_best.closing_theta_rad)
            if gcfg.max_open_width_m >= (w_hi_p + ccfg.width_hard_margin_m):
                tilt_p = float(np.degrees(np.arccos(np.clip(-prev_best.approach_dir[2], -1.0, 1.0))))
                coarse_seeds.append((99.0, prev_best.closing_theta_rad, tilt_p, 0.0, prev_best.entry_depth_frac))

        if not coarse_seeds:
            return [], gid, sym_id

        coarse_seeds.sort(key=lambda x: x[0], reverse=True)
        # 2) Coarse-to-Fine: 상위 K개 주변을 촘촘히 샘플링
        refined_specs: List[Tuple[float, float, float, float]] = []
        seen_keys = set()

        def _add_spec(th: float, tilt: float, roll: float, df: float) -> None:
            th_n = float(th % np.pi)
            tilt_c = float(np.clip(tilt, 2.0, 62.0))
            key = (round(th_n, 2), round(tilt_c, 1), round(roll, 1), round(df, 2))
            if key not in seen_keys:
                seen_keys.add(key)
                refined_specs.append((th_n, tilt_c, roll, df))

        for _, th, tilt, roll, df in coarse_seeds[: ccfg.refine_top_k]:
            for dth_deg in ccfg.refine_theta_offsets_deg:
                for dtilt in ccfg.refine_tilt_offsets_deg:
                    th2 = th + float(np.radians(dth_deg))
                    _, w_hi2 = self._interp_width_interval(hyp, th2)
                    if gcfg.max_open_width_m >= (w_hi2 + ccfg.width_hard_margin_m):
                        _add_spec(th2, tilt + dtilt, roll, df)

        # 거친 격자 나머지 다양성 확보
        for _, th, tilt, roll, df in coarse_seeds[ccfg.refine_top_k : ccfg.refine_top_k + 12]:
            _add_spec(th, tilt, roll, df)

        cands: List[Grasp] = []
        for th, tilt_deg, roll_deg, df in refined_specs:
            _, w_hi = self._interp_width_interval(hyp, th)
            # 닫는 축 u_close (수평)
            u_close = np.array([np.cos(th), np.sin(th), 0.0], dtype=float)
            # 접근 수평 방향: out_dir를 roll_deg만큼 회전
            cr, sr = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
            h_dir = np.array([cr * out_dir[0] - sr * out_dir[1], sr * out_dir[0] + cr * out_dir[1], 0.0], dtype=float)
            tilt_rad = float(np.radians(tilt_deg))
            ax = h_dir * np.sin(tilt_rad) + np.array([0.0, 0.0, -np.cos(tilt_rad)], dtype=float)
            ax = ax / max(1e-8, float(np.linalg.norm(ax)))

            # 진입 깊이: 바닥 기준 df * height (너무 낮으면 패드 반높이/바닥 여유 보장)
            z_tgt = max(hyp.floor_z_m + df * hyp.height_m, hyp.floor_z_m + ccfg.floor_clearance_grasp_m + 0.05)
            tcp_g = np.array([hyp.center_xy[0], hyp.center_xy[1], z_tgt], dtype=float) + ax * ccfg.grasp_penetration_m
            # 설계서 M6: 개구를 최대로 벌려 진입해 위치/방향 오차로 손가락이 봉투를 미는 현상 방지
            pre_open = gcfg.max_open_width_m

            pair = self._make_pair(
                next_id=gid,
                sym_group_id=sym_id,
                grasp_type=GraspType.ENVELOPE,
                tcp_grasp=tcp_g,
                approach_dir=ax,
                closing_axis=u_close,
                theta_rad=th,
                pre_open_w=pre_open,
                entry_depth_frac=df,
            )
            if pair:
                cands.extend(pair)
                gid += len(pair)
                sym_id += 1
            if len(cands) >= int(ccfg.max_candidates * 0.75):
                break

        return cands, gid, sym_id

    def _generate_pinch(
        self,
        hyp: ObjectHypothesis,
        wm: WorldModelSnapshot,
        start_id: int,
        start_sym_id: int,
    ) -> Tuple[List[Grasp], int, int]:
        """꼬집기(PINCH) 폴백 후보 생성: 높이맵 국소 최대/곡률 시드 + 국소 PCA 닫힘 방향."""
        ccfg = self.cfg.candidate
        gcfg = self.cfg.gripper
        hm = wm.heightmap
        gid = start_id
        sym_id = start_sym_id

        valid_mask = (hm.cell_state == 2) & np.isfinite(hm.max_height)
        if not np.any(valid_mask):
            return [], gid, sym_id

        # 국소 최대값 + 고곡률(주변 평균 대비 돌출) 점수 계산
        nx, ny = hm.max_height.shape
        h_filled = np.where(valid_mask, hm.max_height, -1.0)
        seeds: List[Tuple[float, int, int, float]] = []
        for ix in range(1, nx - 1):
            for iy in range(1, ny - 1):
                if not valid_mask[ix, iy]:
                    continue
                h0 = float(h_filled[ix, iy])
                patch = h_filled[ix - 1 : ix + 2, iy - 1 : iy + 2]
                valid_p = patch[patch > 0.0]
                if len(valid_p) < 2:
                    continue
                is_local_max = h0 >= float(np.max(valid_p)) - 0.005
                curv = h0 - float(np.mean(valid_p))
                if is_local_max or curv > 0.015:
                    seeds.append((h0 + 3.0 * curv, ix, iy, h0))

        # 시드가 없으면 최상단 셀 1개 보장
        if not seeds:
            ix, iy = np.unravel_index(int(np.argmax(h_filled)), h_filled.shape)
            seeds.append((float(h_filled[ix, iy]), int(ix), int(iy), float(h_filled[ix, iy])))

        seeds.sort(key=lambda x: x[0], reverse=True)
        pts_xy = wm.obj_points_base[:, :2]

        cands: List[Grasp] = []
        for _, ix, iy, h0 in seeds[: ccfg.pinch_max_seeds]:
            cx = float(hm.origin_xy[0] + (ix + 0.5) * hm.res_m)
            cy = float(hm.origin_xy[1] + (iy + 0.5) * hm.res_m)
            # 국소 PCA로 능선(Ridge)에 수직인 닫힘 방향 결정
            if len(pts_xy) >= 4:
                d = np.linalg.norm(pts_xy - np.array([cx, cy]), axis=1)
                loc = pts_xy[d <= ccfg.pinch_local_radius_m]
            else:
                loc = pts_xy
            if len(loc) >= 4:
                c2 = np.mean(loc, axis=0)
                cov = np.cov((loc - c2).T)
                _, evecs = np.linalg.eigh(cov)
                u_min = np.array([evecs[0, 0], evecs[1, 0], 0.0], dtype=float)
            else:
                u_min = np.array([0.0, 1.0, 0.0], dtype=float)
            th = float(np.arctan2(u_min[1], u_min[0]) % np.pi)

            # 꼬집기 접근 각도: 수직 하향(0°) + 패드 접촉 가능 기울기 이내(pinch_max_tilt_deg)
            tilt_list = (5.0, min(22.0, gcfg.pinch_max_tilt_deg * 0.6))
            out_dir = np.array([cx, cy, 0.0], dtype=float)
            on = float(np.linalg.norm(out_dir))
            out_dir = out_dir / on if on > 1e-4 else np.array([1.0, 0.0, 0.0])

            for tilt_deg in tilt_list:
                tr = float(np.radians(tilt_deg))
                ax = out_dir * np.sin(tr) + np.array([0.0, 0.0, -np.cos(tr)], dtype=float)
                ax = ax / max(1e-8, float(np.linalg.norm(ax)))
                z_tgt = max(hyp.floor_z_m + h0 - ccfg.pinch_depth_below_peak_m, hyp.floor_z_m + 0.05)
                tcp_g = np.array([cx, cy, z_tgt], dtype=float)
                # 꼬집기는 국소 주름/매듭이므로 개구 폭을 좁게 설정
                pre_open = min(gcfg.max_open_width_m, 0.14)
                pair = self._make_pair(
                    next_id=gid,
                    sym_group_id=sym_id,
                    grasp_type=GraspType.PINCH,
                    tcp_grasp=tcp_g,
                    approach_dir=ax,
                    closing_axis=u_min,
                    theta_rad=th,
                    pre_open_w=pre_open,
                    entry_depth_frac=max(0.05, 1.0 - ccfg.pinch_depth_below_peak_m / max(0.05, hyp.height_m)),
                )
                if pair:
                    cands.extend(pair)
                    gid += len(pair)
                    sym_id += 1

        return cands, gid, sym_id

    def generate(
        self,
        hyp: ObjectHypothesis,
        wm: WorldModelSnapshot,
        prev_best: Optional[Grasp] = None,
    ) -> List[Grasp]:
        """감싸기(기본) + 꼬집기(폴백) 후보 리스트 생성."""
        env_cands, gid, sym_id = self._generate_envelope(hyp, start_id=0, start_sym_id=0, prev_best=prev_best)
        pinch_cands, _, _ = self._generate_pinch(hyp, wm, start_id=gid, start_sym_id=sym_id)
        all_cands = env_cands + pinch_cands
        return all_cands[: self.cfg.candidate.max_candidates]
