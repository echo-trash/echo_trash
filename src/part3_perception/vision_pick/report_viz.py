"""vision_pick 통합/단위 테스트용 3-패널 시각 리포트 및 Git 커밋 추적 유틸리티.

저장 포맷:
- 폴더명: `captures/vision_pick/scenario_runs/<YYYYMMDD_HHMMSS>_<git_sha>_<vp_mode>/`
- 3-패널 리포트 이미지 (`{door}_01_observe_report.png`, `{door}_02_rescan_report.png`):
  1) RGB + YOLO-Seg 유효 마스크 + BBox + 중심점
  2) D455 Aligned Depth 히트맵 (0.50~1.40m, Min-Z 무효 픽셀 구분) + 마스크 윤곽
  3) AMR base_link XY 투영 3D 점군 + 2D PCA 장/단축(파지 방향) + 추정 폭
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


def get_git_run_info(repo_root: Path) -> Tuple[str, str]:
    """현재 저장소의 (short_sha, commit_subject) 반환. git 불가 시 ('nogit', '')."""
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=7", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        subj = subprocess.check_output(
            ["git", "-C", str(repo_root), "log", "-1", "--pretty=%s"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return (sha or "nogit"), subj
    except Exception:
        return "nogit", ""


def make_run_dir_name(ts: str, git_sha: str, vp_mode: str) -> str:
    """커밋 해시와 실험 모드가 포함된 직관적 실행 폴더명 생성."""
    safe_mode = re.sub(r"[^a-zA-Z0-9_-]+", "_", vp_mode).strip("_")
    safe_sha = re.sub(r"[^a-zA-Z0-9]+", "", git_sha)[:8] or "nogit"
    return f"{ts}_{safe_sha}_{safe_mode}"


def save_perception_report(
    out_path: str,
    frame,
    seg,
    est,
    header_lines: List[str],
    panel_size: Tuple[int, int] = (420, 315),
) -> str:
    """RGB+Mask | Depth 히트맵 | XY 점군+2D PCA 3-패널 리포트 PNG 저장."""
    try:
        import cv2
    except Exception:
        return ""

    pw, ph = int(panel_size[0]), int(panel_size[1])

    # 1) Panel 1: RGB + YOLO Mask + BBox
    rgb = np.asarray(frame.rgb_u8, dtype=np.uint8)
    p1 = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if seg is not None:
        ov = p1.copy()
        ov[seg.valid_depth_mask] = (40, 220, 60)
        p1 = cv2.addWeighted(p1, 0.62, ov, 0.38, 0)
        x1, y1, x2, y2 = seg.bbox_xyxy
        cv2.rectangle(p1, (x1, y1), (x2, y2), (0, 220, 255), 1)
        ys, xs = np.where(seg.valid_depth_mask)
        if len(xs) > 3:
            cv2.circle(p1, (int(np.mean(xs)), int(np.mean(ys))), 4, (0, 0, 255), -1)
    p1 = cv2.resize(p1, (pw, ph), interpolation=cv2.INTER_NEAREST)
    lbl1 = f"1) RGB + YOLO Mask (conf={seg.conf:.2f}, pts={len(seg.pts_opt)})" if seg is not None else "1) RGB (NO DETECTION)"
    cv2.rectangle(p1, (0, 0), (pw, 24), (20, 20, 20), -1)
    cv2.putText(p1, lbl1, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 255, 220), 1, cv2.LINE_AA)

    # 2) Panel 2: D455 Aligned Depth Colormap (0.50m ~ 1.40m)
    depth = np.asarray(frame.depth_m, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.0)
    d_norm = np.zeros_like(depth, dtype=np.uint8)
    if np.any(valid):
        clipped = np.clip((depth[valid] - 0.50) / (1.40 - 0.50), 0.0, 1.0)
        d_norm[valid] = (clipped * 255.0).astype(np.uint8)
    p2 = cv2.applyColorMap(d_norm, cv2.COLORMAP_TURBO)
    p2[~valid] = (42, 42, 46)  # Min-Z 미만 / 무효 깊이는 어두운 회색
    if seg is not None:
        m_u8 = seg.valid_depth_mask.astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(p2, cnts, -1, (255, 255, 255), 1)
    p2 = cv2.resize(p2, (pw, ph), interpolation=cv2.INTER_NEAREST)
    if seg is not None:
        lbl2 = f"2) Depth [0.5-1.4m] min={seg.depth_min_m:.2f} p25={seg.depth_p25_m:.2f} med={seg.depth_median_m:.2f}m"
    else:
        lbl2 = f"2) Depth [0.5-1.4m] valid={frame.valid_ratio*100:.1f}%"
    cv2.rectangle(p2, (0, 0), (pw, 24), (20, 20, 20), -1)
    cv2.putText(p2, lbl2, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 235, 190), 1, cv2.LINE_AA)

    # 3) Panel 3: Top-Down Base XY Point Cloud + 2D PCA Axes
    p3 = np.full((ph, pw, 3), (26, 28, 34), dtype=np.uint8)
    if seg is not None and est is not None and len(seg.pts_opt) > 5:
        pts_opt = np.asarray(seg.pts_opt, dtype=np.float64)
        T_bc = np.asarray(frame.T_base_cam_opt, dtype=np.float64)
        pts_b = (pts_opt @ T_bc[:3, :3].T) + T_bc[:3, 3]
        c_xy = np.asarray(est.pos_base_m[:2], dtype=np.float64)
        span_m = 0.28  # 중심 기준 +-28cm 표시
        scale = (min(pw, ph - 30) * 0.45) / span_m
        ox, oy = pw // 2, (ph + 24) // 2

        # 그리드 (10cm 간격)
        for gm in (-0.20, -0.10, 0.0, 0.10, 0.20):
            gx = int(ox + gm * scale)
            gy = int(oy - gm * scale)
            cv2.line(p3, (gx, 26), (gx, ph - 4), (48, 52, 62), 1)
            cv2.line(p3, (4, gy), (pw - 4, gy), (48, 52, 62), 1)

        # 3D 점군 산점도 (높이 z에 따라 색 변화)
        zs = pts_b[:, 2]
        z_lo, z_hi = float(np.percentile(zs, 5)), float(np.percentile(zs, 95))
        z_rng = max(z_hi - z_lo, 0.02)
        step_pt = max(1, len(pts_b) // 1800)
        for pt in pts_b[::step_pt]:
            u = int(ox + (pt[0] - c_xy[0]) * scale)
            v_px = int(oy - (pt[1] - c_xy[1]) * scale)
            if 2 <= u < pw - 2 and 26 <= v_px < ph - 2:
                t = float(np.clip((pt[2] - z_lo) / z_rng, 0.0, 1.0))
                col_pt = (int(255 * (1.0 - t)), int(180 + 70 * t), int(80 + 175 * t))
                p3[v_px, u] = col_pt

        # base_link 기준 PCA 단축(닫힘축, 빨강) & 장축(시안) 표시
        T_bw = np.linalg.inv(np.asarray(frame.T_world_base, dtype=np.float64))
        y_base = (T_bw[:3, :3] @ np.asarray(est.T_world_tcp[:3, 1], dtype=np.float64))[:2]
        yn = float(np.linalg.norm(y_base))
        if yn > 1e-6:
            y_u = y_base / yn
            maj_u = np.array([-y_u[1], y_u[0]])
            hw = max(0.05, float(est.width_minor_m) * 0.5)
            hl = max(0.06, float(est.length_major_m) * 0.5)
            # 장축 (시안)
            p_m1 = (int(ox - maj_u[0] * hl * scale), int(oy + maj_u[1] * hl * scale))
            p_m2 = (int(ox + maj_u[0] * hl * scale), int(oy - maj_u[1] * hl * scale))
            cv2.line(p3, p_m1, p_m2, (255, 220, 60), 2, cv2.LINE_AA)
            # 단축 / 그리퍼 닫힘축 (빨강)
            p_c1 = (int(ox - y_u[0] * hw * scale), int(oy + y_u[1] * hw * scale))
            p_c2 = (int(ox + y_u[0] * hw * scale), int(oy - y_u[1] * hw * scale))
            cv2.line(p3, p_c1, p_c2, (40, 60, 255), 3, cv2.LINE_AA)
            cv2.circle(p3, p_c1, 4, (40, 60, 255), -1)
            cv2.circle(p3, p_c2, 4, (40, 60, 255), -1)
        cv2.circle(p3, (ox, oy), 5, (0, 255, 255), -1)
        lbl3 = f"3) Base XY PCA: w={est.width_minor_m*100:.1f}cm L={est.length_major_m*100:.1f}cm z={est.z_surface_m*100:.1f}cm"
    else:
        lbl3 = "3) Base XY PCA (N/A)"
    cv2.rectangle(p3, (0, 0), (pw, 24), (20, 20, 20), -1)
    cv2.putText(p3, lbl3, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 235, 255), 1, cv2.LINE_AA)

    body = np.hstack([p1, p2, p3])
    bar_h = 22 * max(1, len(header_lines)) + 10
    banner = np.full((bar_h, body.shape[1], 3), (18, 22, 30), dtype=np.uint8)
    for i, line in enumerate(header_lines):
        cv2.putText(banner, line, (10, 20 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 248, 255), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, np.vstack([banner, body]))
    return out_path
