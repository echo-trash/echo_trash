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


def save_kinematics_plan_report(
    out_path: str,
    kin,
    robot_cfg,
    T_base_arm0: np.ndarray,
    plan,
    pts_base: Optional[np.ndarray] = None,
    title: str = "",
) -> str:
    """측면(XZ) + 평면(XY) 팔 링크 스켈레톤, 차체·상판 충돌 박스, TCP 경로 및 IK 후보 로그 시각화."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except Exception:
        return ""

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=120, gridspec_kw={"width_ratios": [1.2, 1.0, 1.05]})
    ax_xz, ax_xy, ax_tbl = axes

    def _fk_pts(q):
        Ts = kin.fk_links(T_base_arm0, q)
        p_links = np.array([T[:3, 3] for T in Ts], dtype=np.float64)
        T_h = Ts[-1]
        p_tcp = T_h[:3, 3] + T_h[:3, :3] @ kin.tcp_in_housing
        return np.vstack([p_links, p_tcp.reshape(1, 3)])

    # 1) 측면(XZ): 차체 + 2-박스 상판 + 바닥 + 점군 + 팔 스켈레톤
    for (bmin, bmax), col_b, lbl_b in (
        ((robot_cfg.chassis_aabb_min, robot_cfg.chassis_aabb_max), "#475569", "Chassis"),
        ((robot_cfg.stand_box1_min, robot_cfg.stand_box1_max), "#64748b", "Stand"),
        ((robot_cfg.stand_box2_min, robot_cfg.stand_box2_max), "#94a3b8", "Controller"),
    ):
        ax_xz.add_patch(Rectangle((bmin[0], bmin[2]), bmax[0] - bmin[0], bmax[2] - bmin[2],
                                  facecolor=col_b, alpha=0.45, edgecolor="#1e293b", lw=1.2, label=lbl_b))
    ax_xz.axhline(0.0, color="#0f172a", lw=1.5, ls="--", label="Floor (z=0)")

    if pts_base is not None and len(pts_base) > 0:
        pb = np.asarray(pts_base, dtype=np.float64)
        st_p = max(1, len(pb) // 600)
        ax_xz.scatter(pb[::st_p, 0], pb[::st_p, 2], s=4, c="#22c55e", alpha=0.35, label="Bag 3D pts")
        ax_xy.scatter(pb[::st_p, 0], pb[::st_p, 1], s=4, c="#22c55e", alpha=0.35, label="Bag 3D pts")

    # 2) 평면(XY): 차체 + 상판
    for (bmin, bmax), col_b in (
        ((robot_cfg.chassis_aabb_min, robot_cfg.chassis_aabb_max), "#475569"),
        ((robot_cfg.stand_box1_min, robot_cfg.stand_box1_max), "#64748b"),
    ):
        ax_xy.add_patch(Rectangle((bmin[0], bmin[1]), bmax[0] - bmin[0], bmax[1] - bmin[1],
                                  facecolor=col_b, alpha=0.40, edgecolor="#1e293b", lw=1.2))

    if plan is not None and plan.ok:
        for q_pose, col_l, ls_l, name_l in (
            (plan.q_pre, "#3b82f6", "--", "PRE_GRASP"),
            (plan.q_grasp, "#ef4444", "-", "GRASP"),
            (plan.q_lift_path[-1] if plan.q_lift_path else None, "#a855f7", "-.", "LIFT_END"),
        ):
            if q_pose is None:
                continue
            pts_k = _fk_pts(q_pose)
            ax_xz.plot(pts_k[:, 0], pts_k[:, 2], color=col_l, ls=ls_l, lw=2.2, marker="o", ms=3.5, label=name_l)
            ax_xy.plot(pts_k[:, 0], pts_k[:, 1], color=col_l, ls=ls_l, lw=2.0, marker="o", ms=3.0, label=name_l)

        # 하강/인양 TCP 궤적
        if plan.q_descend_path:
            tcp_d = np.array([_fk_pts(q)[-1] for q in plan.q_descend_path])
            ax_xz.plot(tcp_d[:, 0], tcp_d[:, 2], color="#f59e0b", lw=2.8, label="Descend TCP")
            ax_xy.plot(tcp_d[:, 0], tcp_d[:, 1], color="#f59e0b", lw=2.5)
        if plan.q_lift_path:
            tcp_l = np.array([_fk_pts(q)[-1] for q in plan.q_lift_path])
            ax_xz.plot(tcp_l[:, 0], tcp_l[:, 2], color="#10b981", lw=2.4, ls=":", label="Lift TCP")

    ax_xz.set_title("1) Side View (Base XZ): Arm Skeleton & Clearance", fontsize=10, fontweight="bold")
    ax_xz.set_xlabel("X (m)"); ax_xz.set_ylabel("Z (m)")
    ax_xz.set_xlim(-0.50, 1.15); ax_xz.set_ylim(-0.08, 1.35)
    ax_xz.grid(True, alpha=0.3); ax_xz.set_aspect("equal", adjustable="box")
    ax_xz.legend(loc="upper left", fontsize=7, ncol=2)

    ax_xy.set_title("2) Top View (Base XY): Approach Footprint", fontsize=10, fontweight="bold")
    ax_xy.set_xlabel("X (m)"); ax_xy.set_ylabel("Y (m)")
    ax_xy.set_xlim(-0.50, 1.10); ax_xy.set_ylim(-0.65, 0.65)
    ax_xy.grid(True, alpha=0.3); ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.legend(loc="upper left", fontsize=7)

    # 3) IK 후보 탐색 스코어카드
    ax_tbl.axis("off")
    ax_tbl.set_title("3) IK Candidate Search Scorecard", fontsize=10, fontweight="bold")
    cands = getattr(plan, "candidate_log", None) or []
    lines = []
    if plan is not None:
        lines.append(f"Selected: {plan.used_strategy} @ {plan.used_pitch_deg:.1f} deg")
        lines.append(f"Status  : {'PASS' if plan.ok else 'FAIL'} ({plan.reason})")
        lines.append(f"Min Clr : {plan.min_clearance_m*100:.2f} cm | Max LatDev: {plan.max_lateral_dev_m*1000:.2f} mm")
        lines.append("-" * 46)
    lines.append(f"{'#':>2} {'Strategy':<13} {'Pitch':>5} {'Res':>4} {'Clr(cm)':>7} {'ms':>5}  Reason")
    for idx_c, c in enumerate(cands[:12], start=1):
        res_s = "OK" if c.get("ok") else "NO"
        lines.append(
            f"{idx_c:>2} {str(c.get('strategy','')):<13} {c.get('pitch_deg',0):>5.1f} {res_s:>4} "
            f"{c.get('clr_cm',-99):>7.1f} {c.get('ms',0):>5.1f}  {str(c.get('reason',''))[:18]}"
        )
    ax_tbl.text(
        0.02, 0.96, "\n".join(lines), transform=ax_tbl.transAxes,
        va="top", ha="left", family="monospace", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def save_execution_timeseries_report(
    out_path: str,
    telemetry: List[dict],
    title: str = "",
    early_contact_n: float = 12.0,
    target_force_n: float = 85.0,
) -> str:
    """실행 시계열 3단 프로파일: TCP 높이 Z(t) | 좌/우 접촉력 F(t) | 그리퍼 슬라이드 cmd vs act(t)."""
    if not telemetry:
        return ""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return ""

    t_idx = np.arange(len(telemetry))
    tcp_z = np.array([row.get("tcp_z", np.nan) for row in telemetry], dtype=np.float64)
    f_neg = np.array([row.get("f_neg", 0.0) for row in telemetry], dtype=np.float64)
    f_pos = np.array([row.get("f_pos", 0.0) for row in telemetry], dtype=np.float64)
    s_cmd = np.array([row.get("s_cmd_cm", 0.0) for row in telemetry], dtype=np.float64)
    s_neg = np.array([row.get("s_neg_cm", 0.0) for row in telemetry], dtype=np.float64)
    s_pos = np.array([row.get("s_pos_cm", 0.0) for row in telemetry], dtype=np.float64)
    phases = [str(row.get("phase", "")) for row in telemetry]

    # 페이즈 전환 구간 계산
    spans = []
    cur_p, st_i = phases[0], 0
    for i, ph in enumerate(phases):
        if ph != cur_p:
            spans.append((st_i, i, cur_p))
            cur_p, st_i = ph, i
    spans.append((st_i, len(phases) - 1, cur_p))

    phase_colors = {
        "PRE_GRASP": "#e0f2fe", "DESCEND": "#fef3c7", "GRASP": "#fee2e2",
        "LIFT": "#dcfce7", "CARRY": "#f3e8ff", "DROP": "#e2e8f0",
    }

    fig, axes = plt.subplots(3, 1, figsize=(12.5, 7.6), sharex=True, dpi=120)
    for ax in axes:
        for s0, s1, ph in spans:
            ax.axvspan(s0, s1, color=phase_colors.get(ph, "#f8fafc"), alpha=0.55)
        ax.grid(True, alpha=0.3)

    # Row 1: TCP Z(t)
    axes[0].plot(t_idx, tcp_z, color="#2563eb", lw=2.0, label="TCP Z (base_link, m)")
    axes[0].axhline(0.83, color="#64748b", ls="--", lw=1.2, label="Tray Rim (0.83m)")
    axes[0].set_ylabel("TCP Z (m)"); axes[0].legend(loc="upper left", fontsize=8)
    for s0, s1, ph in spans:
        if s1 - s0 >= 3:
            axes[0].text(0.5 * (s0 + s1), 0.96, ph, transform=axes[0].get_xaxis_transform(),
                         ha="center", va="top", fontsize=7.5, fontweight="bold", color="#334155")

    # Row 2: Contact Forces
    axes[1].plot(t_idx, f_neg, color="#ef4444", lw=1.8, label="FingerNeg Force (N)")
    axes[1].plot(t_idx, f_pos, color="#f97316", lw=1.8, label="FingerPos Force (N)")
    axes[1].axhline(early_contact_n, color="#eab308", ls=":", lw=1.3, label=f"Early Stop ({early_contact_n:.0f}N)")
    axes[1].axhline(target_force_n, color="#dc2626", ls="--", lw=1.3, label=f"Target Grasp ({target_force_n:.0f}N)")
    axes[1].set_ylabel("Contact Force (N)"); axes[1].legend(loc="upper left", fontsize=8, ncol=2)

    # Row 3: Gripper Slides
    axes[2].plot(t_idx, s_cmd, color="#0f172a", ls="--", lw=1.8, label="Slide Cmd (cm)")
    axes[2].plot(t_idx, s_neg, color="#10b981", lw=1.8, label="FingerNeg Act (cm)")
    axes[2].plot(t_idx, np.abs(s_pos), color="#06b6d4", lw=1.8, label="|FingerPos Act| (cm)")
    axes[2].set_ylabel("Gripper Slide (cm)"); axes[2].set_xlabel("Control Sample Step")
    axes[2].legend(loc="upper left", fontsize=8, ncol=3)

    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
