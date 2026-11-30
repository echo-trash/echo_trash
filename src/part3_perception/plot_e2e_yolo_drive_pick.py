"""captures/e2e_yolo_drive_pick_log.json 및 captures/e2e_frames/ 데이터를
1) 실제 카메라 RGB + YOLO 세그멘테이션 몽타주 PNG
2) 스텝별 점군 누적(PC vs GT) + 오차 추이 + Stage 4 파지 결과 PNG
로 자동 시각화합니다.

사용 예시:
  python3 src/part3_perception/plot_e2e_yolo_drive_pick.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None, help="실행별 출력 폴더 (미지정 시 기존 captures/ 사용)")
    args = parser.parse_args()

    if args.run_dir:
        run_dir = Path(args.run_dir)
        LOG_PATH = run_dir / "e2e_yolo_drive_pick_log.json"
        FRAMES_DIR = run_dir / "frames"
        OUT_DIR = run_dir
    else:
        LOG_PATH = REPO_ROOT / "captures" / "e2e_yolo_drive_pick_log.json"
        FRAMES_DIR = REPO_ROOT / "captures" / "e2e_frames"
        OUT_DIR = REPO_ROOT / "docs" / "images" / "perception_track_a"

    if not LOG_PATH.exists():
        print(f"Log not found: {LOG_PATH}")
        return
    data = json.loads(LOG_PATH.read_text(encoding="utf-8"))
    steps = data["steps"]
    pick = data.get("stage4_pick", {})
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) 카메라 RGB + YOLO 마스크 몽타주 (대표 4스텝: 시작, 첫 인식, 접근 중, 도착)
    det_steps = [s for s in steps if s["yolo_front_conf"] > 0 or s["yolo_wrist_conf"] > 0]
    chosen = []
    if steps:
        chosen.append(steps[0])
    if det_steps:
        chosen.append(det_steps[0])
        if len(det_steps) >= 3:
            chosen.append(det_steps[len(det_steps) // 2])
    if steps and steps[-1] not in chosen:
        chosen.append(steps[-1])
    # 중복 제거
    seen = set()
    uniq = []
    for s in chosen:
        if s["step"] not in seen:
            seen.add(s["step"])
            uniq.append(s)

    if uniq:
        n = len(uniq)
        fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 6.2), dpi=130)
        if n == 1:
            axes = np.array([[axes[0]], [axes[1]]])
        for col, s in enumerate(uniq):
            idx = s["step"]
            f_img = cv2.imread(str(FRAMES_DIR / f"step_{idx:02d}_front.png"))
            w_img = cv2.imread(str(FRAMES_DIR / f"step_{idx:02d}_wrist.png"))
            if f_img is not None:
                axes[0, col].imshow(cv2.cvtColor(f_img, cv2.COLOR_BGR2RGB))
            axes[0, col].set_title(f"Step {idx} Front (d={s['true_dist_m']:.2f}m)\n{s['state']}", fontsize=9)
            axes[0, col].axis("off")

            if w_img is not None:
                axes[1, col].imshow(cv2.cvtColor(w_img, cv2.COLOR_BGR2RGB))
            axes[1, col].set_title(f"Step {idx} Wrist D455 (pts={s['pc_n_pts']})", fontsize=9)
            axes[1, col].axis("off")

        fig.suptitle("Corridor E2E: Front & Wrist Camera RGB + YOLOv8n-seg v2", fontsize=12, fontweight="bold")
        fig.tight_layout()
        out1 = OUT_DIR / "07_e2e_yolo_camera_montage.png"
        fig.savefig(out1)
        plt.close(fig)
        print(f"Saved -> {out1}")

    # 2) 스텝별 누적 점군(PC vs GT) XY/XZ 투영 + 오차 추이 + 파지 결과
    valid_err = [s for s in steps if s.get("dXYZ_cm") is not None]
    fig = plt.figure(figsize=(16, 9), dpi=135)

    # 상단 좌: 위치 오차 추이
    ax1 = fig.add_subplot(2, 3, 1)
    if valid_err:
        ds = [s["true_dist_m"] for s in valid_err]
        dx = [s["dXYZ_cm"][0] for s in valid_err]
        dy = [s["dXYZ_cm"][1] for s in valid_err]
        dz = [s["dXYZ_cm"][2] for s in valid_err]
        ax1.plot(ds, dx, "o-", label="dX (depth)")
        ax1.plot(ds, dy, "s-", label="dY (lateral)")
        ax1.plot(ds, dz, "^-", label="dZ (height)")
        ax1.axhline(0, color="gray", ls="--", lw=1)
        ax1.invert_xaxis()
        ax1.legend(fontsize=8)
    ax1.set_title("1. YOLO+Depth vs GT Error (cm)")
    ax1.set_xlabel("True Distance to Bag (m)")
    ax1.set_ylabel("Error (cm)")
    ax1.grid(True, alpha=0.3)

    # 상단 중: 주행 속도 & AMR 위치 추이
    ax2 = fig.add_subplot(2, 3, 2)
    ts = [s["sim_t"] for s in steps]
    xs = [s["amr_x_m"] for s in steps]
    gs = [s["goal_x_m"] for s in steps]
    vs = [s["vx_cmd"] for s in steps]
    ax2.plot(ts, xs, "o-", label="AMR X (m)")
    ax2.plot(ts, gs, "--", label="Goal X (m)")
    ax2.set_xlabel("Sim Time (s)")
    ax2.set_ylabel("World X (m)")
    ax2.set_title("2. Velocity-Driven Approach & Re-Targeting")
    ax2.grid(True, alpha=0.3)
    ax2b = ax2.twinx()
    ax2b.step(ts, vs, where="post", color="orange", alpha=0.7, label="vx (m/s)")
    ax2b.set_ylabel("Linear Vel (m/s)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")

    # 상단 우: Stage 4 파지/리프트 요약 텍스트 카드
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.axis("off")
    lines = [
        "3. Stage 4 Grasp Planning & Physical Lift",
        "-" * 42,
        f"Raw Cands : {pick.get('raw_cands', 'N/A')} -> Safe : {pick.get('safe_cands', 'N/A')}",
        f"IK Solved : {pick.get('ik_ok', False)} (cand #{pick.get('cand_idx', '-')})",
        f"Pre-Score : {pick.get('pre_score', '-')}, Clear: {pick.get('clearance_m', '-')} m",
        f"TCP Grasp : {pick.get('tcp_grasp_base', '-')}",
        f"Hover IK  : {pick.get('hover_base', '-')}",
        f"Pre IK    : {pick.get('pre_base', '-')}",
        f"Grasp IK  : {pick.get('grasp_base', '-')}",
        f"Lift IK   : {pick.get('lift_base', '-')}",
        f"IK Err(m) : {pick.get('ik_err_m', '-')}",
        "-" * 42,
        f"Bag Z Before : {pick.get('bag_z_before_m', '-')} m",
        f"Bag Z After  : {pick.get('bag_z_after_m', '-')} m",
        f"Lift Delta Z : {pick.get('bag_lift_delta_z_m', '-')} m",
        f"PHYSICAL LIFT: {'PASS' if pick.get('physical_lift_success') else 'CHECK'}",
    ]
    ax3.text(0.03, 0.96, "\n".join(lines), va="top", family="monospace", fontsize=9.5,
             bbox=dict(boxstyle="round", facecolor="#f4f7fb", edgecolor="#88aacc"))

    # 하단 3개: 초기 인식 / 중간 접근 / 최종 도착 시점의 PC vs GT 점군 오버레이 (Top-Down X-Y)
    pc_steps = [s for s in steps if s["pc_n_pts"] > 0]
    pick3 = []
    if pc_steps:
        pick3 = [pc_steps[0], pc_steps[len(pc_steps) // 2], pc_steps[-1]]
    for k in range(3):
        ax = fig.add_subplot(2, 3, 4 + k)
        if k < len(pick3):
            s = pick3[k]
            npz_p = FRAMES_DIR / f"step_{s['step']:02d}_pc.npz"
            if npz_p.exists():
                npz = np.load(npz_p)
                gt_p = npz["gt_pts"]
                pc_p = npz["pc_pts"]
                if len(gt_p):
                    ax.scatter(gt_p[:, 0], gt_p[:, 1], s=8, c="#cccccc", alpha=0.6, label=f"GT ({len(gt_p)})")
                if len(pc_p):
                    ax.scatter(pc_p[:, 0], pc_p[:, 1], s=14, c="#1f77b4", alpha=0.85, label=f"YOLO+Depth PC ({len(pc_p)})")
                if s.get("gt_eval"):
                    gt_t = s["gt_eval"]["tgt"]
                    ax.scatter([gt_t[0]], [gt_t[1]], s=90, c="red", marker="x", lw=2, label="GT Target")
                if s.get("pc_eval"):
                    pc_t = s["pc_eval"]["tgt"]
                    ax.scatter([pc_t[0]], [pc_t[1]], s=90, c="lime", edgecolors="black", marker="*", label="PC Target")
                ax.set_aspect("equal", adjustable="box")
                ax.legend(fontsize=7.5, loc="upper right")
            ax.set_title(f"Step {s['step']} (d={s['true_dist_m']:.2f}m, v={s['views']})\ndXYZ={s.get('dXYZ_cm')}")
            ax.set_xlabel("base_link X (m)")
            ax.set_ylabel("base_link Y (m)")
            ax.grid(True, alpha=0.3)
        else:
            ax.axis("off")

    fig.suptitle("Corridor E2E: Accumulated Point Cloud vs GT & Physical Grasp Report", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out2 = OUT_DIR / "08_e2e_pointcloud_and_pick_report.png"
    fig.savefig(out2)
    plt.close(fig)
    print(f"Saved -> {out2}")

    # 3) Active Scan 4-포즈별 점군 누적 변화 및 오차 시각화 (09_active_scan_evolution.png)
    active_scan = data.get("active_scan") or []
    if active_scan:
        n_s = len(active_scan)
        fig, axes = plt.subplots(2, n_s, figsize=(4.2 * n_s, 7.2), dpi=135)
        if n_s == 1:
            axes = np.array([[axes[0]], [axes[1]]])
        for col, sc in enumerate(active_scan):
            pname = sc["pose"]
            img_p = FRAMES_DIR / f"scan_{pname}_wrist_yolo.png"
            if img_p.exists():
                im = cv2.imread(str(img_p))
                axes[0, col].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            axes[0, col].set_title(f"{pname} (conf={sc.get('yolo_conf', 0):.2f})\nviews={sc.get('accum_views', 0)}, pts={sc.get('n_pts', 0)}", fontsize=9.5)
            axes[0, col].axis("off")

            ax = axes[1, col]
            npz_p = FRAMES_DIR / f"scan_{pname}_pc.npz"
            if npz_p.exists():
                z = np.load(npz_p)
                gt_p, pc_p = z["gt_pts"], z["pc_pts"]
                if len(gt_p):
                    ax.scatter(gt_p[:, 0], gt_p[:, 1], s=8, c="#cccccc", alpha=0.6, label=f"GT ({len(gt_p)})")
                if len(pc_p):
                    ax.scatter(pc_p[:, 0], pc_p[:, 1], s=14, c="#1f77b4", alpha=0.85, label=f"PC ({len(pc_p)})")
                ax.set_aspect("equal", adjustable="box")
                ax.legend(fontsize=7.5, loc="upper right")
            ax.set_title(f"dXYZ={sc.get('dXYZ_cm')} cm\nW={sc.get('pc_w_cm')}/{sc.get('gt_w_cm')} cm", fontsize=9)
            ax.set_xlabel("base_link X (m)")
            ax.set_ylabel("base_link Y (m)")
            ax.grid(True, alpha=0.3)

        fig.suptitle("Wrist D455 4-Pose Active Scan: Per-Pose RGB+YOLO & Accumulated Point Cloud vs GT", fontsize=12, fontweight="bold")
        fig.tight_layout()
        out3 = OUT_DIR / "09_active_scan_evolution.png"
        fig.savefig(out3)
        plt.close(fig)
        print(f"Saved -> {out3}")


if __name__ == "__main__":
    main()
