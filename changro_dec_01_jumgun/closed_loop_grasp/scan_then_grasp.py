"""손목 카메라 3면 스캔(정면·좌측·우측) → 표면 융합 분석 → 파지 위치 선정 → 한 번에 파지 (재시도 없음).

흐름
  1) 대기 자세에서 첫 관측 → 봉투 앞면 실루엣으로 '봉투 금지 구역'(관측 범위 + 여유, 뒤쪽은 벽까지) 설정
  2) 정면/좌측/우측 시점 후보(방위·고각·거리·카메라 롤 조합)를 IK 로 풀고,
     대기 자세 ↔ 시점 관절 경로 전체에서 팔 링크·그리퍼가 봉투 금지 구역·벽·차체·바닥과 SCAN_CLEAR_M 이상 떨어진 것만 채택
  3) 시점마다 이동 → 관측을 같은 월드 모델(M1)에 누적 → 대기 자세 복귀
  4) 융합된 표면으로 가설(M2: 중심·높이·방향별 폭) → 후보(M3) → 평가(M4, 벽 포함) → IK(M5) 표 출력
  5) 실행기(M6)로 max_retries=0 한 번만 파지. 실패하면 타임라인 Stop → Play

사용:
  python3 src/part3_perception/closed_loop_grasp/scan_then_grasp.py --host 10.10.0.1 --remote-repo /home/rokey/echo_trash_closedloop
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_PART3_DIR = Path(__file__).resolve().parents[1]
if str(_PART3_DIR) not in sys.path:
    sys.path.insert(0, str(_PART3_DIR))

from closed_loop_grasp.config import GraspSystemConfig
from closed_loop_grasp.evaluator import _aabb_min_clearance
from closed_loop_grasp.executor import ClosedLoopGraspExecutor
from closed_loop_grasp.isaac_adapter import (
    IsaacAmrBaseController,
    IsaacArmActuator,
    IsaacObservationSource,
    IsaacRemoteSession,
    ReplicatorMaskProvider,
)
from closed_loop_grasp.kinematics import KinematicsVerifier, ReachabilityMap
from closed_loop_grasp.replay_log import AttemptLogger, ObservationRecorder
from closed_loop_grasp.run_isaac_closed_loop import _install_candidate_report

# ---------------------------------------------------------------- 스캔 파라미터
SCAN_CLEAR_M = 0.04            # 스캔 이동 중 팔·그리퍼 ↔ 봉투 금지 구역/벽 최소 이격
BODY_CLEAR_M = 0.02            # 차체·받침대 최소 이격
FLOOR_CLEAR_M = 0.05           # 그리퍼 최저점 바닥 여유
BAG_KEEPOUT_PAD_M = 0.04       # 관측된 봉투 범위 바깥 여유
SCAN_GRIPPER_W_M = 0.10        # 스캔 중 그리퍼 폭 (오므려 부피 축소)
PATH_STEPS = 24                # 관절 경로 검사 샘플 수
# 시점 후보: 방위(봉투 → 카메라 방향, 0° = 로봇 쪽 -x, +90° = 좌측 +y), 고각, 거리, 롤
VIEWS = {
    "front": [0, -10, 10],
    "left": [90, 80, 70, 60, 50, 40],
    "right": [-90, -80, -70, -60, -50, -40],
    "back": [180, 160, -160, 140, -140, 120, -120],   # 벽이 없을 때만 가능 (못 찍어도 파지는 진행)
}
VIEWS = {"front_low": [0, -15, 15], **VIEWS}      # 로봇 쪽 앞면을 낮게 정면으로 (먼저 찍음)
VIEW_ELEV_DEG = {"front_low": [20, 28, 36]}        # 시점별 고각 (없으면 ELEV_DEG)
VIEW_DIST_M = {"front_low": [0.50, 0.58, 0.65]}
REQUIRED_VIEWS = ("front", "left", "right")
AMR_FRONT_CAM = "base_link/camera_link/front_camera"   # 차체 전방 깊이 카메라 (arm_root 기준)
ELEV_DEG = [45, 58, 70, 80]          # 옆면은 위에서 비스듬히 내려다봐야 팔이 닿음
DIST_M = [0.55, 0.65, 0.75]          # 카메라 앞으로 손가락이 ~0.25 m 튀어나오므로 너무 가까우면 손가락이 봉투에 닿음
ROLL_DEG = [0, 90, -90, 180]


def look_at_optical(cam_pos: np.ndarray, target: np.ndarray, roll_deg: float) -> np.ndarray:
    """카메라 광학 프레임(z 전방, x 오른쪽, y 아래) 포즈. roll 은 시선축 회전."""
    z = target - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([0.0, -1.0, 0.0])
    y = np.cross(z, x)
    r = math.radians(roll_deg)
    x, y = math.cos(r) * x + math.sin(r) * y, -math.sin(r) * x + math.cos(r) * y
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, cam_pos
    return T


def obs_surface_points(obs, voxel_m: float = 0.01) -> np.ndarray:
    """관측 1장(마스크된 Depth) → base_link 표면 점 (1 cm 복셀 다운샘플)."""
    m = obs.mask & np.isfinite(obs.depth_m) & (obs.depth_m > 0.15)
    v, u = np.nonzero(m)
    z = obs.depth_m[v, u]
    k = obs.intrinsics
    pc = np.stack([(u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z], axis=1)
    pb = pc @ obs.T_base_cam[:3, :3].T + obs.T_base_cam[:3, 3]
    if len(pb) == 0:
        return pb
    _, keep = np.unique(np.floor(pb / voxel_m).astype(np.int64), axis=0, return_index=True)
    return pb[keep]


def view_coverage(view_pts: dict, match_m: float = 0.015):
    """시점별 표면 점 → 합친 점 + 점마다 '몇 개 시점이 이 근처 표면을 봤는지' (시점 겹침)."""
    from scipy.spatial import cKDTree

    names = [n for n, p in view_pts.items() if len(p)]
    allp = np.vstack([view_pts[n] for n in names])
    counts = np.zeros(len(allp), dtype=int)
    for n in names:
        d, _ = cKDTree(view_pts[n]).query(allp, k=1)
        counts += (d <= match_m).astype(int)
    return allp, counts, len(names)


OVERLAP_COLORS = {1: (0.90, 0.25, 0.25), 2: (0.95, 0.80, 0.20), 3: (0.25, 0.80, 0.35)}   # 본 시점 수: 1 빨강 / 2 노랑 / 3개 이상 초록


def show_analysis(session, out: Path, pts, counts, view_pts, top, wall_boxes) -> None:
    """표면 분석 색 표시: Isaac 뷰포트(debug draw) + surface_analysis.png.
    표면 점 = 시점 겹침 수 색, 파지 후보 = TCP(자홍) + 양 손가락 접촉점을 잇는 닫힘선(1위 하늘색, 2~3위 회색)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
    cols = np.array([OVERLAP_COLORS[int(min(3, max(1, c)))] for c in counts])
    lines = []
    for i, sg in enumerate(top):
        g = sg.grasp
        w = g.pre_open_width_m
        lines.append((g.tcp_grasp_base - 0.5 * w * g.closing_axis, g.tcp_grasp_base + 0.5 * w * g.closing_axis, i))
    # --- Isaac 뷰포트
    sel = np.random.default_rng(0).choice(len(pts), min(len(pts), 700), replace=False)
    pts_l = [tuple(round(float(v), 4) for v in q) for q in pts[sel]]
    cols = cols[sel]
    code = f"""
import numpy as np, omni.usd
from pxr import UsdGeom
from isaacsim.util.debug_draw import _debug_draw
dd = _debug_draw.acquire_debug_draw_interface(); dd.clear_points(); dd.clear_lines()
_st = omni.usd.get_context().get_stage()
Twb = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(_st.GetPrimAtPath('/World/arm_amr/base_link')), dtype=float).T
W = lambda q: tuple((Twb[:3, :3] @ np.array(q) + Twb[:3, 3]).tolist())   # base_link → 월드
pts = [W(q) for q in {pts_l}]
cols = {[tuple(c) + (1.0,) for c in cols.tolist()]}
dd.draw_points(pts, cols, [6] * len(pts))
L = [(W(a), W(b), i) for a, b, i in {[(tuple(map(float, a)), tuple(map(float, b)), i) for a, b, i in lines]}]
dd.draw_lines([a for a, b, i in L], [b for a, b, i in L], [(0.2, 0.85, 1.0, 1.0) if i == 0 else (0.6, 0.6, 0.6, 1.0) for a, b, i in L], [6 if i == 0 else 3 for a, b, i in L])
T = [W(q) for q in {[tuple(map(float, sg.grasp.tcp_grasp_base)) for sg in top[:1]]}]
dd.draw_points(T, [(1.0, 0.2, 1.0, 1.0)] * len(T), [16] * len(T))
print("drawn", len(pts), "points,", len(L), "grasp lines")
"""
    try:
        print("[Viz] " + session.run_code(code).splitlines()[-1])
    except Exception as e:  # 시각화 실패는 파지에 영향 없음
        print(f"[Viz] Isaac 표시 실패: {e}")
    # --- 봉투를 비추는 뷰포트 캡처
    if len(pts):
        c = pts.mean(axis=0)
        try:
            session.run_code(f"""
import numpy as np, omni.usd
from pxr import UsdGeom
from isaacsim.core.utils.viewports import set_camera_view
st = omni.usd.get_context().get_stage()
Twb = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath('/World/arm_amr/base_link')), dtype=float).T
cw = Twb[:3, :3] @ np.array({c.tolist()}) + Twb[:3, 3]
from omni.kit.viewport.utility import get_active_viewport
get_active_viewport().camera_path = '/OmniverseKit_Persp'
set_camera_view(eye=(cw + np.array([-0.55, -0.75, 0.55])).tolist(), target=cw.tolist(), camera_prim_path='/OmniverseKit_Persp')
print('cam')""")
            time.sleep(2.0)
            session.run_code("from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file; capture_viewport_to_file(get_active_viewport(), '/tmp/scan_grasp_view.png'); print('ok')")
            print("[Viz] 뷰포트 캡처: 원격 /tmp/scan_grasp_view.png")
        except Exception as e:
            print(f"[Viz] 뷰포트 캡처 실패: {e}")
    # --- PNG (위 / 옆 / 정면에서 본 그림)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for ax, (a, b, title) in zip(axes, ((0, 1, "위에서 (x–y)"), (0, 2, "옆에서 (x–z)"), (1, 2, "로봇 쪽에서 (y–z)"))):
        for k in (1, 2, 3):
            m = (counts >= 3) if k == 3 else (counts == k)
            ax.scatter(pts[m, a], pts[m, b], s=5, color=OVERLAP_COLORS[k], label=f"{k}개{' 이상' if k == 3 else ''} 시점이 본 표면 ({int(m.sum())})")
        for lo, hi in wall_boxes:
            if a == 0:
                ax.axvspan(lo[0], hi[0], color="0.55", alpha=0.45, label="벽")
        for p0, p1, i in lines:
            ax.plot([p0[a], p1[a]], [p0[b], p1[b]], color="#33c3ff" if i == 0 else "0.5", lw=3 if i == 0 else 1.5,
                    label="1위 파지: 손가락 닫힘선" if i == 0 else None)
        if top:
            t = top[0].grasp.tcp_grasp_base
            ax.scatter([t[a]], [t[b]], s=160, marker="*", color="#e040fb", zorder=5, label="1위 파지 중심(TCP)")
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("xyz"[a] + " (m)")
        ax.set_ylabel("xyz"[b] + " (m)")
        ax.grid(alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=6, fontsize=9)
    vp = {k: len(v) for k, v in view_pts.items()}
    fig.suptitle(f"손목·차체 카메라 다시점 스캔 표면 분석 — 시점별 점 {vp}, 색 = 겹쳐 본 시점 수", fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "surface_analysis.png", dpi=75)
    plt.close(fig)
    print(f"[Viz] 저장: {out / 'surface_analysis.png'}")


TSDF_DIR = Path.home() / "echo_trash_tsdf/src/part3_perception/tsdf_grasp"   # 방법 C 모듈 (feat/tsdf-antipodal-nbv worktree)
TSDF_TILTS_DEG = (0.0, 15.0, 30.0)   # Antipodal 파지마다 시험할 접근 기울기 (0 = 수직 하강, 로봇 쪽에서 비스듬히)


def plan_tsdf_antipodal(scan_obs, executor, verifier, cfg, wm, hyp, q_cur, out: Path):
    """방법 C: 스캔 관측 전부를 TSDF 로 융합(+visual hull) → 마주보는 법선 쌍(Antipodal) 파지 샘플링
    → 접근 기울기별 하우징 포즈로 변환 → M4 충돌 검사 → M5 IK. 반환 (verified, feasible)."""
    import dataclasses

    if str(TSDF_DIR) not in sys.path:
        sys.path.insert(0, str(TSDF_DIR))
    import pipeline as TP          # noqa: E402  (tsdf_grasp/pipeline.py)
    from tsdf import DepthView     # noqa: E402
    from closed_loop_grasp.types import GraspType

    sess = TP.TsdfGraspSession(voxel_size=0.005, trunc_m=0.015, robot_xy=np.zeros(2))
    for name, o in scan_obs:
        k = o.intrinsics
        info = sess.add_view(DepthView(depth=o.depth_m.astype(np.float32), fx=k.fx, fy=k.fy, cx=k.cx, cy=k.cy,
                                       T_world_cam=o.T_base_cam, convention="opencv", mask=o.mask.astype(bool)), name)
        print(f"[TSDF] {name}: 파지 후보 {info['n_grasps']}개, 최고 {info['best']['score'] if info['best'] else '-'}")
    ags = sess.grasps()
    print(f"[TSDF] Antipodal 파지 {len(ags)}개 (중심 추정 {np.round(sess.object_center(), 3).tolist()})")
    json.dump([a.as_dict() for a in ags], open(out / "tsdf_antipodal.json", "w"), ensure_ascii=False, indent=1)
    if not ags:
        return [], []
    # Antipodal 파지 → 하우징 포즈 후보 (감싸기: 완전 개구로 진입해 닫힘축 양쪽 접점을 잡음)
    cands, src = [], {}
    gid = 10000
    for ai, ag in enumerate(ags):
        to_bag = ag.center[:2] / max(1e-6, float(np.linalg.norm(ag.center[:2])))   # 로봇(원점) → 봉투 수평 방향
        th = float(np.arctan2(ag.closing_axis[1], ag.closing_axis[0]))
        for t in TSDF_TILTS_DEG:
            tr = np.radians(t)
            appr = np.array([to_bag[0] * np.sin(tr), to_bag[1] * np.sin(tr), -np.cos(tr)])
            pair = executor.cand_gen._make_pair(gid, gid, GraspType.ENVELOPE, ag.center.copy(), appr, ag.closing_axis.copy(),
                                                th, min(cfg.gripper.max_open_width_m, ag.opening_m), float(ag.rel_height))
            for g in pair:
                src[g.grasp_id] = (ai, t)
            cands += pair
            gid += 10
    # TSDF 가 폭을 따로 재므로 M2 폭 상한이 후보를 막지 않게 TSDF 폭으로 제한
    w_cap = max(a.width_hull_m for a in ags)
    hyp_t = dataclasses.replace(hyp, width_hi_m=np.minimum(hyp.width_hi_m, w_cap), width_lo_m=np.minimum(hyp.width_lo_m, w_cap))
    scored = executor.evaluator.evaluate_batch(cands, wm, hyp_t, reachability_score_fn=verifier.reachability_score)
    for sg in scored:   # Antipodal 품질(법선 정렬·관측 비율·높이)을 총점에 더함
        if sg.hard_reject_reason is None:
            ag = ags[src[sg.grasp.grasp_id][0]]
            sg.total_score += 3.0 * float(ag.score)
            sg.score_breakdown["antipodal"] = round(3.0 * float(ag.score), 3)
    scored.sort(key=lambda s: (s.hard_reject_reason is None, s.total_score), reverse=True)
    verified = verifier.verify_batch(scored, q_cur)
    feasible = [v for v in verified if v.ik_feasible]
    from collections import Counter
    print(f"[TSDF] 하우징 후보 {len(cands)}개 → M4 통과 {sum(s.hard_reject_reason is None for s in scored)}, IK 통과 {len(feasible)}, "
          f"탈락 {dict(Counter(s.hard_reject_reason for s in scored if s.hard_reject_reason))}")
    print(f"{'#':>2} {'AP#':>3} {'기울기':>5} {'점수':>6} {'중심 x,y,z (m)':>22} {'닫힘축':>14} {'폭추정cm':>7} {'법선정렬':>6} {'관측':>4} {'IK':>5}")
    for i, sg in enumerate(sorted(verified, key=lambda s: (bool(s.ik_feasible), s.total_score), reverse=True)[:10]):
        ai, t = src[sg.grasp.grasp_id]
        ag = ags[ai]
        c = ag.center
        print(f"{i+1:>2} {ai:>3} {t:>5.0f} {sg.total_score:>6.2f} {c[0]:>7.3f},{c[1]:>6.3f},{c[2]:>6.3f} "
              f"{np.round(ag.closing_axis[:2], 2).tolist()!s:>14} {ag.width_est_m*100:>7.1f} {ag.antipodal_cos:>6.2f} {ag.observed_frac:>4.1f} {str(sg.ik_feasible):>5}")
    return verified, feasible


def capture_amr_front(session, arm_root: str, bag_prim: str, obstacle_prims, w: int = 640, h: int = 480):
    """차체 전방 깊이 카메라로 1장 촬영 → Observation (마스크 = 봉투 주변 +3 cm, 장애물 제외). 팔은 안 움직임."""
    import base64
    import io

    from closed_loop_grasp.types import CameraIntrinsicsData, Observation

    cam = f"{arm_root}/{AMR_FRONT_CAM}"
    session.run_code(f"""
import builtins, omni.replicator.core as rep
rp = rep.create.render_product({cam!r}, ({w}, {h}))
a_d = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); a_d.attach([rp.path])
a_c = rep.AnnotatorRegistry.get_annotator("rgb"); a_c.attach([rp.path])
builtins._amrcam = (rp, a_d, a_c); print("rp")""")
    time.sleep(2.0)
    raw = session.run_code(f"""
import builtins, base64, io, json, numpy as np, omni.usd
from pxr import UsdGeom
rp, a_d, a_c = builtins._amrcam
st = omni.usd.get_context().get_stage(); xc = UsdGeom.XformCache()
d = np.asarray(a_d.get_data()).astype(np.float32); rgb = np.asarray(a_c.get_data())[..., :3].astype(np.uint8)
H, W = d.shape
c = UsdGeom.Camera(st.GetPrimAtPath({cam!r})); fx = W * c.GetFocalLengthAttr().Get() / c.GetHorizontalApertureAttr().Get(); fy = fx   # 정사각 픽셀
Twb = np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath({arm_root + "/base_link"!r})), dtype=float).T
Twc = np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath({cam!r})), dtype=float).T @ np.diag([1.0, -1.0, -1.0, 1.0])   # USD → 광학
Tbc = np.linalg.inv(Twb) @ Twc
us, vs = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float)); z = np.where(np.isfinite(d) & (d > 0.05) & (d < 4.0), d, 0.0)
pc = np.stack([(us - W / 2) * z / fx, (vs - H / 2) * z / fy, z], -1); pw = pc @ Twc[:3, :3].T + Twc[:3, 3]
bb = UsdGeom.BBoxCache(0, ["default"])
r = bb.ComputeWorldBound(st.GetPrimAtPath({bag_prim!r})).ComputeAlignedRange()
m = (z > 0) & np.all((pw >= np.array(r.GetMin()) - 0.03) & (pw <= np.array(r.GetMax()) + 0.03), -1) & (pw[..., 2] > 0.012)
for op in {list(obstacle_prims)!r}:
    pp = st.GetPrimAtPath(op)
    if pp.IsValid():
        ro = bb.ComputeWorldBound(pp).ComputeAlignedRange(); m &= ~np.all((pw >= np.array(ro.GetMin()) - 0.01) & (pw <= np.array(ro.GetMax()) + 0.01), -1)
buf = io.BytesIO(); np.savez_compressed(buf, d=d, m=m, rgb=rgb)
a_d.detach(); a_c.detach(); rp.destroy(); builtins._amrcam = None   # Stop 크래시 방지
print(json.dumps({{"T": Tbc.tolist(), "Twb": Twb.tolist(), "fx": fx, "fy": fy, "w": W, "h": H, "npz": base64.b64encode(buf.getvalue()).decode()}}))""")
    j = json.loads(raw.splitlines()[-1])
    z = np.load(io.BytesIO(base64.b64decode(j["npz"])))
    intr = CameraIntrinsicsData(fx=j["fx"], fy=j["fy"], cx=j["w"] / 2, cy=j["h"] / 2, width=j["w"], height=j["h"])
    return Observation(timestamp_s=time.time(), depth_m=z["d"].astype(np.float64), mask=z["m"].astype(bool), intrinsics=intr,
                       T_base_cam=np.array(j["T"]), joint_positions=np.zeros(6), rgb=z["rgb"], tf_timestamp_s=time.time(),
                       T_world_base=np.array(j["Twb"]), valid_pixel_ratio=1.0)


def _box_grid(lo, hi, n=3) -> np.ndarray:
    g = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    return np.array(np.meshgrid(*g, indexing="ij")).reshape(3, -1).T


class ScanSafety:
    """팔 링크 선분 + 그리퍼(하우징·오므린 손가락) 점들의 이격 검사."""

    def __init__(self, cfg: GraspSystemConfig, backend, keepouts):
        g = cfg.gripper
        self.cfg, self.backend, self.keepouts = cfg, backend, keepouts   # keepouts: [(lo, hi, 이름, 최소이격)]
        half = 0.5 * SCAN_GRIPPER_W_M + 0.03
        self.tool_pts = np.vstack([
            _box_grid(np.array(g.housing_obb_min), np.array(g.housing_obb_max)),
            _box_grid(np.array([g.finger_obb_min[0], -half, g.finger_obb_min[2]]), np.array([g.finger_obb_max[0], half, g.finger_obb_max[2]])),
        ])

    def points(self, q) -> np.ndarray:
        Ts = self.backend.fk(q)
        seg = []
        for i in range(2, len(Ts) - 1):          # link_2 ~ Housing 선분
            p0, p1 = Ts[i][:3, 3], Ts[i + 1][:3, 3]
            seg += [p0 + (p1 - p0) * a for a in (0.25, 0.5, 0.75, 1.0)]
        T_h = Ts[-1]
        tool = self.tool_pts @ T_h[:3, :3].T + T_h[:3, 3]
        return np.vstack([np.array(seg), tool]), len(seg)

    def check(self, q):
        """(통과 여부, 최소 이격, 가장 가까운 대상)"""
        pts, n_seg = self.points(q)
        tool = pts[n_seg:]
        if float(tool[:, 2].min()) < FLOOR_CLEAR_M:
            return False, float(tool[:, 2].min()), "floor"
        w = self.cfg.world
        worst = (1.0, "")
        c_ch = _aabb_min_clearance(pts, np.array(w.chassis_aabb_min), np.array(w.chassis_aabb_max))
        c_st = _aabb_min_clearance(pts[4:], np.array(w.stand_aabb_min), np.array(w.stand_aabb_max))   # 첫 링크 구간은 받침대 위에 장착
        if min(c_ch, c_st) < BODY_CLEAR_M:
            return False, min(c_ch, c_st), "chassis/stand"
        for lo, hi, name, need in self.keepouts:
            c = _aabb_min_clearance(pts, np.asarray(lo), np.asarray(hi))
            if c < need:
                return False, c, name
            worst = min(worst, (c, name))
        return True, worst[0], worst[1]

    def path_ok(self, q0, q1):
        for a in np.linspace(0.0, 1.0, PATH_STEPS):
            ok, c, who = self.check((1 - a) * q0 + a * q1)
            if not ok:
                return False, c, who
        return True, None, None


def main() -> int:
    ap = argparse.ArgumentParser(description="손목 카메라 3면 스캔 후 한 번 파지")
    ap.add_argument("--host", default="10.10.0.1")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--arm-root", default="/World/arm_amr")
    ap.add_argument("--bag-prim", default="/World/trash_bag")
    ap.add_argument("--obstacle-prims", default="/World/Wall")
    ap.add_argument("--rmap-cache", default=str(Path(__file__).resolve().parent / "rmap_cache.npz"))
    ap.add_argument("--record-dir", default="logs/scan_grasp")
    ap.add_argument("--planner", choices=("closedloop", "tsdf"), default="closedloop", help="파지점 계산: closedloop(M2~M4) 또는 tsdf(방법 C: TSDF+Antipodal)")
    ap.add_argument("--scan-only", action="store_true", help="스캔·분석·후보 표까지만 (파지 안 함)")
    ap.add_argument("--remote-repo", default="")
    args = ap.parse_args()
    out = Path(args.record_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = GraspSystemConfig()
    cfg.executor.max_retries = 0                 # 한 번만
    cfg.executor.commit_object_moved_check = False   # 진입은 마지막 계획대로 끝까지 (근접 가림 오판 방지)
    cfg.world.decay_half_life_s = 600.0          # 스캔 동안 앞서 본 표면이 사라지지 않게

    session = IsaacRemoteSession(host=args.host, port=args.port)
    # 씬을 새로 만든 뒤 이전 스테이지의 카메라 어노테이터가 재사용되지 않게 상태 초기화
    session.run_code("import builtins; builtins._clg = None; print('reset')")
    # 뷰포트: Top 등 → Perspective, 로봇과 봉투가 함께 보이는 대각선 시점
    session.run_code(
        "from omni.kit.viewport.utility import get_active_viewport\n"
        "from isaacsim.core.utils.viewports import set_camera_view\n"
        "vp = get_active_viewport(); vp.camera_path = '/OmniverseKit_Persp'\n"
        "set_camera_view(eye=[1.75, -1.85, 1.55], target=[0.40, 0.0, 0.40], camera_prim_path='/OmniverseKit_Persp')\n"
        "print('persp')"
    )
    backend = session.attach(arm_root=args.arm_root, bag_prim=args.bag_prim)
    rmap_path = Path(args.rmap_cache)
    rmap = ReachabilityMap.load(rmap_path) if rmap_path.exists() else ReachabilityMap.build(backend, cfg)
    if not rmap_path.exists():
        rmap.save(rmap_path)
    verifier = KinematicsVerifier(backend, cfg, rmap=rmap)
    obstacle_prims = [p.strip() for p in args.obstacle_prims.split(",") if p.strip()]
    recorder = ObservationRecorder(out / "obs_log")
    obs_src = IsaacObservationSource(session, ReplicatorMaskProvider(target_label="trash_bag"), recorder=recorder, cfg=cfg, obstacle_prims=obstacle_prims)
    arm, amr = IsaacArmActuator(session, cfg), IsaacAmrBaseController(session)

    # 장애물(벽) 위치를 먼저 받아 월드 모델 환경 레이어에 넣고 실행기 생성
    rec, obs_src.recorder = obs_src.recorder, None
    obs_src.get_observation()
    obs_src.recorder = rec
    executor = ClosedLoopGraspExecutor(cfg, obs_src, arm, amr, verifier, logger=AttemptLogger(out / "attempts.jsonl"))

    # ---------------- 1) 대기 자세 첫 관측 → 금지 구역
    arm.set_gripper_width(SCAN_GRIPPER_W_M)
    q_home = arm.get_joint_positions().copy()
    obs0 = obs_src.get_observation()
    scan_obs = [("home", obs0)]
    view_pts = {"front": obs_surface_points(obs0), "left": np.zeros((0, 3)), "right": np.zeros((0, 3)), "back": np.zeros((0, 3))}
    T_cam0 = obs0.T_base_cam.copy()
    T_h0 = backend.fk(q_home)[-1]
    T_h_cam = np.linalg.inv(T_h0) @ T_cam0            # 하우징 → 카메라(광학) 고정 변환
    wm, hyp = executor._observe_once()
    view_pts["amr_front"] = np.zeros((0, 3))
    try:
        obs_amr = capture_amr_front(session, args.arm_root, args.bag_prim, obstacle_prims)
        obs_amr.timestamp_s = obs_amr.tf_timestamp_s = float(wm.timestamp_s)   # 시뮬 시각 기준으로 맞춤 (감쇠 계산)
        scan_obs.append(("amr_front", obs_amr))
        view_pts["amr_front"] = obs_surface_points(obs_amr)
        wm = executor.wm_builder.update(obs_amr)
        hyp = executor.hyp_estimator.estimate(wm)
        executor._last_wm, executor._last_hyp = wm, hyp
        print(f"[Scan] AMR 전방 카메라: 봉투 픽셀 {int(obs_amr.mask.sum())}, 표면 점 {len(view_pts['amr_front'])}")
    except Exception as e:
        print(f"[Scan] AMR 전방 카메라 촬영 실패 (건너뜀): {e}")
    P = wm.obj_points_base
    if len(P) < 50:
        print(f"[Scan] 대기 자세에서 봉투가 거의 안 보임 ({len(P)} 점) → 중단")
        return 1
    lo, hi = P.min(axis=0), P.max(axis=0)
    wall = cfg.world.obstacle_aabbs
    wall_front_x = min((b[0][0] for b in wall), default=lo[0] + 0.6)
    width_y = hi[1] - lo[1]
    target = np.array([lo[0] + 0.5 * width_y, 0.5 * (lo[1] + hi[1]), 0.45 * hi[2]])    # 둥근 단면 가정 중심, 몸통 중간 높이
    keep_lo = np.array([lo[0] - BAG_KEEPOUT_PAD_M, lo[1] - BAG_KEEPOUT_PAD_M, 0.0])
    keep_hi = np.array([wall_front_x, hi[1] + BAG_KEEPOUT_PAD_M, hi[2] + BAG_KEEPOUT_PAD_M])   # 안 보이는 뒤쪽은 벽까지 막음
    keepouts = [(keep_lo, keep_hi, "bag_keepout", SCAN_CLEAR_M)] + [(np.array(b[0]), np.array(b[1]), "wall", SCAN_CLEAR_M) for b in wall]
    print(f"[Scan] 첫 관측 {len(P)} 점, 범위 x {lo[0]:.3f}~{hi[0]:.3f} y {lo[1]:.3f}~{hi[1]:.3f} z ~{hi[2]:.3f}, 시선 중심 {np.round(target, 3).tolist()}")
    print(f"[Scan] 봉투 금지 구역 {np.round(keep_lo, 3).tolist()}~{np.round(keep_hi, 3).tolist()}, 벽 {len(wall)}개")
    safety = ScanSafety(cfg, backend, keepouts)
    ok0, c0, w0 = safety.check(q_home)
    print(f"[Scan] 대기 자세 안전 검사: {'통과' if ok0 else '실패'} (최소 이격 {c0:.3f} m / {w0})")

    # ---------------- 2) 시점 선택 + 3) 스캔
    report = {"keepout": [keep_lo.tolist(), keep_hi.tolist()], "views": {}}
    for name, azs in VIEWS.items():
        chosen = None
        tried = 0
        reasons = {}
        for az in azs:
            for el in VIEW_ELEV_DEG.get(name, ELEV_DEG):
                for d in VIEW_DIST_M.get(name, DIST_M):
                    a, e = math.radians(az), math.radians(el)
                    dir_xy = np.array([-math.cos(a), math.sin(a)])
                    cam = np.array([target[0] + d * math.cos(e) * dir_xy[0], target[1] + d * math.cos(e) * dir_xy[1], target[2] + d * math.sin(e)])
                    for roll in ROLL_DEG:
                        tried += 1
                        T_h_goal = look_at_optical(cam, target, roll) @ np.linalg.inv(T_h_cam)
                        q, ok, err = backend.ik(T_h_goal, q_home, iters=90)
                        if not ok or err > 0.01:
                            reasons["ik"] = reasons.get("ik", 0) + 1
                            continue
                        good, c, who = safety.check(q)
                        if not good:
                            reasons[who] = reasons.get(who, 0) + 1
                            continue
                        pok, pc, pwho = safety.path_ok(q_home, q)
                        if not pok:
                            reasons[f"path:{pwho}"] = reasons.get(f"path:{pwho}", 0) + 1
                            continue
                        chosen = dict(az=az, el=el, d=d, roll=roll, q=q, cam=cam, clear=c, near=who)
                        break
                    if chosen: break
                if chosen: break
            if chosen: break
        if not chosen:
            print(f"[Scan] {name}: 안전한 시점 없음 (시도 {tried}, 탈락 {reasons}) → 건너뜀")
            report["views"][name] = {"ok": False, "tried": tried, "reasons": reasons}
            continue
        print(f"[Scan] {name}: 방위 {chosen['az']}° 고각 {chosen['el']}° 거리 {chosen['d']} m 롤 {chosen['roll']}° "
              f"(최소 이격 {chosen['clear']:.3f} m / {chosen['near']}, 시도 {tried})")
        moved = arm.move_joints(chosen["q"], speed_scale=0.5)
        time.sleep(0.6)
        n_before = len(executor._last_wm.obj_points_base) if executor._last_wm is not None else 0
        obs_v = obs_src.get_observation()
        if obs_v is not None:
            scan_obs.append((name, obs_v))
            view_pts[name] = np.vstack([view_pts[name], obs_surface_points(obs_v)])
            wm = executor.wm_builder.update(obs_v)
            hyp = executor.hyp_estimator.estimate(wm)
            executor._last_wm, executor._last_hyp = wm, hyp
        print(f"[Scan]   이동 {'OK' if moved else '접촉 감지로 정지'}, 누적 표면 점 {n_before} → {len(wm.obj_points_base)}")
        report["views"][name] = {"ok": True, "moved": bool(moved), "az": chosen["az"], "el": chosen["el"], "d": chosen["d"],
                                 "roll": chosen["roll"], "cam_xyz": np.round(chosen["cam"], 3).tolist(),
                                 "min_clear_m": round(chosen["clear"], 3), "points_after": int(len(wm.obj_points_base))}
        arm.move_joints(q_home, speed_scale=0.5)
        if not moved:
            print("[Scan] 스캔 이동 중 접촉 → 파지 중단")
            json.dump(report, open(out / "scan_report.json", "w"), ensure_ascii=False, indent=1)
            return 1

    missing = [k for k, v in report["views"].items() if not v.get("ok") and k in REQUIRED_VIEWS]
    if missing:
        json.dump(report, open(out / "scan_report.json", "w"), ensure_ascii=False, indent=1)
        print(f"[Scan] {missing} 시점을 못 찍어 파지하지 않고 종료")
        return 1

    # ---------------- 4) 융합 표면 분석
    wm, hyp = executor._last_wm, executor._last_hyp
    P = wm.obj_points_base
    lo, hi = P.min(axis=0), P.max(axis=0)
    i_min = int(np.argmin(hyp.width_lo_m))
    print(f"\n[Surface] 융합 표면 {len(P)} 점, 범위 x {lo[0]:.3f}~{hi[0]:.3f} y {lo[1]:.3f}~{hi[1]:.3f} z ~{hi[2]:.3f}")
    print(f"[Surface] 가설: 중심 xy {np.round(hyp.center_xy, 3).tolist()} 높이 {hyp.height_m:.3f} m, 관측 비율 {hyp.observed_ratio:.2f}")
    print("[Surface] 닫는 방향별 폭 (하한~상한): " + ", ".join(
        f"{math.degrees(t):.0f}° {wl:.3f}~{wh:.3f}" for t, wl, wh in list(zip(hyp.thetas_rad, hyp.width_lo_m, hyp.width_hi_m))[::max(1, len(hyp.thetas_rad) // 6)]))
    print(f"[Surface] 가장 좁은 방향 {math.degrees(hyp.thetas_rad[i_min]):.0f}° ({hyp.width_lo_m[i_min]:.3f}~{hyp.width_hi_m[i_min]:.3f} m)")
    np.save(out / "fused_surface_points.npy", P)
    # 시점 겹침 커버리지 → 평가기(M4) 가점 입력
    cov_pts, cov_cnt, n_views = view_coverage(view_pts)
    executor.evaluator.set_view_coverage(cov_pts, cov_cnt, n_views)
    np.savez_compressed(out / "view_coverage.npz", points=cov_pts, counts=cov_cnt, **{f"view_{k}": v for k, v in view_pts.items()})
    hist = {int(k): int((cov_cnt == k).sum()) for k in range(1, n_views + 1)}
    print(f"[Surface] 시점별 점 수 {({k: len(v) for k, v in view_pts.items()})}, 겹침(본 시점 수→점 수) {hist}")
    report["surface"] = {"n": int(len(P)), "lo": lo.round(3).tolist(), "hi": hi.round(3).tolist(),
                         "center_xy": hyp.center_xy.round(3).tolist(), "height_m": round(float(hyp.height_m), 3)}
    json.dump(report, open(out / "scan_report.json", "w"), ensure_ascii=False, indent=1)

    # ---------------- 5) 후보 표 + 한 번 파지
    if args.planner == "tsdf":
        verified, feasible = plan_tsdf_antipodal(scan_obs, executor, verifier, cfg, wm, hyp, arm.get_joint_positions(), out)
        executor._plan_candidates = lambda *a, **k: (verified, feasible)   # 실행 중 재계획도 TSDF 결과 그대로 사용
    else:
        _install_candidate_report(executor, 12, out)
        verified, feasible = executor._plan_candidates(wm, hyp, arm.get_joint_positions(), float(wm.timestamp_s))
    show_analysis(session, out, cov_pts, cov_cnt, view_pts, feasible[:3], cfg.world.obstacle_aabbs)
    if feasible:
        b = feasible[0].score_breakdown
        print(f"[Plan] 1위: {feasible[0].grasp.grasp_type.value}, 벽 이격 {b.get('wall_clear_m')} m, 벽 직전 물림 {b.get('wall_backoff_m')} m, 겹침 가점 {b.get('view_overlap')}")
    if args.scan_only:
        return 0
    result = executor.run_cycle(dry_run=False)
    recorder.finalize(extra_meta={"host": args.host, "mode": "scan_then_grasp"})
    for ev in executor.trace:
        if ev["event"] in ("grasp_selected", "commit_enter", "gripper_closed", "verify_lift_checked", "recover_triggered", "lift_done"):
            print(f"  [Trace] {ev['stage']:14s} | {ev['event']} | { {k: v for k, v in ev.items() if k not in ('t', 'stage', 'event')} }")
    print(f"[Result] stage={result.stage.value}, success={result.success}, failure={result.failure_type.value}, msg={result.message}")
    if not result.success:
        session.run_code("import omni.timeline; omni.timeline.get_timeline_interface().stop()")
        time.sleep(2.0)
        session.run_code("import omni.timeline; omni.timeline.get_timeline_interface().play()")
        print("[Result] 실패 → 재시도 없이 Stop → Play 완료")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
