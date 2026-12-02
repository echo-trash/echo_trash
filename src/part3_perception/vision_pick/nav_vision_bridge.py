"""mission_runner.py(전체 시나리오)용 vision_pick 풀 알고리즘(인식 + 파지 + Tray 바구니 적재) 브리지.

- 지원 vp_mode (A/B 비교용):
  1) "pitch_fallback" (Track A - 초기 수직 PCA 재사용 + 3단계 접근각 완화, 베이스 재배치 없음)
  2) "pitch_rescan"   (Track A - 경사 진입각 채택 시 해당 각도에서 D455 재스캔·PCA 보정 후 재계획)
  3) "vertical_repos" (Track B - 수직 90° 고정 + M4 베이스 재배치)
- 모든 실행은 `captures/vision_pick/scenario_runs/<YYYYMMDD_HHMMSS>_<git_sha>_<vp_mode>/`에
  3-패널 리포트 이미지(RGB+Mask | Depth | XY 2D PCA), 파지 스냅샷, `results.json`, 누적 `history.csv`를 자동 저장한다.
"""

from __future__ import annotations

import csv
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402
from .report_viz import get_git_run_info, make_run_dir_name  # noqa: E402

HISTORY_FIELDS = [
    "timestamp",
    "git_sha",
    "git_subject",
    "run_id",
    "vp_mode",
    "door",
    "ok",
    "reason",
    "used_strategy",
    "used_pitch_deg",
    "repositioned",
    "rescan_applied",
    "rescan_delta_pos_cm",
    "rescan_delta_yaw_deg",
    "min_clr_cm",
    "grip_why",
    "forces_n",
    "lift_forces_n",
    "force_hold_steps",
    "drop_ik_ok",
    "drop_pitch_deg",
    "gt_pos_err_cm",
    "gt_bag_dz_cm",
    "gt_in_basket",
    "elapsed_s",
    "observe_img",
    "rescan_img",
    "grasp_img",
    "kin_img",
    "ts_img",
]


def _append_run_logs(
    run_dir: Path,
    git_sha: str,
    git_subject: str,
    vp_mode: str,
    door_name: str,
    payload: Dict[str, Any],
    elapsed_s: float,
) -> None:
    """실행 결과를 run_dir/results.json 및 scenario_runs/history.csv에 누적 기록."""
    run_dir.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record["git_sha"] = git_sha
    record["git_subject"] = git_subject
    record["run_id"] = run_dir.name
    record["vp_mode"] = vp_mode
    record["door"] = door_name
    record["elapsed_s"] = round(elapsed_s, 2)

    results_json = run_dir / "results.json"
    existing = []
    if results_json.is_file():
        try:
            existing = json.loads(results_json.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    existing.append(record)
    results_json.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    history_csv = run_dir.parent / "history.csv"
    write_hdr = not history_csv.is_file()
    with history_csv.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if write_hdr:
            w.writeheader()
        w.writerow({k: record.get(k, "") for k in HISTORY_FIELDS})


def run_full_vision_pick_and_load(
    host: str,
    port: int,
    door_name: str,
    slot_idx: int = 0,
    model_name: str = "v6",
    vp_mode: str = "pitch_fallback",
    run_dir: Optional[str] = None,
    on_live_line: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Isaac Sim 내부에서 vision_pick 풀 알고리즘(M1~M6)으로 파지 후 Tray AMR 바구니에 적재."""
    t_start = time.perf_counter()
    git_sha, git_subject = get_git_run_info(REPO_ROOT)
    model_map = {
        "v6": str(REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v6.pt"),
        "v2": str(REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v2.pt"),
    }
    model_path = model_map.get(model_name, model_name)
    repo_str = str(REPO_ROOT)

    if run_dir:
        out_dir = Path(run_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = REPO_ROOT / "captures" / "vision_pick" / "scenario_runs" / make_run_dir_name(ts, git_sha, vp_mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_str = str(out_dir)

    approach_mode = "vertical_only" if vp_mode == "vertical_repos" else vp_mode

    code = f"""
import builtins, importlib, json, os, shutil, site, sys, numpy as np
from dataclasses import replace
import omni.kit.app
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from pxr import UsdGeom

# 실행 중 설치된 site-packages(ultralytics 등) 자동 인식
_pyver = f"python{{sys.version_info.major}}.{{sys.version_info.minor}}"
for _sp_cand in (
    os.path.expanduser(f"~/isaacsim/kit/python/lib/{{_pyver}}/site-packages"),
    os.path.abspath(os.path.join(os.path.dirname(sys.executable), "python", "lib", _pyver, "site-packages")),
    os.path.abspath(os.path.join(os.path.dirname(sys.executable), "..", "lib", _pyver, "site-packages")),
):
    if os.path.isdir(_sp_cand) and _sp_cand not in sys.path:
        site.addsitedir(_sp_cand)
importlib.invalidate_caches()
if {repo_str!r} in sys.path:
    sys.path.remove({repo_str!r})
sys.path.insert(0, {repo_str!r})
# Isaac Sim(Kit)의 SourceFileLoader.path_stats 캐시가 구버전 .pyc를 재사용하는 현상 차단
shutil.rmtree(
    os.path.join({repo_str!r}, "src", "part3_perception", "vision_pick", "__pycache__"),
    ignore_errors=True,
)
for _mk in [
    k for k in list(sys.modules.keys())
    if k == "src.part3_perception.vision_pick" or k.startswith("src.part3_perception.vision_pick.")
]:
    del sys.modules[_mk]
importlib.invalidate_caches()

from src.part3_perception.vision_pick.base_positioning import plan_amr_base_goal
from src.part3_perception.vision_pick.config import VisionPickConfig
from src.part3_perception.vision_pick.debug_viz import hide_debug_markers, show_grasp_debug_markers
from src.part3_perception.vision_pick.grasp_pose_estimator import (
    build_pitched_2fgp20_rotation,
    estimate_grasp_single_frame,
    fuse_multiframe_estimates,
)
from src.part3_perception.vision_pick.kinematics_ik import CollisionChecker, M0609Kinematics
from src.part3_perception.vision_pick.motion_controller import (
    evaluate_grasp_success,
    plan_pick_trajectory,
    plan_rescan_view_pose,
)
from src.part3_perception.vision_pick.perception_yolo import YoloSegPerceptor
from src.part3_perception.vision_pick.report_viz import (
    save_execution_timeseries_report,
    save_kinematics_plan_report,
    save_perception_report,
)
from src.part3_perception.vision_pick.sensor_interface import IsaacD455SensorInterface
from src.part3_perception.vision_pick.transforms import invert_se3, physx_pose7_xyzw_to_mat

app = omni.kit.app.get_app()
st = omni.usd.get_context().get_stage()

# [FPS 최적화 1] 미사용 전면 카메라 RenderProduct 비활성화 (Nav2 LiDAR는 유지)
for _hn in ("FrontCamRenderProduct", "FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo"):
    _hp = st.GetPrimAtPath(f"/World/arm_amr/ROS_Sensors/{{_hn}}")
    if _hp.IsValid() and _hp.IsActive():
        _hp.SetActive(False)

model_path = {model_path!r}
slot_idx = int({slot_idx})
vp_mode = {vp_mode!r}
approach_mode = {approach_mode!r}
door_name = {door_name!r}
git_sha = {git_sha!r}
out_dir = {out_dir_str!r}
os.makedirs(out_dir, exist_ok=True)

base_cfg = VisionPickConfig()
# [FPS 최적화 2] D455 해상도 320x240 경량화 + vp_mode 반영
cfg = replace(
    base_cfg,
    camera=replace(base_cfg.camera, resolution=(320, 240)),
    perception=replace(base_cfg.perception, yolo_model_path=model_path),
    motion=replace(base_cfg.motion, approach_mode=approach_mode),
)

sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view(cfg.robot.base_link_path)
dofs = list(v.shared_metatype.dof_names)
lnks = list(v.shared_metatype.link_names)
ai = [dofs.index(j) for j in cfg.robot.arm_joints]
si = [dofs.index(j) for j in cfg.robot.gripper_joints]
idx0 = np.array([0], dtype=np.int32)

cv_neg = sv.create_rigid_contact_view(f"{{cfg.robot.arm_prim_path}}/Tool_2FGP20/FingerNegative", [])
cv_pos = sv.create_rigid_contact_view(f"{{cfg.robot.arm_prim_path}}/Tool_2FGP20/FingerPositive", [])

def _step_sim(n_frames=1):
    for _ in range(n_frames):
        app.update()

def _read_q():
    return np.asarray(v.get_dof_positions(), dtype=np.float64).reshape(-1)[ai]

def _read_slides():
    return np.asarray(v.get_dof_positions(), dtype=np.float64).reshape(-1)[si]

def _read_forces():
    try:
        f0 = float(np.linalg.norm(cv_neg.get_net_contact_forces(1.0 / 60.0)))
        f1 = float(np.linalg.norm(cv_pos.get_net_contact_forces(1.0 / 60.0)))
        return np.array([f0, f1], dtype=np.float64)
    except Exception:
        return np.zeros(2, dtype=np.float64)

def _send_arm_grip(q_tgt, slide_m):
    tg = v.get_dof_position_targets().reshape(1, -1).copy()
    tg[0, ai] = q_tgt.astype(np.float32)
    tg[0, si[0]] = float(slide_m)
    tg[0, si[1]] = -float(slide_m)
    v.set_dof_position_targets(tg, idx0)

telemetry = []
_telem_ctx = {{"kin": None, "T_ba": None}}

def _rec_telem(phase, slide_cmd_m):
    if not phase:
        return
    q_now = _read_q()
    sl = _read_slides()
    fc = _read_forces()
    tz = float("nan")
    if _telem_ctx["kin"] is not None and _telem_ctx["T_ba"] is not None:
        Th = _telem_ctx["kin"].fk_links(_telem_ctx["T_ba"], q_now)[-1]
        tz = float((Th[:3, 3] + Th[:3, :3] @ _telem_ctx["kin"].tcp_in_housing)[2])
    telemetry.append({{
        "phase": phase,
        "tcp_z": round(tz, 4) if np.isfinite(tz) else None,
        "f_neg": round(float(fc[0]), 2),
        "f_pos": round(float(fc[1]), 2),
        "s_cmd_cm": round(float(slide_cmd_m) * 100.0, 2),
        "s_neg_cm": round(float(sl[0]) * 100.0, 2),
        "s_pos_cm": round(float(sl[1]) * 100.0, 2),
    }})

_fh_counter = [0]

def _move_arm_wait(q_tgt, slide_m, max_frames=90, tol_rad=0.04, stop_force_n=0.0, phase="", force_hold=False):
    q_start = _read_q()
    ramp = max(1, int(max_frames * 0.45))
    cur_slide = float(slide_m)
    for k in range(1, max_frames + 1):
        alpha = min(1.0, k / ramp)
        if force_hold and (k == 1 or k % 3 == 0):
            f_min = float(np.min(_read_forces()))
            if f_min < 65.0 and cur_slide < 0.118:
                cur_slide = min(0.118, cur_slide + 0.0025)
                _fh_counter[0] += 1
        _send_arm_grip(q_start + (q_tgt - q_start) * alpha, cur_slide)
        app.update()
        if phase and (k == 1 or k % 3 == 0):
            _rec_telem(phase, cur_slide)
        if stop_force_n > 0.0 and float(np.max(_read_forces())) >= stop_force_n:
            _send_arm_grip(_read_q(), cur_slide)
            if phase:
                _rec_telem(phase, cur_slide)
            return True, True, cur_slide
        if float(np.max(np.abs(_read_q() - q_tgt))) < tol_rad:
            if phase:
                _rec_telem(phase, cur_slide)
            return True, False, cur_slide
    return True, False, cur_slide

def _move_arm_trajectory_smooth(q_path, slide_m, frames_per_wp=5, phase="LIFT", force_hold=True):
    \"\"\"웨이포인트 간 정지 없이 연속 보간 구동 + 힘 피드백 유지 제어.\"\"\"
    cur_slide = float(slide_m)
    if not q_path:
        return cur_slide
    q_prev = _read_q()
    for q_wp in q_path:
        for k in range(1, frames_per_wp + 1):
            a = k / float(frames_per_wp)
            if force_hold and (k == 1 or k == frames_per_wp):
                f_min = float(np.min(_read_forces()))
                if f_min < 65.0 and cur_slide < 0.118:
                    cur_slide = min(0.118, cur_slide + 0.003)
                    _fh_counter[0] += 1
            _send_arm_grip(q_prev + (q_wp - q_prev) * a, cur_slide)
            app.update()
            if phase and k == frames_per_wp:
                _rec_telem(phase, cur_slide)
        q_prev = np.asarray(q_wp, dtype=np.float64)
    _, _, cur_slide = _move_arm_wait(q_path[-1], cur_slide, max_frames=25, tol_rad=0.05, phase=phase, force_hold=force_hold)
    return cur_slide

def _capture_viewport_snap(filename):
    try:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        vp = get_active_viewport()
        if vp is None:
            return ""
        fpath = os.path.join(out_dir, filename)
        capture_viewport_to_file(vp, fpath)
        _step_sim(3)
        return fpath
    except Exception:
        return ""

# 1) YOLO 모델 캐시
_cache = getattr(builtins, "_vp_yolo_cache", None)
if _cache is None:
    _cache = {{}}
    builtins._vp_yolo_cache = _cache
if model_path not in _cache:
    p = YoloSegPerceptor(cfg.perception)
    p.load()
    _cache[model_path] = p
perceptor = _cache[model_path]

trace = []
_live_log_path = os.path.join(out_dir, "live_trace.log")

def _emit(msg):
    trace.append(msg)
    try:
        with open(_live_log_path, "a", encoding="utf-8") as _lf:
            _lf.write(msg + "\\n")
            _lf.flush()
    except Exception:
        pass

# 시뮬레이션 GT 평가용 봉투 Prim 경로 조회 (알고리즘 입력에는 절대 사용 안 함)
_gt_bag_path = None
try:
    _tj_path = os.path.join({repo_str!r}, "assets/robot/mobile_manipulator/test_results/nav_bag_target.json")
    if os.path.isfile(_tj_path):
        _tjd = json.loads(open(_tj_path, encoding="utf-8").read())
        _dinfo = (_tjd.get("doors") or {{}}).get(door_name) or _tjd
        _gt_bag_path = (_dinfo.get("bag") or {{}}).get("path")
except Exception:
    _gt_bag_path = None

def _read_gt_bag_pos():
    if not _gt_bag_path:
        return None
    try:
        rb = sv.create_rigid_body_view(_gt_bag_path)
        return np.asarray(rb.get_transforms(), dtype=np.float64).reshape(-1)[:3]
    except Exception:
        try:
            _xc = UsdGeom.XformCache()
            _pr = st.GetPrimAtPath(_gt_bag_path)
            if _pr.IsValid():
                return np.array(_xc.GetLocalToWorldTransform(_pr), dtype=float).T[:3, 3]
        except Exception:
            pass
    return None

gt_bag_before = _read_gt_bag_pos()
_emit(f"[M0 Init] mode={{vp_mode}} sha={{git_sha}} door={{door_name}} slot={{slot_idx}}")
observe_img_path = ""
rescan_img_path = ""
grasp_img_path = ""
rescan_applied = False
rescan_delta_pos_cm = ""
rescan_delta_yaw_deg = ""

def _capture_multiframe(n_frames=3):
    hide_debug_markers()
    sensor = IsaacD455SensorInterface(cfg.camera, cfg.robot)
    sensor.initialize()
    _step_sim(6)
    _ests, _logs = [], []
    _last_f, _last_seg, _last_est = None, None, None
    _last_Twb, _last_Twa, _last_Tba = None, None, None
    try:
        for _fi in range(n_frames):
            _step_sim(3)
            Tl = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
            T_wa = physx_pose7_xyzw_to_mat(Tl[lnks.index(cfg.robot.arm_base_link_name)])
            frame = sensor.capture(v)
            _last_f = frame
            _last_Twb = frame.T_world_base
            _last_Twa = T_wa
            _last_Tba = invert_se3(frame.T_world_base) @ T_wa
            seg = perceptor.detect(frame)
            if seg is None:
                _logs.append(f"f{{_fi}}:no_det")
            else:
                est = estimate_grasp_single_frame(frame, seg, T_wa, cfg.estimator, robot_cfg=cfg.robot)
                if est is None:
                    _logs.append(f"f{{_fi}}:conf={{seg.conf:.2f}},pts={{len(seg.pts_opt)}},m3=None")
                else:
                    _ests.append(est)
                    _last_seg, _last_est = seg, est
                    _logs.append(f"f{{_fi}}:conf={{seg.conf:.2f}},pts={{len(seg.pts_opt)}},m3=ok")
    finally:
        # [FPS 최적화 3] 주행 중 GPU 부하 제거를 위해 캡처 종료 즉시 D455 RenderProduct 해제
        sensor.close()
    return _ests, _logs, _last_f, _last_seg, _last_est, _last_Twb, _last_Twa, _last_Tba

# 2) OBSERVE_REFINE 자세 이동 후 N=3 프레임 다중 관측 Lock
q_obs = np.radians(cfg.motion.observe_joints_deg)
_move_arm_wait(q_obs, 0.0, max_frames=90)
_step_sim(10)

ests, det_logs, obs_f, obs_seg, obs_est, last_T_world_base, last_T_wa, last_T_base_arm0 = _capture_multiframe(3)
if obs_f is not None and last_T_world_base is not None:
    _byaw = float(np.degrees(np.arctan2(last_T_world_base[1, 0], last_T_world_base[0, 0])))
    _emit(f"[M1 Sensor] D455 320x240 (3f): valid_depth={{obs_f.valid_ratio*100:.1f}}%, AMR_base=[{{last_T_world_base[0,3]:.2f}}, {{last_T_world_base[1,3]:.2f}}, {{_byaw:.1f}}deg]")
_emit(f"[M2 YOLO] valid={{len(ests)}}/3 (" + "; ".join(det_logs) + ")")

if not ests or last_T_world_base is None or last_T_wa is None:
    if obs_f is not None:
        observe_img_path = save_perception_report(
            os.path.join(out_dir, f"{{door_name}}_01_observe_fail.png"), obs_f, obs_seg, None,
            [f"{{door_name}} | sha={{git_sha}} | {{vp_mode}} | OBSERVE FAILED ({{len(ests)}}/3)"],
        )
    print("VP_FULL_RES:" + json.dumps({{
        "ok": False, "reason": "yolo_or_m3_failed",
        "observe_img": observe_img_path, "trace": trace,
    }}))
else:
    locked = fuse_multiframe_estimates(ests, last_T_world_base, last_T_wa, cfg.estimator)
    if locked is None:
        locked = ests[0]
    T_base_tcp = invert_se3(last_T_world_base) @ locked.T_world_tcp
    gt_pos_err_cm = ""
    if gt_bag_before is not None:
        gt_pos_err_cm = round(float(np.linalg.norm(locked.pos_world_m[:2] - gt_bag_before[:2]) * 100.0), 2)
    _emit(
        f"[M3 PCA/Lock] world={{np.round(locked.pos_world_m, 3).tolist()}} "
        f"base={{np.round(T_base_tcp[:3, 3], 3).tolist()}} "
        f"yaw={{np.degrees(locked.yaw_world_rad):.1f}}deg "
        f"w={{locked.width_minor_m*100:.1f}}cm z_surf={{locked.z_surface_m*100:.1f}}cm "
        f"std={{float(np.linalg.norm(locked.std_pos_world_m))*100:.2f}}cm"
        + (f" (GT_xy_err={{gt_pos_err_cm}}cm)" if gt_pos_err_cm != "" else "")
    )
    if obs_f is not None:
        observe_img_path = save_perception_report(
            os.path.join(out_dir, f"{{door_name}}_01_observe_report.png"), obs_f, obs_seg, locked,
            [
                f"{{door_name}} | sha={{git_sha}} | mode={{vp_mode}} | OBSERVE_REFINE (valid={{len(ests)}}/3)",
                f"base={{np.round(T_base_tcp[:3,3],3).tolist()}} yaw={{np.degrees(locked.yaw_world_rad):.1f}}deg w={{locked.width_minor_m*100:.1f}}cm z_surf={{locked.z_surface_m*100:.1f}}cm",
            ],
        )

    kin = M0609Kinematics(cfg.robot)
    col = CollisionChecker(cfg.robot)
    plan = plan_pick_trajectory(T_base_tcp, last_T_base_arm0, _read_q(), kin, col, cfg.motion)
    _cand_summary = " -> ".join(
        f"#{{i+1}} {{c['strategy']}}@{{c['pitch_deg']:.0f}}deg:{{'OK' if c['ok'] else c['reason']}}({{c['ms']:.0f}}ms)"
        for i, c in enumerate(plan.candidate_log[:5])
    )
    _emit(
        f"[M5 Plan] ok={{plan.ok}} strat={{plan.used_strategy}}@{{plan.used_pitch_deg:.1f}}deg "
        f"clr={{plan.min_clearance_m*100:.2f}}cm desc={{len(plan.q_descend_path or [])}} lift={{len(plan.q_lift_path or [])}} | {{_cand_summary}}"
    )

    repositioned = False
    # [Track A - pitch_rescan] 경사 접근각 채택 시 해당 각도에서 D455 재스캔하여 PCA/중심 보정 비교
    if vp_mode == "pitch_rescan" and plan.ok and plan.used_pitch_deg < 89.5 and plan.T_base_grasp is not None:
        q_view = plan_rescan_view_pose(plan.T_base_grasp, last_T_base_arm0, _read_q(), kin, col, cfg.motion)
        if q_view is None:
            _emit("[M4/Rescan] 경사 관측 자세 IK 없음 -> 초기 수직 PCA 유지")
        else:
            _move_arm_wait(q_view, 0.0, max_frames=80)
            _step_sim(8)
            ests2, logs2, rs_f, rs_seg, rs_est, Twb2, Twa2, Tba2 = _capture_multiframe(2)
            if ests2 and Twb2 is not None and Twa2 is not None:
                locked2 = fuse_multiframe_estimates(ests2, Twb2, Twa2, cfg.estimator) or ests2[0]
                T_base_tcp2 = invert_se3(Twb2) @ locked2.T_world_tcp
                dpos_cm = float(np.linalg.norm(locked2.pos_world_m - locked.pos_world_m) * 100.0)
                dyaw_deg = float(np.degrees((locked2.yaw_world_rad - locked.yaw_world_rad + 0.5 * np.pi) % np.pi - 0.5 * np.pi))
                dw_cm = float((locked2.width_minor_m - locked.width_minor_m) * 100.0)
                rescan_delta_pos_cm = round(dpos_cm, 2)
                rescan_delta_yaw_deg = round(dyaw_deg, 1)
                if rs_f is not None:
                    rescan_img_path = save_perception_report(
                        os.path.join(out_dir, f"{{door_name}}_02_rescan_report.png"), rs_f, rs_seg, locked2,
                        [
                            f"{{door_name}} | sha={{git_sha}} | RESCAN @ pitch={{plan.used_pitch_deg:.1f}}deg (valid={{len(ests2)}}/2)",
                            f"dPos={{dpos_cm:.2f}}cm dYaw={{dyaw_deg:+.1f}}deg dW={{dw_cm:+.1f}}cm base={{np.round(T_base_tcp2[:3,3],3).tolist()}}",
                        ],
                    )
                plan2 = plan_pick_trajectory(T_base_tcp2, Tba2, _read_q(), kin, col, cfg.motion)
                if plan2.ok:
                    plan = plan2
                    T_base_tcp = T_base_tcp2
                    last_T_world_base, last_T_wa, last_T_base_arm0 = Twb2, Twa2, Tba2
                    rescan_applied = True
                    _emit(
                        f"[M4/Rescan] 적용: valid={{len(ests2)}}/2 dPos={{dpos_cm:.2f}}cm dYaw={{dyaw_deg:+.1f}}deg "
                        f"dW={{dw_cm:+.1f}}cm -> strat={{plan.used_strategy}}@{{plan.used_pitch_deg:.1f}}deg clr={{plan.min_clearance_m*100:.2f}}cm"
                    )
                else:
                    _emit(
                        f"[M4/Rescan] 재계획 실패({{plan2.reason}}) dPos={{dpos_cm:.2f}}cm -> 초기 계획 유지"
                    )
            else:
                if rs_f is not None:
                    rescan_img_path = save_perception_report(
                        os.path.join(out_dir, f"{{door_name}}_02_rescan_fail.png"), rs_f, rs_seg, None,
                        [f"{{door_name}} | sha={{git_sha}} | RESCAN NO DET (" + "; ".join(logs2) + ")"],
                    )
                _emit("[M4/Rescan] 미검출(" + "; ".join(logs2) + ") -> 초기 수직 PCA 유지")

    # [Track B - vertical_repos] 수직 Top-Down IK 미수렴 시 M4 재배치
    elif vp_mode == "vertical_repos" and not plan.ok:
        bg = plan_amr_base_goal(
            locked.pos_world_m,
            locked.yaw_world_rad,
            last_T_world_base[:2, 3],
            last_T_base_arm0,
            kin,
            col,
            cfg.robot,
            cfg.base_pos,
            cfg.motion,
        )
        trace.append(
            f"[4/7] M4 재배치: reachable={{bg.ik_reachable}} reason={{bg.reason}} "
            f"move={{bg.move_dist_m*100:.1f}}cm exp_dist={{bg.expected_arm_dist_m:.3f}}m"
        )
        if bg.ik_reachable:
            p0 = last_T_world_base[:3, 3].copy()
            yaw0 = float(np.arctan2(last_T_world_base[1, 0], last_T_world_base[0, 0]))
            dyaw = float((bg.amr_world_yaw_rad - yaw0 + np.pi) % (2.0 * np.pi) - np.pi)
            for k in range(1, 21):
                a = k / 20.0
                px = float(p0[0] + (bg.amr_world_xy[0] - p0[0]) * a)
                py = float(p0[1] + (bg.amr_world_xy[1] - p0[1]) * a)
                yw = yaw0 + dyaw * a
                tf7 = np.array([[px, py, float(p0[2]), 0.0, 0.0, float(np.sin(yw * 0.5)), float(np.cos(yw * 0.5))]], dtype=np.float32)
                v.set_root_transforms(tf7, idx0)
                app.update()
            _step_sim(5)
            Tl2 = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
            last_T_world_base = physx_pose7_xyzw_to_mat(Tl2[lnks.index("base_link")])
            last_T_wa = physx_pose7_xyzw_to_mat(Tl2[lnks.index(cfg.robot.arm_base_link_name)])
            last_T_base_arm0 = invert_se3(last_T_world_base) @ last_T_wa
            T_base_tcp = invert_se3(last_T_world_base) @ locked.T_world_tcp
            plan = plan_pick_trajectory(T_base_tcp, last_T_base_arm0, _read_q(), kin, col, cfg.motion)
            repositioned = True
            trace.append(
                f"[4/7] M5 2차 계획: ok={{plan.ok}} reason={{plan.reason}} "
                f"new_base={{np.round(T_base_tcp[:3, 3], 3).tolist()}} "
                f"clr={{plan.min_clearance_m*100:.2f}}cm "
                f"desc={{len(plan.q_descend_path or [])}} lift={{len(plan.q_lift_path or [])}}"
            )
    else:
        _emit(f"[M4/Rescan] 생략 (mode={{vp_mode}}, plan_ok={{plan.ok}}, pitch={{plan.used_pitch_deg:.1f}}deg)")

    _telem_ctx["kin"] = kin
    _telem_ctx["T_ba"] = last_T_base_arm0

    # [시각 리포트 2] 측면(XZ)·평면(XY) 팔 스켈레톤 + 충돌 박스 + IK 후보 스코어카드 저장
    pts_base_viz = None
    if obs_f is not None and obs_seg is not None and len(obs_seg.pts_opt) > 0:
        _Tbc = np.asarray(obs_f.T_base_cam_opt, dtype=np.float64)
        pts_base_viz = (np.asarray(obs_seg.pts_opt, dtype=np.float64) @ _Tbc[:3, :3].T) + _Tbc[:3, 3]
    kin_img_path = save_kinematics_plan_report(
        os.path.join(out_dir, f"{{door_name}}_04_kinematics_plan.png"),
        kin, cfg.robot, last_T_base_arm0, plan, pts_base=pts_base_viz,
        title=f"{{door_name}} | sha={{git_sha}} | mode={{vp_mode}} | {{plan.used_strategy}} @ {{plan.used_pitch_deg:.1f}}deg",
    )
    ts_img_path = ""

    def _flush_telemetry():
        if not telemetry:
            return ""
        try:
            with open(os.path.join(out_dir, f"{{door_name}}_telemetry.json"), "w", encoding="utf-8") as _tf:
                json.dump(telemetry, _tf, indent=2)
        except Exception:
            pass
        return save_execution_timeseries_report(
            os.path.join(out_dir, f"{{door_name}}_05_execution_timeseries.png"),
            telemetry,
            title=f"{{door_name}} | sha={{git_sha}} | mode={{vp_mode}} | Execution Profile",
            early_contact_n=cfg.motion.early_contact_force_n,
            target_force_n=cfg.robot.target_pad_force_n,
        )

    if not plan.ok:
        print("VP_FULL_RES:" + json.dumps({{
            "ok": False,
            "reason": f"plan_failed:{{plan.reason}}",
            "pos_base": np.round(T_base_tcp[:3, 3], 3).tolist(),
            "used_strategy": plan.used_strategy,
            "used_pitch_deg": round(plan.used_pitch_deg, 1),
            "candidate_log": plan.candidate_log,
            "repositioned": repositioned,
            "rescan_applied": rescan_applied,
            "rescan_delta_pos_cm": rescan_delta_pos_cm,
            "rescan_delta_yaw_deg": rescan_delta_yaw_deg,
            "observe_img": observe_img_path,
            "rescan_img": rescan_img_path,
            "kin_img": kin_img_path,
            "trace": trace,
        }}))
    else:
        # 초소형 점군 스타일 3D 마커 표시 (YOLO/Depth 캡처 완료 후이므로 간섭 0%)
        try:
            _Tw_g = last_T_world_base @ (plan.T_base_grasp if plan.T_base_grasp is not None else T_base_tcp)
            _Tw_p = (last_T_world_base @ plan.T_base_pre) if plan.T_base_pre is not None else None
            show_grasp_debug_markers(
                _Tw_g[:3, 3], _Tw_g[:3, :3],
                pre_grasp_offset_z_m=cfg.motion.pre_grasp_offset_z_m,
                pos_pre_world_m=(_Tw_p[:3, 3] if _Tw_p is not None else None),
                tiny=True,
            )
        except Exception:
            pass
        # 3) PRE_GRASP -> DESCEND (촉각 조기 종료)
        _move_arm_wait(plan.q_pre, 0.0, max_frames=90, phase="PRE_GRASP")
        hit_wp = -1
        for _wi, q_wp in enumerate(plan.q_descend_path):
            _, hit, _ = _move_arm_wait(q_wp, 0.0, max_frames=18, tol_rad=0.05, stop_force_n=cfg.motion.early_contact_force_n, phase="DESCEND")
            if hit:
                hit_wp = _wi
                break
        _emit(
            f"[M5 Descend] strat={{plan.used_strategy}}@{{plan.used_pitch_deg:.1f}}deg "
            f"wps={{len(plan.q_descend_path)}} early_hit={{hit_wp >= 0}} (wp={{hit_wp}})"
        )

        # 4) GRASP (점진 닫기 + 85N/pos_stall 판별)
        q_hold = _read_q()
        hold_slide = 0.0
        for s_cmd in np.linspace(0.02, cfg.motion.gripper_slide_closed_m, 10):
            _send_arm_grip(q_hold, float(s_cmd))
            _step_sim(6)
            hold_slide = float(s_cmd)
            _rec_telem("GRASP", hold_slide)
            if float(np.max(_read_forces())) >= cfg.robot.target_pad_force_n:
                break
        _step_sim(10)
        _rec_telem("GRASP", hold_slide)
        act_slides = _read_slides()
        act_forces = _read_forces()
        ok_grip, grip_why = evaluate_grasp_success(
            act_slides, act_forces, cfg.motion, slide_cmd_m=np.array([hold_slide, -hold_slide])
        )
        _emit(
            f"[M5 Grasp] ok={{ok_grip}} why={{grip_why}} cmd={{hold_slide*100:.2f}}cm "
            f"slides={{np.round(act_slides*100, 2).tolist()}}cm forces={{np.round(act_forces, 1).tolist()}}N"
        )
        if not ok_grip:
            _move_arm_wait(plan.q_pre, 0.0, max_frames=60)
            _move_arm_wait(q_obs, 0.0, max_frames=60)
            ts_img_path = _flush_telemetry()
            print("VP_FULL_RES:" + json.dumps({{
                "ok": False,
                "reason": f"grasp_failed:{{grip_why}}",
                "used_strategy": plan.used_strategy,
                "used_pitch_deg": round(plan.used_pitch_deg, 1),
                "candidate_log": plan.candidate_log,
                "repositioned": repositioned,
                "rescan_applied": rescan_applied,
                "rescan_delta_pos_cm": rescan_delta_pos_cm,
                "rescan_delta_yaw_deg": rescan_delta_yaw_deg,
                "min_clr_cm": round(plan.min_clearance_m * 100.0, 2),
                "grip_why": grip_why,
                "forces_n": np.round(act_forces, 1).tolist(),
                "observe_img": observe_img_path,
                "rescan_img": rescan_img_path,
                "kin_img": kin_img_path,
                "ts_img": ts_img_path,
                "trace": trace,
            }}))
        else:
            # 5) LIFT (초기 +0.8cm 프리로드 + 힘 피드백 유지 제어로 인양 중 미끄러짐 차단)
            _slide_before_lift = hold_slide
            hold_slide = min(0.118, hold_slide + 0.008)
            hold_slide = _move_arm_trajectory_smooth(plan.q_lift_path, hold_slide, frames_per_wp=5, phase="LIFT", force_hold=True)
            lift_forces = _read_forces()
            gt_bag_after_lift = _read_gt_bag_pos()
            gt_bag_dz_cm = ""
            if gt_bag_before is not None and gt_bag_after_lift is not None:
                gt_bag_dz_cm = round(float((gt_bag_after_lift[2] - gt_bag_before[2]) * 100.0), 2)
            _emit(
                f"[M5 Lift] wps={{len(plan.q_lift_path)}} slide={{_slide_before_lift*100:.1f}}->{{hold_slide*100:.1f}}cm "
                f"force_hold={{_fh_counter[0]}}회 lift_forces={{np.round(lift_forces, 1).tolist()}}N"
                + (f" GT_dZ={{gt_bag_dz_cm:+.1f}}cm" if gt_bag_dz_cm != "" else "")
            )
            grasp_img_path = _capture_viewport_snap(f"{{door_name}}_03_grasp_lift.png")

            # 6) TRAY LOAD (Arm 쪽 바구니 앞칸 선택 + 경사 투입 IK로 리치 확보)
            xc = UsdGeom.XformCache()
            T_wt = np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath("/World/tray_amr/base_link")), dtype=float).T
            tray_xy = T_wt[:2, 3]
            tray_fwd = T_wt[:2, 0] / max(1e-6, float(np.linalg.norm(T_wt[:2, 0])))
            arm_xy = last_T_world_base[:2, 3]
            basket_c_xy = tray_xy + tray_fwd * (-0.015)
            to_arm = arm_xy - basket_c_xy
            to_arm = to_arm / max(1e-6, float(np.linalg.norm(to_arm)))
            to_left = np.array([-to_arm[1], to_arm[0]])
            # nav_pick_bag.py 규격과 동일한 Arm 쪽 바구니 슬롯 (거리 ~0.68~0.72m)
            slot_al = [(0.15, 0.105), (0.15, -0.105), (0.12, 0.0)]
            a_off, l_off = slot_al[slot_idx % len(slot_al)]
            drop_xy_w = basket_c_xy + to_arm * a_off + to_left * l_off

            T_bw = invert_se3(last_T_world_base)
            p_drop_base = None
            q_above, q_drop, drop_pitch = None, None, None
            for z_w in (0.98, 0.92, 0.86):
                p_dw = np.array([drop_xy_w[0], drop_xy_w[1], z_w], dtype=float)
                p_db = (T_bw @ np.append(p_dw, 1.0))[:3]
                v_xy = np.array([p_db[0] - last_T_base_arm0[0, 3], p_db[1] - last_T_base_arm0[1, 3], 0.0])
                rn = float(np.linalg.norm(v_xy))
                out_d = (v_xy / rn) if rn > 1e-6 else np.array([0.0, -1.0, 0.0])
                u_hz = np.array([-out_d[1], out_d[0], 0.0])
                for pd in (70.0, 58.0, 48.0, 38.0, 90.0):
                    pr = np.radians(pd)
                    ax_d = out_d * float(np.cos(pr)) + np.array([0.0, 0.0, -float(np.sin(pr))])
                    R_d = build_pitched_2fgp20_rotation(ax_d, u_hz)
                    if R_d is None:
                        continue
                    T_drop = np.eye(4, dtype=float)
                    T_drop[:3, :3] = R_d
                    T_drop[:3, 3] = p_db
                    T_above = T_drop.copy()
                    T_above[2, 3] += 0.14
                    qa, _ = kin.solve_ik_tcp_multiseed(last_T_base_arm0, T_above, _read_q(), col_checker=col, min_floor_z_m=0.10, iters=80)
                    if qa is None:
                        continue
                    qd, _ = kin.solve_ik_tcp_multiseed(last_T_base_arm0, T_drop, qa, col_checker=col, min_floor_z_m=0.10, iters=80)
                    if qd is not None:
                        p_drop_base, q_above, q_drop, drop_pitch = p_db, qa, qd, pd
                        break
                if q_drop is not None:
                    break

            _emit(
                f"[Tray Load] slot={{slot_idx}} drop_base={{np.round(p_drop_base, 3).tolist() if p_drop_base is not None else None}} "
                f"drop_pitch={{drop_pitch}} q_above={{q_above is not None}} q_drop={{q_drop is not None}}"
            )
            if q_drop is None or q_above is None:
                _move_arm_wait(q_obs, 0.0, max_frames=80)
                ts_img_path = _flush_telemetry()
                print("VP_FULL_RES:" + json.dumps({{
                    "ok": False,
                    "reason": "tray_drop_ik_failed",
                    "used_strategy": plan.used_strategy,
                    "used_pitch_deg": round(plan.used_pitch_deg, 1),
                    "candidate_log": plan.candidate_log,
                    "repositioned": repositioned,
                    "rescan_applied": rescan_applied,
                    "rescan_delta_pos_cm": rescan_delta_pos_cm,
                    "rescan_delta_yaw_deg": rescan_delta_yaw_deg,
                    "grip_why": grip_why,
                    "forces_n": np.round(act_forces, 1).tolist(),
                    "lift_forces_n": np.round(lift_forces, 1).tolist(),
                    "force_hold_steps": int(_fh_counter[0]),
                    "drop_ik_ok": False,
                    "gt_pos_err_cm": gt_pos_err_cm,
                    "gt_bag_dz_cm": gt_bag_dz_cm,
                    "gt_in_basket": False,
                    "min_clr_cm": round(plan.min_clearance_m * 100.0, 2),
                    "observe_img": observe_img_path,
                    "rescan_img": rescan_img_path,
                    "grasp_img": grasp_img_path,
                    "kin_img": kin_img_path,
                    "ts_img": ts_img_path,
                    "trace": trace,
                }}))
            else:
                # 높은 운반 경유점(q_carry): j1은 현재 정면 유지, j2~j6만 q_above 높이(z≈1.11m > 바구니 0.83m)로 먼저 상승
                q_now_lift = _read_q()
                q_carry = q_above.copy()
                q_carry[0] = float(q_now_lift[0])
                # j1 최단각 회전 보정 (270° 역회전 방지)
                dj1 = float((q_above[0] - q_carry[0] + np.pi) % (2.0 * np.pi) - np.pi)
                q_above_s = q_above.copy()
                q_above_s[0] = q_carry[0] + dj1
                q_drop_s = q_drop.copy()
                q_drop_s[0] = q_above_s[0] + float((q_drop[0] - q_above[0] + np.pi) % (2.0 * np.pi) - np.pi)

                _, _, hold_slide = _move_arm_wait(q_carry, hold_slide, max_frames=75, phase="CARRY", force_hold=True)
                _, _, hold_slide = _move_arm_wait(q_above_s, hold_slide, max_frames=85, phase="CARRY", force_hold=True)
                _, _, hold_slide = _move_arm_wait(q_drop_s, hold_slide, max_frames=60, phase="DROP", force_hold=True)
                _send_arm_grip(_read_q(), 0.0)
                _step_sim(20)
                _rec_telem("DROP", 0.0)
                _move_arm_wait(q_above_s, 0.0, max_frames=60)
                _move_arm_wait(q_carry, 0.0, max_frames=75)
                _move_arm_wait(q_obs, 0.0, max_frames=75)
                gt_bag_after_drop = _read_gt_bag_pos()
                gt_in_basket = ""
                if gt_bag_after_drop is not None:
                    _rel_b = gt_bag_after_drop[:2] - basket_c_xy
                    gt_in_basket = bool(
                        gt_bag_after_drop[2] > 0.45
                        and abs(float(np.dot(_rel_b, to_arm))) < 0.34
                        and abs(float(np.dot(_rel_b, to_left))) < 0.42
                    )
                _emit(
                    f"[Sim GT] pos_err={{gt_pos_err_cm}}cm, bag_dz={{gt_bag_dz_cm}}cm, "
                    f"in_basket={{gt_in_basket}}, total_force_hold={{_fh_counter[0]}}회"
                )
                ts_img_path = _flush_telemetry()

                print("VP_FULL_RES:" + json.dumps({{
                    "ok": True,
                    "door": door_name,
                    "used_strategy": plan.used_strategy,
                    "used_pitch_deg": round(plan.used_pitch_deg, 1),
                    "candidate_log": plan.candidate_log,
                    "repositioned": repositioned,
                    "rescan_applied": rescan_applied,
                    "rescan_delta_pos_cm": rescan_delta_pos_cm,
                    "rescan_delta_yaw_deg": rescan_delta_yaw_deg,
                    "grip_why": grip_why,
                    "forces_n": np.round(act_forces, 1).tolist(),
                    "lift_forces_n": np.round(lift_forces, 1).tolist(),
                    "force_hold_steps": int(_fh_counter[0]),
                    "n_frames": len(ests),
                    "drop_ik_ok": True,
                    "drop_pitch_deg": drop_pitch,
                    "gt_pos_err_cm": gt_pos_err_cm,
                    "gt_bag_dz_cm": gt_bag_dz_cm,
                    "gt_in_basket": gt_in_basket,
                    "min_clr_cm": round(plan.min_clearance_m * 100.0, 2),
                    "observe_img": observe_img_path,
                    "rescan_img": rescan_img_path,
                    "grasp_img": grasp_img_path,
                    "kin_img": kin_img_path,
                    "ts_img": ts_img_path,
                    "trace": trace,
                }}))
"""
    live_log_file = out_dir / "live_trace.log"
    start_off = live_log_file.stat().st_size if live_log_file.is_file() else 0
    stop_evt = threading.Event()

    def _tail_live_log() -> None:
        off = start_off
        while not stop_evt.is_set():
            if live_log_file.is_file():
                try:
                    with live_log_file.open("r", encoding="utf-8") as f:
                        f.seek(off)
                        chunk = f.read()
                        off = f.tell()
                    for ln in chunk.splitlines():
                        if ln.strip():
                            print(f"[VP-LIVE] {ln}", flush=True)
                            if on_live_line is not None:
                                on_live_line(ln)
                except Exception:
                    pass
            stop_evt.wait(0.2)

    tail_thr = threading.Thread(target=_tail_live_log, daemon=True)
    tail_thr.start()
    try:
        res = exec_remote(code, host=host, port=port, timeout=140.0)
    finally:
        stop_evt.set()
        tail_thr.join(timeout=1.0)
        # 마지막 남은 줄 flush
        if live_log_file.is_file():
            try:
                with live_log_file.open("r", encoding="utf-8") as f:
                    f.seek(start_off)
                    for ln in f.read().splitlines():
                        pass
            except Exception:
                pass
    elapsed_s = time.perf_counter() - t_start
    if res.get("traceback"):
        out = {"ok": False, "reason": "vp_exec_error", "detail": "\n".join(res["traceback"])}
        _append_run_logs(out_dir, git_sha, git_subject, vp_mode, door_name, out, elapsed_s)
        return out
    lines = [l for l in (res.get("output") or "").splitlines() if l.startswith("VP_FULL_RES:")]
    if not lines:
        out = {"ok": False, "reason": "vp_empty_response", "output": (res.get("output") or "")[-300:]}
        _append_run_logs(out_dir, git_sha, git_subject, vp_mode, door_name, out, elapsed_s)
        return out
    parsed = json.loads(lines[-1][len("VP_FULL_RES:") :])
    parsed["run_dir"] = str(out_dir)
    _append_run_logs(out_dir, git_sha, git_subject, vp_mode, door_name, parsed, elapsed_s)
    return parsed
