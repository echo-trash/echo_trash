"""mission_runner.py(전체 시나리오)용 vision_pick 풀 알고리즘(인식 + 파지 + Tray 바구니 적재) 브리지.

- 기존 3D PCA(grasp_planner.py / pick_place_bags.py)를 쓰지 않고,
  improve/vision-pick-robustness의 M1~M6 풀 알고리즘을 Isaac Sim 내부에서 직접 실행한다.
- FPS 최적화 반영:
  1) 미사용 FrontCam RenderProduct 비활성화 (Nav2 LiDAR는 유지)
  2) 손목 D455 해상도 320x240 경량화 및 캡처 직후 즉시 close() (주행 중 GPU 부하 제거)
  3) 메인 스레드 블로킹(time.sleep) 대신 omni.kit.app.get_app().update()로 물리 스텝 정상 구동
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402


def run_full_vision_pick_and_load(
    host: str,
    port: int,
    door_name: str,
    slot_idx: int = 0,
    model_name: str = "v6",
) -> Dict[str, Any]:
    """Isaac Sim 내부에서 vision_pick 풀 알고리즘(M1~M6)으로 파지 후 Tray AMR 바구니에 적재."""
    model_map = {
        "v6": str(REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v6.pt"),
        "v2": str(REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v2.pt"),
    }
    model_path = model_map.get(model_name, model_name)
    repo_str = str(REPO_ROOT)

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
from src.part3_perception.vision_pick.grasp_pose_estimator import (
    estimate_grasp_single_frame,
    fuse_multiframe_estimates,
)
from src.part3_perception.vision_pick.kinematics_ik import CollisionChecker, M0609Kinematics
from src.part3_perception.vision_pick.motion_controller import (
    evaluate_grasp_success,
    plan_pick_trajectory,
)
from src.part3_perception.vision_pick.perception_yolo import YoloSegPerceptor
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
base_cfg = VisionPickConfig()
# [FPS 최적화 2] D455 해상도 320x240 경량화
cfg = replace(
    base_cfg,
    camera=replace(base_cfg.camera, resolution=(320, 240)),
    perception=replace(base_cfg.perception, yolo_model_path=model_path),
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

def _move_arm_wait(q_tgt, slide_m, max_frames=90, tol_rad=0.04, stop_force_n=0.0):
    q_start = _read_q()
    ramp = max(1, int(max_frames * 0.45))
    for k in range(1, max_frames + 1):
        alpha = min(1.0, k / ramp)
        _send_arm_grip(q_start + (q_tgt - q_start) * alpha, slide_m)
        app.update()
        if stop_force_n > 0.0 and float(np.max(_read_forces())) >= stop_force_n:
            _send_arm_grip(_read_q(), slide_m)
            return True, True
        if float(np.max(np.abs(_read_q() - q_tgt))) < tol_rad:
            return True, False
    return True, False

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

# 2) OBSERVE_REFINE 자세 이동 후 N=3 프레임 다중 관측 Lock (캡처 시에만 센서 활성화 후 즉시 close)
q_obs = np.radians(cfg.motion.observe_joints_deg)
_move_arm_wait(q_obs, 0.0, max_frames=90)
_step_sim(10)

sensor = IsaacD455SensorInterface(cfg.camera, cfg.robot)
sensor.initialize()
_step_sim(6)

ests = []
det_logs = []
last_T_world_base = None
last_T_wa = None
last_T_base_arm0 = None
try:
    for _fi in range(3):
        _step_sim(3)
        Tl = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
        T_wa = physx_pose7_xyzw_to_mat(Tl[lnks.index(cfg.robot.arm_base_link_name)])
        frame = sensor.capture(v)
        last_T_world_base = frame.T_world_base
        last_T_wa = T_wa
        last_T_base_arm0 = invert_se3(frame.T_world_base) @ T_wa
        seg = perceptor.detect(frame)
        if seg is None:
            det_logs.append(f"f{{_fi}}:no_det")
        else:
            est = estimate_grasp_single_frame(frame, seg, T_wa, cfg.estimator, robot_cfg=cfg.robot)
            if est is None:
                det_logs.append(f"f{{_fi}}:conf={{seg.conf:.2f}},pts={{len(seg.pts_opt)}},m3=None")
            else:
                ests.append(est)
                det_logs.append(f"f{{_fi}}:conf={{seg.conf:.2f}},pts={{len(seg.pts_opt)}},m3=ok")
finally:
    # [FPS 최적화 3] 주행 중 GPU 부하 제거를 위해 캡처 종료 즉시 D455 RenderProduct 해제
    sensor.close()

trace.append(f"[1/7] OBSERVE_REFINE(3f): valid={{len(ests)}}/3 (" + "; ".join(det_logs) + ")")

if not ests or last_T_world_base is None or last_T_wa is None:
    print("VP_FULL_RES:" + json.dumps({{"ok": False, "reason": "yolo_or_m3_failed", "trace": trace}}))
else:
    locked = fuse_multiframe_estimates(ests, last_T_world_base, last_T_wa, cfg.estimator)
    if locked is None:
        locked = ests[0]
    T_base_tcp = invert_se3(last_T_world_base) @ locked.T_world_tcp
    trace.append(
        f"[2/7] LOCK: world={{np.round(locked.pos_world_m, 3).tolist()}} "
        f"base={{np.round(T_base_tcp[:3, 3], 3).tolist()}} "
        f"yaw={{np.degrees(locked.yaw_world_rad):.1f}}deg "
        f"w={{locked.width_minor_m*100:.1f}}cm z_surf={{locked.z_surface_m*100:.1f}}cm "
        f"std={{float(np.linalg.norm(locked.std_pos_world_m))*100:.2f}}cm"
    )
    kin = M0609Kinematics(cfg.robot)
    col = CollisionChecker(cfg.robot)
    plan = plan_pick_trajectory(T_base_tcp, last_T_base_arm0, _read_q(), kin, col, cfg.motion)
    trace.append(
        f"[3/7] M5 1차 계획: ok={{plan.ok}} reason={{plan.reason}} "
        f"clr={{plan.min_clearance_m*100:.2f}}cm "
        f"desc={{len(plan.q_descend_path or [])}} lift={{len(plan.q_lift_path or [])}}"
    )

    # [M4 미세 재배치] 수직 Top-Down IK 미수렴 시 plan_amr_base_goal로 Arm AMR을 최적 도넛 반경으로 정렬 후 재계획
    repositioned = False
    if not plan.ok:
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
            # 현재 base_link 포즈에서 BaseGoal (amr_world_xy, amr_world_yaw_rad)로 부드럽게 정렬
            p0 = last_T_world_base[:3, 3].copy()
            yaw0 = float(np.arctan2(last_T_world_base[1, 0], last_T_world_base[0, 0]))
            dyaw = float((bg.amr_world_yaw_rad - yaw0 + np.pi) % (2.0 * np.pi) - np.pi)
            for k in range(1, 21):
                a = k / 20.0
                px = float(p0[0] + (bg.amr_world_xy[0] - p0[0]) * a)
                py = float(p0[1] + (bg.amr_world_xy[1] - p0[1]) * a)
                yw = yaw0 + dyaw * a
                # PhysX ArticulationView.set_root_transforms 규약: [x, y, z, qx, qy, qz, qw]
                tf7 = np.array([[px, py, float(p0[2]), 0.0, 0.0, float(np.sin(yw * 0.5)), float(np.cos(yw * 0.5))]], dtype=np.float32)
                v.set_root_transforms(tf7, idx0)
                app.update()
            _step_sim(5)
            # 이동 후 최신 T_world_base, T_base_arm0 동기화 및 재계획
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
        trace.append("[4/7] M4 재배치: 불필요 (1차 계획 통과)")

    if not plan.ok:
        print("VP_FULL_RES:" + json.dumps({{
            "ok": False,
            "reason": f"plan_failed:{{plan.reason}}",
            "pos_base": np.round(T_base_tcp[:3, 3], 3).tolist(),
            "repositioned": repositioned,
            "trace": trace,
        }}))
    else:
        # 3) PRE_GRASP -> DESCEND (촉각 조기 종료)
        _move_arm_wait(plan.q_pre, 0.0, max_frames=90)
        hit_wp = -1
        for _wi, q_wp in enumerate(plan.q_descend_path):
            _, hit = _move_arm_wait(q_wp, 0.0, max_frames=18, tol_rad=0.05, stop_force_n=cfg.motion.early_contact_force_n)
            if hit:
                hit_wp = _wi
                break
        trace.append(
            f"[5/7] PRE_GRASP/DESCEND: wps={{len(plan.q_descend_path)}} "
            f"early_hit={{hit_wp >= 0}} (wp={{hit_wp}})"
        )

        # 4) GRASP (점진 닫기 + 85N/pos_stall 판별)
        q_hold = _read_q()
        hold_slide = 0.0
        for s_cmd in np.linspace(0.02, cfg.motion.gripper_slide_closed_m, 10):
            _send_arm_grip(q_hold, float(s_cmd))
            _step_sim(6)
            hold_slide = float(s_cmd)
            if float(np.max(_read_forces())) >= cfg.robot.target_pad_force_n:
                break
        _step_sim(10)
        act_slides = _read_slides()
        act_forces = _read_forces()
        ok_grip, grip_why = evaluate_grasp_success(
            act_slides, act_forces, cfg.motion, slide_cmd_m=np.array([hold_slide, -hold_slide])
        )
        trace.append(
            f"[6/7] GRASP: ok={{ok_grip}} why={{grip_why}} cmd={{hold_slide*100:.2f}}cm "
            f"slides={{np.round(act_slides*100, 2).tolist()}}cm forces={{np.round(act_forces, 1).tolist()}}N"
        )
        if not ok_grip:
            _move_arm_wait(plan.q_pre, 0.0, max_frames=60)
            _move_arm_wait(q_obs, 0.0, max_frames=60)
            print("VP_FULL_RES:" + json.dumps({{"ok": False, "reason": f"grasp_failed:{{grip_why}}", "trace": trace}}))
        else:
            # 5) LIFT (+0.30m 또는 fallback 인양, 그리퍼 홀드 유지)
            for q_wp in plan.q_lift_path:
                _move_arm_wait(q_wp, hold_slide, max_frames=20, tol_rad=0.06)

            # 6) TRAY LOAD (Tray AMR 바구니 실시간 위치 -> 상공 -> 투입 -> 개방 -> 복귀)
            xc = UsdGeom.XformCache()
            T_wt = np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath("/World/tray_amr/base_link")), dtype=float).T
            slot_offs = [(-0.08, 0.14, 0.62), (-0.08, -0.14, 0.62), (0.08, 0.0, 0.68)]
            off = slot_offs[slot_idx % len(slot_offs)]
            p_drop_world = T_wt[:3, 3] + T_wt[:3, :3] @ np.array(off, dtype=float)
            p_drop_base = (invert_se3(last_T_world_base) @ np.append(p_drop_world, 1.0))[:3]

            T_drop = np.eye(4, dtype=float)
            T_drop[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float)
            T_drop[:3, 3] = p_drop_base
            T_above = T_drop.copy()
            T_above[2, 3] += 0.22

            q_above, _ = kin.solve_ik_tcp_multiseed(last_T_base_arm0, T_above, _read_q(), col_checker=col, min_floor_z_m=0.10, iters=80)
            q_drop, _ = kin.solve_ik_tcp_multiseed(last_T_base_arm0, T_drop, q_above if q_above is not None else _read_q(), col_checker=col, min_floor_z_m=0.10, iters=80)
            trace.append(
                f"[7/7] LIFT/TRAY_LOAD: lift_wps={{len(plan.q_lift_path)}} "
                f"drop_base={{np.round(p_drop_base, 3).tolist()}} "
                f"q_above={{q_above is not None}} q_drop={{q_drop is not None}}"
            )
            if q_above is not None:
                _move_arm_wait(q_above, hold_slide, max_frames=90)
            if q_drop is not None:
                _move_arm_wait(q_drop, hold_slide, max_frames=60)
            _send_arm_grip(_read_q(), 0.0)
            _step_sim(20)
            if q_above is not None:
                _move_arm_wait(q_above, 0.0, max_frames=60)
            _move_arm_wait(q_obs, 0.0, max_frames=80)

            print("VP_FULL_RES:" + json.dumps({{
                "ok": True,
                "door": {door_name!r},
                "grip_why": grip_why,
                "n_frames": len(ests),
                "drop_ik_ok": q_drop is not None,
                "min_clr_cm": round(plan.min_clearance_m * 100.0, 2),
                "trace": trace,
            }}))
"""
    res = exec_remote(code, host=host, port=port, timeout=120.0)
    if res.get("traceback"):
        return {"ok": False, "reason": "vp_exec_error", "detail": "\n".join(res["traceback"])}
    lines = [l for l in (res.get("output") or "").splitlines() if l.startswith("VP_FULL_RES:")]
    if not lines:
        return {"ok": False, "reason": "vp_empty_response", "output": (res.get("output") or "")[-300:]}
    return json.loads(lines[-1][len("VP_FULL_RES:") :])
