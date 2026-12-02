"""vision_pick 한 번 실행 — Isaac Sim 안에서 도는 부분 (12-02 jhk 정리, 원본: nav_vision_bridge.py 의 원격 코드 문자열)

왜 따로 뺐나:
  예전에는 이 내용 전체(약 700줄)가 nav_vision_bridge.py 안의 f-문자열이었음 → 중괄호를 {{ }} 로 써야 하고,
  문법 검사·읽기가 어려웠음. 이제는 보통 파이썬 모듈이고, 브리지는 짧은 호출 코드만 Isaac 소켓으로 보냄.

YOLO 는 Isaac 밖에서 (12-02 사용자: 우리 yolo_detect 처럼 ~/venvs/yolo):
  Isaac 파이썬에는 ultralytics 를 안 깜. 그래서 실행을 '촬영할 때마다 멈추는' 제너레이터로 만듦.
      start(params)      → 관측 자세·촬영 → {"need_detect": {"stage", "frames_file"}}   (프레임 .npz)
      바깥(브리지)        → frames_file 로 YOLO-Seg → segs .npz
      resume(segs_file)  → 추정·계획·(재스캔이면 또 need_detect)·파지·적재 → {"done": True, "result": {...}}
      abort()            → 중간 실패 시 정리
  Isaac 은 바깥 YOLO 도는 동안 물리 스텝을 안 하므로 (소켓 호출 사이) 장면은 그대로 멈춰 있음.

단계 (원본과 같은 순서·값):
  M0 준비 → M1/M2 관측(손목 D455 3프레임 + YOLO-Seg) → M3 PCA Lock → M5 계획
  → (pitch_rescan) 경사 재스캔 → DESCEND(촉각 조기 정지) → GRASP(85 N) → LIFT/CARRY/DROP(65 N 아래면 더 조임) → 관측 자세

12-02 통합(Part 1/4 흐름에 맞춤)으로 바뀐 점:
  - 봉투 클래스만 사용: 4클래스 모델(v2/v6/v9)에서 'trash_bag' 만 (v9 는 그리퍼 손가락을 소화기로 높게 잡음)
  - 목표 봉투 지정: target_xy_world 가 오면 그 근처 봉투를 고름 (한 구역 봉투 여러 개)
  - 베이스 순간이동 제거: 예전 vertical_repos 는 차체를 set_root_transforms 로 옮겼음 →
    이제 실패하면 M4 로 '갈 자리'만 계산해 suggested_base_pose 로 돌려주고, 실제 이동은 미션(REPOSITION)이 함
  - 끝나면 디버그 마커 숨김 (다음 YOLO 다시 인식 화면에 색 점이 찍혀 오인식 — 12-02 문3)
  - 시뮬 정답(GT) 평가용 봉투 경로를 인자로 받음 (평가 기록에만 씀, 알고리즘 입력 아님)
"""
from __future__ import annotations

import builtins
import json
import os
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

FORCE_HOLD_MIN_N = 65.0          # LIFT·CARRY·DROP 중 두 손가락 중 약한 쪽이 이보다 작으면 더 조임
SLIDE_MAX_M = 0.118              # 슬라이드 최대 (더 조일 수 있는 한계)
LIFT_PRELOAD_M = 0.008           # LIFT 직전 미리 더 조이는 양
SUGGEST_MIN_MOVE_M = 0.03        # 이보다 가까운 '갈 자리'는 제안 안 함 (제자리)
TRAY_SLOTS_AL = [(0.15, 0.105), (0.15, -0.105), (0.12, 0.0)]   # 바구니 칸 (Arm 쪽 거리, 왼쪽) m — nav_pick_bag.py 규격
DROP_Z_W = (0.98, 0.92, 0.86)    # 투입 높이 후보 (월드 z)
DROP_PITCH_DEG = (70.0, 58.0, 48.0, 38.0, 90.0)


class _Job:
    """한 번의 파지 실행 상태 (Isaac 물리 뷰·설정·기록)"""

    def __init__(self, p: Dict[str, Any]) -> None:
        import omni.kit.app
        import omni.usd
        from isaacsim.core.simulation_manager import SimulationManager

        from .config import VisionPickConfig

        self.p = p
        self.app = omni.kit.app.get_app()
        self.st = omni.usd.get_context().get_stage()
        self.door = p["door_name"]
        self.mode = p["vp_mode"]
        self.slot = int(p.get("slot_idx", 0))
        self.sha = p.get("git_sha", "")
        self.out_dir = p["out_dir"]
        os.makedirs(self.out_dir, exist_ok=True)
        self.trace: List[str] = []
        self.live_log = os.path.join(self.out_dir, "live_trace.log")
        self.telemetry: List[Dict[str, Any]] = []
        self.fh_count = 0                 # 힘 유지로 더 조인 횟수
        self.imgs = {"observe_img": "", "rescan_img": "", "grasp_img": "", "kin_img": "", "ts_img": ""}
        self.info: Dict[str, Any] = {"repositioned": False, "rescan_applied": False,
                                     "rescan_delta_pos_cm": "", "rescan_delta_yaw_deg": "",
                                     "gt_pos_err_cm": "", "gt_bag_dz_cm": "", "gt_in_basket": ""}

        self._disable_front_camera()
        base = VisionPickConfig()
        # D455 320x240 (FPS) + 모델 + 접근 방식. vertical_repos = 수직만 (재배치는 미션이)
        approach = "vertical_only" if self.mode == "vertical_repos" else self.mode
        self.cfg = replace(base,
                           camera=replace(base.camera, resolution=(320, 240)),
                           perception=replace(base.perception, yolo_model_path=p["model_path"]),
                           motion=replace(base.motion, approach_mode=approach))

        self.sv = SimulationManager.get_physics_sim_view()
        self.v = self.sv.create_articulation_view(self.cfg.robot.base_link_path)
        dofs = list(self.v.shared_metatype.dof_names)
        self.lnks = list(self.v.shared_metatype.link_names)
        self.ai = [dofs.index(j) for j in self.cfg.robot.arm_joints]
        self.si = [dofs.index(j) for j in self.cfg.robot.gripper_joints]
        self.idx0 = np.array([0], dtype=np.int32)
        arm = self.cfg.robot.arm_prim_path
        self.cv_neg = self.sv.create_rigid_contact_view(f"{arm}/Tool_2FGP20/FingerNegative", [])
        self.cv_pos = self.sv.create_rigid_contact_view(f"{arm}/Tool_2FGP20/FingerPositive", [])
        self.kin_ctx: Dict[str, Any] = {"kin": None, "T_ba": None}

        self.n_capture = 0                # 촬영 요청 번호 (파일 이름)
        self.gt_path = p.get("gt_bag_path")
        self.gt_before = self.gt_bag_pos()

    # --- 기록 -------------------------------------------------------------------
    def emit(self, msg: str) -> None:
        self.trace.append(msg)
        try:
            with open(self.live_log, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        except Exception:  # noqa: BLE001
            pass

    def _disable_front_camera(self) -> None:
        # [FPS] 미사용 전면 카메라 RenderProduct 끔 (Nav2 LiDAR 는 유지)
        for hn in ("FrontCamRenderProduct", "FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo"):
            hp = self.st.GetPrimAtPath(f"/World/arm_amr/ROS_Sensors/{hn}")
            if hp.IsValid() and hp.IsActive():
                hp.SetActive(False)

    def gt_bag_pos(self) -> Optional[np.ndarray]:
        """시뮬 정답 봉투 위치 (평가 기록용, 알고리즘 입력 아님)"""
        if not self.gt_path:
            return None
        try:
            rb = self.sv.create_rigid_body_view(self.gt_path)
            return np.asarray(rb.get_transforms(), dtype=np.float64).reshape(-1)[:3]
        except Exception:  # noqa: BLE001
            try:
                from pxr import UsdGeom
                pr = self.st.GetPrimAtPath(self.gt_path)
                if pr.IsValid():
                    return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(pr), dtype=float).T[:3, 3]
            except Exception:  # noqa: BLE001
                pass
        return None

    # --- 팔·그리퍼 ---------------------------------------------------------------
    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.app.update()

    def read_q(self) -> np.ndarray:
        return np.asarray(self.v.get_dof_positions(), dtype=np.float64).reshape(-1)[self.ai]

    def read_slides(self) -> np.ndarray:
        return np.asarray(self.v.get_dof_positions(), dtype=np.float64).reshape(-1)[self.si]

    def read_forces(self) -> np.ndarray:
        try:
            f0 = float(np.linalg.norm(self.cv_neg.get_net_contact_forces(1.0 / 60.0)))
            f1 = float(np.linalg.norm(self.cv_pos.get_net_contact_forces(1.0 / 60.0)))
            return np.array([f0, f1], dtype=np.float64)
        except Exception:  # noqa: BLE001
            return np.zeros(2, dtype=np.float64)

    def send(self, q_tgt: np.ndarray, slide_m: float) -> None:
        tg = self.v.get_dof_position_targets().reshape(1, -1).copy()
        tg[0, self.ai] = q_tgt.astype(np.float32)
        tg[0, self.si[0]] = float(slide_m)
        tg[0, self.si[1]] = -float(slide_m)
        self.v.set_dof_position_targets(tg, self.idx0)

    def rec(self, phase: str, slide_cmd_m: float) -> None:
        """시계열 기록 (TCP 높이·손가락 힘·슬라이드)"""
        if not phase:
            return
        q_now, sl, fc = self.read_q(), self.read_slides(), self.read_forces()
        tz = float("nan")
        kin, T_ba = self.kin_ctx["kin"], self.kin_ctx["T_ba"]
        if kin is not None and T_ba is not None:
            Th = kin.fk_links(T_ba, q_now)[-1]
            tz = float((Th[:3, 3] + Th[:3, :3] @ kin.tcp_in_housing)[2])
        self.telemetry.append({"phase": phase, "tcp_z": round(tz, 4) if np.isfinite(tz) else None,
                               "f_neg": round(float(fc[0]), 2), "f_pos": round(float(fc[1]), 2),
                               "s_cmd_cm": round(float(slide_cmd_m) * 100.0, 2),
                               "s_neg_cm": round(float(sl[0]) * 100.0, 2), "s_pos_cm": round(float(sl[1]) * 100.0, 2)})

    def _hold(self, slide: float, add_m: float) -> float:
        """힘 유지: 약한 손가락 힘 < 65 N 이면 슬라이드를 add_m 더 조임"""
        if float(np.min(self.read_forces())) < FORCE_HOLD_MIN_N and slide < SLIDE_MAX_M:
            self.fh_count += 1
            return min(SLIDE_MAX_M, slide + add_m)
        return slide

    def move(self, q_tgt, slide_m, max_frames=90, tol_rad=0.04, stop_force_n=0.0, phase="", force_hold=False) -> Tuple[bool, float]:
        """관절 목표까지 램프 이동. 반환 (손가락이 stop_force_n 넘게 닿았나, 마지막 슬라이드)"""
        q_start = self.read_q()
        ramp = max(1, int(max_frames * 0.45))
        slide = float(slide_m)
        for k in range(1, max_frames + 1):
            alpha = min(1.0, k / ramp)
            if force_hold and (k == 1 or k % 3 == 0):
                slide = self._hold(slide, 0.0025)
            self.send(q_start + (q_tgt - q_start) * alpha, slide)
            self.app.update()
            if phase and (k == 1 or k % 3 == 0):
                self.rec(phase, slide)
            if stop_force_n > 0.0 and float(np.max(self.read_forces())) >= stop_force_n:
                self.send(self.read_q(), slide)
                self.rec(phase, slide)
                return True, slide
            if float(np.max(np.abs(self.read_q() - q_tgt))) < tol_rad:
                self.rec(phase, slide)
                return False, slide
        return False, slide

    def move_smooth(self, q_path, slide_m, frames_per_wp=5, phase="LIFT", force_hold=True) -> float:
        """경유점 사이 멈춤 없이 연속 보간 (LIFT 끊김 방지) + 힘 유지"""
        slide = float(slide_m)
        if not q_path:
            return slide
        q_prev = self.read_q()
        for q_wp in q_path:
            for k in range(1, frames_per_wp + 1):
                if force_hold and (k == 1 or k == frames_per_wp):
                    slide = self._hold(slide, 0.003)
                self.send(q_prev + (q_wp - q_prev) * (k / float(frames_per_wp)), slide)
                self.app.update()
                if phase and k == frames_per_wp:
                    self.rec(phase, slide)
            q_prev = np.asarray(q_wp, dtype=np.float64)
        _, slide = self.move(q_path[-1], slide, max_frames=25, tol_rad=0.05, phase=phase, force_hold=force_hold)
        return slide

    # --- 관측 (M1 센서 + M2 YOLO + M3 추정) ----------------------------------------
    def capture(self, n_frames: int, stage: str):
        """[제너레이터] 손목 D455 n장 촬영 → .npz 저장 → yield (바깥에서 YOLO) → segs 받아 M3 추정.
        반환 dict: ests, logs, frame, seg, Twb, Twa, Tba (원본 capture 와 같은 뜻)"""
        from .debug_viz import hide_debug_markers
        from .frame_io import save_frames
        from .grasp_pose_estimator import estimate_grasp_single_frame
        from .sensor_interface import IsaacD455SensorInterface
        from .transforms import invert_se3, physx_pose7_xyzw_to_mat

        hide_debug_markers()
        sensor = IsaacD455SensorInterface(self.cfg.camera, self.cfg.robot)
        sensor.initialize()
        self.step(6)
        frames, twas = [], []
        try:
            for _ in range(n_frames):
                self.step(3)
                Tl = np.asarray(self.v.get_link_transforms(), dtype=np.float64).reshape(len(self.lnks), 7)
                twas.append(physx_pose7_xyzw_to_mat(Tl[self.lnks.index(self.cfg.robot.arm_base_link_name)]))
                frames.append(sensor.capture(self.v))
        finally:
            sensor.close()           # [FPS] 캡처 끝나면 D455 RenderProduct 해제
        self.n_capture += 1
        path = save_frames(os.path.join(self.out_dir, f"{self.door}_{self.n_capture:02d}_{stage}_frames.npz"), frames)
        segs = yield {"stage": stage, "frames_file": path}      # ← 바깥 YOLO 결과 (프레임마다 seg 또는 None)

        o: Dict[str, Any] = {"ests": [], "logs": [], "frame": None, "seg": None, "Twb": None, "Twa": None, "Tba": None}
        for fi, (frame, T_wa) in enumerate(zip(frames, twas)):
            seg = segs[fi] if fi < len(segs) else None
            o.update(frame=frame, Twb=frame.T_world_base, Twa=T_wa, Tba=invert_se3(frame.T_world_base) @ T_wa)
            if seg is None:
                o["logs"].append(f"f{fi}:no_det")
                continue
            est = estimate_grasp_single_frame(frame, seg, T_wa, self.cfg.estimator, robot_cfg=self.cfg.robot)
            if est is None:
                o["logs"].append(f"f{fi}:conf={seg.conf:.2f},pts={len(seg.pts_opt)},m3=None")
            else:
                o["ests"].append(est)
                o["seg"] = seg
                o["logs"].append(f"f{fi}:conf={seg.conf:.2f},pts={len(seg.pts_opt)},m3=ok")
        return o

    # --- 결과 ---------------------------------------------------------------------
    def result(self, ok: bool, reason: str = "", **extra) -> Dict[str, Any]:
        r: Dict[str, Any] = {"ok": ok, "door": self.door, "force_hold_steps": int(self.fh_count)}
        if reason:
            r["reason"] = reason
        r.update(self.info)
        r.update(self.imgs)
        r.update(extra)
        r["trace"] = self.trace
        return r

    def flush_telemetry(self) -> str:
        from .report_viz import save_execution_timeseries_report
        if not self.telemetry:
            return ""
        try:
            with open(os.path.join(self.out_dir, f"{self.door}_telemetry.json"), "w", encoding="utf-8") as f:
                json.dump(self.telemetry, f, indent=2)
        except Exception:  # noqa: BLE001
            pass
        return save_execution_timeseries_report(
            os.path.join(self.out_dir, f"{self.door}_05_execution_timeseries.png"), self.telemetry,
            title=f"{self.door} | sha={self.sha} | mode={self.mode} | Execution Profile",
            early_contact_n=self.cfg.motion.early_contact_force_n, target_force_n=self.cfg.robot.target_pad_force_n)

    def suggest_base(self, locked, T_wb, T_ba, kin, col) -> Optional[Dict[str, Any]]:
        """M4: 봉투를 잡을 수 있는 차체 자리 계산만 (이동은 미션 REPOSITION). 없으면 None"""
        from .base_positioning import plan_amr_base_goal
        try:
            bg = plan_amr_base_goal(locked.pos_world_m, locked.yaw_world_rad, T_wb[:2, 3], T_ba, kin, col,
                                    self.cfg.robot, self.cfg.base_pos, self.cfg.motion)
        except Exception as e:  # noqa: BLE001
            self.emit(f"[M4 Suggest] 계산 실패 {e!r}")
            return None
        self.emit(f"[M4 Suggest] reachable={bg.ik_reachable} reason={bg.reason} move={bg.move_dist_m * 100:.1f}cm "
                  f"xy={np.round(bg.amr_world_xy, 3).tolist()} yaw={np.degrees(bg.amr_world_yaw_rad):.1f}deg")
        if not bg.ik_reachable or bg.move_dist_m < SUGGEST_MIN_MOVE_M:
            return None
        return {"frame": "world", "x": round(float(bg.amr_world_xy[0]), 3), "y": round(float(bg.amr_world_xy[1]), 3),
                "yaw_deg": round(float(np.degrees(bg.amr_world_yaw_rad)), 1)}

    # --- 전체 실행 -------------------------------------------------------------------
    def run(self):
        """[제너레이터] 촬영마다 yield {"stage", "frames_file"} → send(segs). 끝나면 return 결과 dict"""
        from .grasp_pose_estimator import fuse_multiframe_estimates
        from .kinematics_ik import CollisionChecker, M0609Kinematics
        from .motion_controller import plan_pick_trajectory
        from .report_viz import save_kinematics_plan_report, save_perception_report
        from .transforms import invert_se3

        cfg, door = self.cfg, self.door
        self.emit(f"[M0 Init] mode={self.mode} sha={self.sha} door={door} slot={self.slot} "
                  f"target={self.p.get('target_xy_world')} model={os.path.basename(str(self.p.get('model_path')))}")

        # 1) 관측 자세 → 3프레임 Lock
        self.q_obs = np.radians(cfg.motion.observe_joints_deg)
        self.move(self.q_obs, 0.0, max_frames=90)
        self.step(10)
        o = yield from self.capture(3, "observe")
        ests, f, seg = o["ests"], o["frame"], o["seg"]
        T_wb, T_wa, T_ba = o["Twb"], o["Twa"], o["Tba"]
        if f is not None and T_wb is not None:
            byaw = float(np.degrees(np.arctan2(T_wb[1, 0], T_wb[0, 0])))
            self.emit(f"[M1 Sensor] D455 320x240 (3f): valid_depth={f.valid_ratio * 100:.1f}%, "
                      f"AMR_base=[{T_wb[0, 3]:.2f}, {T_wb[1, 3]:.2f}, {byaw:.1f}deg]")
        self.emit(f"[M2 YOLO] valid={len(ests)}/3 (" + "; ".join(o["logs"]) + ")")
        if not ests or T_wb is None or T_wa is None:
            if f is not None:
                self.imgs["observe_img"] = save_perception_report(
                    os.path.join(self.out_dir, f"{door}_01_observe_fail.png"), f, seg, None,
                    [f"{door} | sha={self.sha} | {self.mode} | OBSERVE FAILED ({len(ests)}/3)"])
            return self.result(False, "yolo_or_m3_failed")

        locked = fuse_multiframe_estimates(ests, T_wb, T_wa, cfg.estimator) or ests[0]
        T_base_tcp = invert_se3(T_wb) @ locked.T_world_tcp
        if self.gt_before is not None:
            self.info["gt_pos_err_cm"] = round(float(np.linalg.norm(locked.pos_world_m[:2] - self.gt_before[:2]) * 100.0), 2)
        gt_err = self.info["gt_pos_err_cm"]
        self.emit(f"[M3 PCA/Lock] world={np.round(locked.pos_world_m, 3).tolist()} base={np.round(T_base_tcp[:3, 3], 3).tolist()} "
                  f"yaw={np.degrees(locked.yaw_world_rad):.1f}deg w={locked.width_minor_m * 100:.1f}cm "
                  f"z_surf={locked.z_surface_m * 100:.1f}cm std={float(np.linalg.norm(locked.std_pos_world_m)) * 100:.2f}cm"
                  + (f" (GT_xy_err={gt_err}cm)" if gt_err != "" else ""))
        self.imgs["observe_img"] = save_perception_report(
            os.path.join(self.out_dir, f"{door}_01_observe_report.png"), f, seg, locked,
            [f"{door} | sha={self.sha} | mode={self.mode} | OBSERVE_REFINE (valid={len(ests)}/3)",
             f"base={np.round(T_base_tcp[:3, 3], 3).tolist()} yaw={np.degrees(locked.yaw_world_rad):.1f}deg "
             f"w={locked.width_minor_m * 100:.1f}cm z_surf={locked.z_surface_m * 100:.1f}cm"])

        # 2) M5 계획 (+ pitch_rescan 이면 경사 재스캔)
        kin, col = M0609Kinematics(cfg.robot), CollisionChecker(cfg.robot)
        plan = plan_pick_trajectory(T_base_tcp, T_ba, self.read_q(), kin, col, cfg.motion)
        cand = " -> ".join(f"#{i + 1} {c['strategy']}@{c['pitch_deg']:.0f}deg:{'OK' if c['ok'] else c['reason']}({c['ms']:.0f}ms)"
                           for i, c in enumerate(plan.candidate_log[:5]))
        self.emit(f"[M5 Plan] ok={plan.ok} strat={plan.used_strategy}@{plan.used_pitch_deg:.1f}deg "
                  f"clr={plan.min_clearance_m * 100:.2f}cm desc={len(plan.q_descend_path or [])} "
                  f"lift={len(plan.q_lift_path or [])} | {cand}")
        if self.mode == "pitch_rescan" and plan.ok and plan.used_pitch_deg < 89.5 and plan.T_base_grasp is not None:
            plan, T_base_tcp, T_wb, T_wa, T_ba = yield from self._rescan(plan, locked, T_base_tcp, T_wb, T_wa, T_ba, kin, col)
        else:
            self.emit(f"[M4/Rescan] 생략 (mode={self.mode}, plan_ok={plan.ok}, pitch={plan.used_pitch_deg:.1f}deg)")
        self.kin_ctx.update(kin=kin, T_ba=T_ba)

        pts_viz = None
        if f is not None and seg is not None and len(seg.pts_opt) > 0:
            Tbc = np.asarray(f.T_base_cam_opt, dtype=np.float64)
            pts_viz = (np.asarray(seg.pts_opt, dtype=np.float64) @ Tbc[:3, :3].T) + Tbc[:3, 3]
        self.imgs["kin_img"] = save_kinematics_plan_report(
            os.path.join(self.out_dir, f"{door}_04_kinematics_plan.png"), kin, cfg.robot, T_ba, plan, pts_base=pts_viz,
            title=f"{door} | sha={self.sha} | mode={self.mode} | {plan.used_strategy} @ {plan.used_pitch_deg:.1f}deg")
        common = {"used_strategy": plan.used_strategy, "used_pitch_deg": round(plan.used_pitch_deg, 1),
                  "candidate_log": plan.candidate_log, "min_clr_cm": round(plan.min_clearance_m * 100.0, 2)}
        if not plan.ok:
            # 이 자리에서 IK 없음 → 갈 자리 제안 (미션이 이동 후 다시 요청)
            return self.result(False, f"plan_failed:{plan.reason}", pos_base=np.round(T_base_tcp[:3, 3], 3).tolist(),
                               suggested_base_pose=self.suggest_base(locked, T_wb, T_ba, kin, col), **common)

        # 3) 하강·파지
        ok_grip, grip_why, forces, slide = self._descend_and_grasp(plan, T_wb, T_base_tcp)
        common.update(grip_why=grip_why, forces_n=np.round(forces, 1).tolist())
        if not ok_grip:
            self.move(plan.q_pre, 0.0, max_frames=60)
            self.move(self.q_obs, 0.0, max_frames=60)
            self.imgs["ts_img"] = self.flush_telemetry()
            return self.result(False, f"grasp_failed:{grip_why}",
                               suggested_base_pose=self.suggest_base(locked, T_wb, T_ba, kin, col), **common)

        # 4) 들기 (미리 조임 + 힘 유지)
        s0 = slide
        slide = self.move_smooth(plan.q_lift_path, min(SLIDE_MAX_M, slide + LIFT_PRELOAD_M), frames_per_wp=5, phase="LIFT", force_hold=True)
        lift_forces = self.read_forces()
        gt_lift = self.gt_bag_pos()
        if self.gt_before is not None and gt_lift is not None:
            self.info["gt_bag_dz_cm"] = round(float((gt_lift[2] - self.gt_before[2]) * 100.0), 2)
        dz = self.info["gt_bag_dz_cm"]
        self.emit(f"[M5 Lift] wps={len(plan.q_lift_path)} slide={s0 * 100:.1f}->{slide * 100:.1f}cm force_hold={self.fh_count}회 "
                  f"lift_forces={np.round(lift_forces, 1).tolist()}N" + (f" GT_dZ={dz:+.1f}cm" if dz != "" else ""))
        self.imgs["grasp_img"] = _capture_viewport_snap(os.path.join(self.out_dir, f"{door}_03_grasp_lift.png"))
        self.step(3)
        common["lift_forces_n"] = np.round(lift_forces, 1).tolist()

        # 5) 바구니 투입
        return self._tray_load(slide, T_wb, T_ba, kin, col, common)

    def _rescan(self, plan, locked, T_base_tcp, T_wb, T_wa, T_ba, kin, col):
        """[제너레이터] [Track A - pitch_rescan] 경사 접근각이면 그 각도에서 다시 찍어 PCA/중심 보정 후 재계획"""
        from .grasp_pose_estimator import fuse_multiframe_estimates
        from .motion_controller import plan_pick_trajectory, plan_rescan_view_pose
        from .report_viz import save_perception_report
        from .transforms import invert_se3

        keep = (plan, T_base_tcp, T_wb, T_wa, T_ba)
        q_view = plan_rescan_view_pose(plan.T_base_grasp, T_ba, self.read_q(), kin, col, self.cfg.motion)
        if q_view is None:
            self.emit("[M4/Rescan] 경사 관측 자세 IK 없음 -> 초기 수직 PCA 유지")
            return keep
        self.move(q_view, 0.0, max_frames=80)
        self.step(8)
        o = yield from self.capture(2, "rescan")
        f2, seg2 = o["frame"], o["seg"]
        if not (o["ests"] and o["Twb"] is not None and o["Twa"] is not None):
            if f2 is not None:
                self.imgs["rescan_img"] = save_perception_report(
                    os.path.join(self.out_dir, f"{self.door}_02_rescan_fail.png"), f2, seg2, None,
                    [f"{self.door} | sha={self.sha} | RESCAN NO DET (" + "; ".join(o["logs"]) + ")"])
            self.emit("[M4/Rescan] 미검출(" + "; ".join(o["logs"]) + ") -> 초기 수직 PCA 유지")
            return keep
        locked2 = fuse_multiframe_estimates(o["ests"], o["Twb"], o["Twa"], self.cfg.estimator) or o["ests"][0]
        T_btcp2 = invert_se3(o["Twb"]) @ locked2.T_world_tcp
        dpos = float(np.linalg.norm(locked2.pos_world_m - locked.pos_world_m) * 100.0)
        dyaw = float(np.degrees((locked2.yaw_world_rad - locked.yaw_world_rad + 0.5 * np.pi) % np.pi - 0.5 * np.pi))
        dw = float((locked2.width_minor_m - locked.width_minor_m) * 100.0)
        self.info.update(rescan_delta_pos_cm=round(dpos, 2), rescan_delta_yaw_deg=round(dyaw, 1))
        if f2 is not None:
            self.imgs["rescan_img"] = save_perception_report(
                os.path.join(self.out_dir, f"{self.door}_02_rescan_report.png"), f2, seg2, locked2,
                [f"{self.door} | sha={self.sha} | RESCAN @ pitch={plan.used_pitch_deg:.1f}deg (valid={len(o['ests'])}/2)",
                 f"dPos={dpos:.2f}cm dYaw={dyaw:+.1f}deg dW={dw:+.1f}cm base={np.round(T_btcp2[:3, 3], 3).tolist()}"])
        plan2 = plan_pick_trajectory(T_btcp2, o["Tba"], self.read_q(), kin, col, self.cfg.motion)
        if not plan2.ok:
            self.emit(f"[M4/Rescan] 재계획 실패({plan2.reason}) dPos={dpos:.2f}cm -> 초기 계획 유지")
            return keep
        self.info["rescan_applied"] = True
        self.emit(f"[M4/Rescan] 적용: valid={len(o['ests'])}/2 dPos={dpos:.2f}cm dYaw={dyaw:+.1f}deg dW={dw:+.1f}cm "
                  f"-> strat={plan2.used_strategy}@{plan2.used_pitch_deg:.1f}deg clr={plan2.min_clearance_m * 100:.2f}cm")
        return plan2, T_btcp2, o["Twb"], o["Twa"], o["Tba"]

    def _descend_and_grasp(self, plan, T_wb, T_base_tcp):
        """PRE_GRASP → 선형 하강(촉각 조기 정지) → 점진 닫기(85 N) → 성공 판별"""
        from .debug_viz import show_grasp_debug_markers
        from .motion_controller import evaluate_grasp_success

        cfg = self.cfg
        try:   # 초소형 3D 마커 (YOLO 캡처 끝난 뒤라 인식 간섭 없음; 끝나면 hide)
            Tw_g = T_wb @ (plan.T_base_grasp if plan.T_base_grasp is not None else T_base_tcp)
            Tw_p = (T_wb @ plan.T_base_pre) if plan.T_base_pre is not None else None
            show_grasp_debug_markers(Tw_g[:3, 3], Tw_g[:3, :3], pre_grasp_offset_z_m=cfg.motion.pre_grasp_offset_z_m,
                                     pos_pre_world_m=(Tw_p[:3, 3] if Tw_p is not None else None), tiny=True)
        except Exception:  # noqa: BLE001
            pass
        self.move(plan.q_pre, 0.0, max_frames=90, phase="PRE_GRASP")
        hit_wp = -1
        for wi, q_wp in enumerate(plan.q_descend_path):
            hit, _ = self.move(q_wp, 0.0, max_frames=18, tol_rad=0.05, stop_force_n=cfg.motion.early_contact_force_n, phase="DESCEND")
            if hit:
                hit_wp = wi
                break
        self.emit(f"[M5 Descend] strat={plan.used_strategy}@{plan.used_pitch_deg:.1f}deg wps={len(plan.q_descend_path)} "
                  f"early_hit={hit_wp >= 0} (wp={hit_wp})")
        q_hold, slide = self.read_q(), 0.0
        for s_cmd in np.linspace(0.02, cfg.motion.gripper_slide_closed_m, 10):
            self.send(q_hold, float(s_cmd))
            self.step(6)
            slide = float(s_cmd)
            self.rec("GRASP", slide)
            if float(np.max(self.read_forces())) >= cfg.robot.target_pad_force_n:
                break
        self.step(10)
        self.rec("GRASP", slide)
        sl, fc = self.read_slides(), self.read_forces()
        ok, why = evaluate_grasp_success(sl, fc, cfg.motion, slide_cmd_m=np.array([slide, -slide]))
        self.emit(f"[M5 Grasp] ok={ok} why={why} cmd={slide * 100:.2f}cm slides={np.round(sl * 100, 2).tolist()}cm "
                  f"forces={np.round(fc, 1).tolist()}N")
        return ok, why, fc, slide

    def _tray_load(self, slide, T_wb, T_ba, kin, col, common):
        """Arm 쪽 바구니 칸 + 경사 투입 IK → 높은 경유점(q_carry)으로 운반 → 놓기 → 관측 자세"""
        from pxr import UsdGeom

        from .grasp_pose_estimator import build_pitched_2fgp20_rotation
        from .transforms import invert_se3

        T_wt = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.st.GetPrimAtPath("/World/tray_amr/base_link")), dtype=float).T
        tray_fwd = T_wt[:2, 0] / max(1e-6, float(np.linalg.norm(T_wt[:2, 0])))
        basket_c = T_wt[:2, 3] + tray_fwd * (-0.015)
        to_arm = T_wb[:2, 3] - basket_c
        to_arm = to_arm / max(1e-6, float(np.linalg.norm(to_arm)))
        to_left = np.array([-to_arm[1], to_arm[0]])
        a_off, l_off = TRAY_SLOTS_AL[self.slot % len(TRAY_SLOTS_AL)]
        drop_xy = basket_c + to_arm * a_off + to_left * l_off

        T_bw = invert_se3(T_wb)
        p_drop, q_above, q_drop, drop_pitch = None, None, None, None
        for z_w in DROP_Z_W:
            p_db = (T_bw @ np.array([drop_xy[0], drop_xy[1], z_w, 1.0]))[:3]
            v_xy = np.array([p_db[0] - T_ba[0, 3], p_db[1] - T_ba[1, 3], 0.0])
            rn = float(np.linalg.norm(v_xy))
            out_d = (v_xy / rn) if rn > 1e-6 else np.array([0.0, -1.0, 0.0])
            u_hz = np.array([-out_d[1], out_d[0], 0.0])
            for pd in DROP_PITCH_DEG:
                pr = np.radians(pd)
                R_d = build_pitched_2fgp20_rotation(out_d * float(np.cos(pr)) + np.array([0.0, 0.0, -float(np.sin(pr))]), u_hz)
                if R_d is None:
                    continue
                T_drop = np.eye(4)
                T_drop[:3, :3], T_drop[:3, 3] = R_d, p_db
                T_above = T_drop.copy()
                T_above[2, 3] += 0.14
                qa, _ = kin.solve_ik_tcp_multiseed(T_ba, T_above, self.read_q(), col_checker=col, min_floor_z_m=0.10, iters=80)
                if qa is None:
                    continue
                qd, _ = kin.solve_ik_tcp_multiseed(T_ba, T_drop, qa, col_checker=col, min_floor_z_m=0.10, iters=80)
                if qd is not None:
                    p_drop, q_above, q_drop, drop_pitch = p_db, qa, qd, pd
                    break
            if q_drop is not None:
                break
        self.emit(f"[Tray Load] slot={self.slot} drop_base={np.round(p_drop, 3).tolist() if p_drop is not None else None} "
                  f"drop_pitch={drop_pitch} q_above={q_above is not None} q_drop={q_drop is not None}")
        if q_drop is None or q_above is None:
            self.move(self.q_obs, 0.0, max_frames=80)
            self.imgs["ts_img"] = self.flush_telemetry()
            return self.result(False, "tray_drop_ik_failed", drop_ik_ok=False, gt_in_basket=False, **common)

        # 높은 운반 경유점: j1 은 지금(정면) 유지, j2~j6 만 q_above 높이(z≈1.11 m > 바구니 0.83 m)로 먼저 올림
        q_carry = q_above.copy()
        q_carry[0] = float(self.read_q()[0])
        q_above_s = q_above.copy()
        q_above_s[0] = q_carry[0] + float((q_above[0] - q_carry[0] + np.pi) % (2.0 * np.pi) - np.pi)    # j1 최단각
        q_drop_s = q_drop.copy()
        q_drop_s[0] = q_above_s[0] + float((q_drop[0] - q_above[0] + np.pi) % (2.0 * np.pi) - np.pi)
        _, slide = self.move(q_carry, slide, max_frames=75, phase="CARRY", force_hold=True)
        _, slide = self.move(q_above_s, slide, max_frames=85, phase="CARRY", force_hold=True)
        _, slide = self.move(q_drop_s, slide, max_frames=60, phase="DROP", force_hold=True)
        self.send(self.read_q(), 0.0)
        self.step(20)
        self.rec("DROP", 0.0)
        self.move(q_above_s, 0.0, max_frames=60)
        self.move(q_carry, 0.0, max_frames=75)
        self.move(self.q_obs, 0.0, max_frames=75)

        g = self.gt_bag_pos()
        if g is not None:
            rel = g[:2] - basket_c
            self.info["gt_in_basket"] = bool(g[2] > 0.45 and abs(float(np.dot(rel, to_arm))) < 0.34
                                             and abs(float(np.dot(rel, to_left))) < 0.42)
        self.emit(f"[Sim GT] pos_err={self.info['gt_pos_err_cm']}cm, bag_dz={self.info['gt_bag_dz_cm']}cm, "
                  f"in_basket={self.info['gt_in_basket']}, total_force_hold={self.fh_count}회")
        self.imgs["ts_img"] = self.flush_telemetry()
        return self.result(True, drop_ik_ok=True, drop_pitch_deg=drop_pitch, **common)


def _capture_viewport_snap(path: str) -> str:
    """활성 뷰포트 스냅샷 (실패해도 진행)"""
    try:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        vp = get_active_viewport()
        if vp is None:
            return ""
        capture_viewport_to_file(vp, path)
        return path
    except Exception:  # noqa: BLE001
        return ""


def _finish() -> None:
    """실행 끝·중단: 상태 지우고 디버그 마커 숨김 (다음 YOLO 다시 인식 화면에 색 점이 찍히지 않게)"""
    builtins._vp_job = None
    try:
        from .debug_viz import hide_debug_markers
        hide_debug_markers()
    except Exception:  # noqa: BLE001
        pass


def _advance(job: "_Job", segs: Optional[List[Any]]) -> Dict[str, Any]:
    try:
        req = next(job.gen) if segs is None else job.gen.send(segs)
        return {"need_detect": req}
    except StopIteration as e:
        _finish()
        return {"done": True, "result": e.value}
    except Exception:
        _finish()
        raise


def start(params: Dict[str, Any]) -> Dict[str, Any]:
    """새 실행 시작 → 첫 촬영 요청까지 진행"""
    builtins._vp_job = None
    job = _Job(params)
    job.gen = job.run()
    builtins._vp_job = job
    return _advance(job, None)


def resume(segs_file: str) -> Dict[str, Any]:
    """바깥 YOLO 결과(.npz)를 받아 이어서 진행 → 다음 촬영 요청 또는 끝"""
    from .frame_io import load_segs
    job = getattr(builtins, "_vp_job", None)
    if job is None:
        return {"done": True, "result": {"ok": False, "reason": "vp_no_job", "trace": []}}
    return _advance(job, load_segs(segs_file))


def abort() -> Dict[str, Any]:
    _finish()
    return {"aborted": True}
