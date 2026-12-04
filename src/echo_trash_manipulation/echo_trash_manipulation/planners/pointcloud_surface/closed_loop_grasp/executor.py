"""M6 폐루프 실행기 (상태머신, 저주파 재계획·히스테리시스, COMMIT, 실패 분류 RECOVER, 능동 관측).

상태머신:
  DETECT -> COARSE_APPROACH -> (BASE_ALIGN) -> OBSERVE -> PLAN
  -> PREGRASP_MOVE (저주파 재계획 + 히스테리시스) -> COMMIT (마지막 가설로 직선 진입)
  -> CLOSE (폭·접촉력/전류 감시) -> VERIFY (소량 리프트 재확인) -> LIFT
  실패 시 -> RECOVER -> OBSERVE (블랙리스트·월드 리셋·AMR 재배치 분기)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .candidate_gen import GraspCandidateGenerator
from .config import GraspSystemConfig
from .evaluator import GraspEvaluator
from .hypothesis import ObjectHypothesisEstimator
from .interfaces import AmrBaseController, ArmActuator, ObservationSource
from .kinematics import KinematicsVerifier
from .replay_log import AttemptLogger
from .types import (
    BaseAlignRequest,
    ExecResult,
    ExecStage,
    FailureType,
    Grasp,
    ObjectHypothesis,
    ScoredGrasp,
    SensorFeedback,
    WorldModelSnapshot,
)
from .world_model import WorldModelBuilder


@dataclass
class _BlacklistEntry:
    tcp_xy: np.ndarray
    theta_rad: float
    expires_at_s: float
    reason: FailureType


class ClosedLoopGraspExecutor:
    """M1~M5를 통합 구동하는 M6 폐루프 파지 실행기."""

    def __init__(
        self,
        cfg: GraspSystemConfig,
        obs_source: ObservationSource,
        arm: ArmActuator,
        amr: AmrBaseController,
        verifier: KinematicsVerifier,
        logger: Optional[AttemptLogger] = None,
    ) -> None:
        self.cfg = cfg
        self.obs_source = obs_source
        self.arm = arm
        self.amr = amr
        self.verifier = verifier
        self.logger = logger

        self.wm_builder = WorldModelBuilder(cfg)
        self.hyp_estimator = ObjectHypothesisEstimator(cfg)
        self.cand_gen = GraspCandidateGenerator(cfg)
        self.evaluator = GraspEvaluator(cfg)

        self.stage: ExecStage = ExecStage.DETECT
        self._blacklist: List[_BlacklistEntry] = []
        self._current_target: Optional[ScoredGrasp] = None
        self._last_replan_s: float = -1e9
        self._last_wm: Optional[WorldModelSnapshot] = None
        self._last_hyp: Optional[ObjectHypothesis] = None
        self._q_watch: Optional[np.ndarray] = None
        self.trace: List[Dict[str, Any]] = []

    def _log_event(self, stage: ExecStage, event: str, payload: Optional[Dict[str, Any]] = None) -> None:
        rec = {"t": round(time.time(), 3), "stage": stage.value, "event": event, **(payload or {})}
        self.trace.append(rec)
        if self.logger is not None:
            self.logger.append(rec)

    def _is_blacklisted(self, grasp: Grasp, now_s: float) -> bool:
        ecfg = self.cfg.executor
        self._blacklist = [b for b in self._blacklist if b.expires_at_s > now_s]
        for b in self._blacklist:
            d_xy = float(np.linalg.norm(grasp.tcp_grasp_base[:2] - b.tcp_xy))
            d_th = abs(float((grasp.closing_theta_rad - b.theta_rad + np.pi / 2) % np.pi - np.pi / 2))
            if d_xy <= ecfg.blacklist_pos_radius_m and d_th <= ecfg.blacklist_theta_rad:
                return True
        return False

    def _add_blacklist(self, grasp: Grasp, now_s: float, reason: FailureType) -> None:
        self._blacklist.append(
            _BlacklistEntry(
                tcp_xy=grasp.tcp_grasp_base[:2].copy(),
                theta_rad=grasp.closing_theta_rad,
                expires_at_s=now_s + self.cfg.executor.blacklist_ttl_s,
                reason=reason,
            )
        )

    def _select_nbv_scan_pose(self, hyp: ObjectHypothesis) -> np.ndarray:
        """불확실성이 가장 큰 방향(max dir_uncertainty)을 해소할 수 있는 능동 관측(NBV) 카메라 위치."""
        ecfg = self.cfg.executor
        worst_idx = int(np.argmax(hyp.dir_uncertainty))
        th_unc = float(hyp.thetas_rad[worst_idx])
        # 불확실한 폭 방향에 수직인 시선에서 내려다보면 양쪽 끝 실루엣이 드러남
        perp_dir = np.array([-np.sin(th_unc), np.cos(th_unc)], dtype=float)
        # 로봇 베이스(원점) 쪽 반구를 선택해 팔 도달성 유지
        if float(np.dot(perp_dir, -hyp.center_xy)) < 0.0:
            perp_dir = -perp_dir
        elev = float(np.radians(ecfg.nbv_scan_elev_deg))
        horiz = ecfg.nbv_scan_dist_m * np.cos(elev)
        dz = ecfg.nbv_scan_dist_m * np.sin(elev)
        return np.array(
            [
                hyp.center_xy[0] + perp_dir[0] * horiz,
                hyp.center_xy[1] + perp_dir[1] * horiz,
                hyp.floor_z_m + hyp.height_m + dz,
            ],
            dtype=float,
        )

    def _observe_once(self) -> Tuple[Optional[WorldModelSnapshot], Optional[ObjectHypothesis]]:
        obs = self.obs_source.get_observation()
        if obs is None:
            return self._last_wm, self._last_hyp
        wm = self.wm_builder.update(obs)
        hyp = self.hyp_estimator.estimate(wm)
        self._last_wm = wm
        self._last_hyp = hyp
        return wm, hyp

    def _plan_candidates(
        self,
        wm: WorldModelSnapshot,
        hyp: ObjectHypothesis,
        q_cur: np.ndarray,
        now_s: float,
    ) -> Tuple[List[ScoredGrasp], List[ScoredGrasp]]:
        """M3 -> M4(블랙리스트 제외) -> M5 검증 수행 후 (전체 검증 목록, IK 통과 목록) 반환."""
        prev_g = self._current_target.grasp if self._current_target is not None else None
        cands = self.cand_gen.generate(hyp, wm, prev_best=prev_g)
        cands = [c for c in cands if not self._is_blacklisted(c, now_s)]
        if not cands:
            return [], []
        scored = self.evaluator.evaluate_batch(
            cands, wm, hyp, reachability_score_fn=self.verifier.reachability_score
        )
        verified = self.verifier.verify_batch(scored, q_cur)
        feasible = [s for s in verified if s.ik_feasible]
        return verified, feasible

    def _should_replace_target(self, new_best: ScoredGrasp) -> bool:
        """히스테리시스: 새 1등 후보가 기존 목표보다 충분히 좋을 때만 교체."""
        if self._current_target is None:
            return True
        if new_best.grasp.symmetry_group_id == self._current_target.grasp.symmetry_group_id:
            return True
        return (new_best.total_score - self._current_target.total_score) >= self.cfg.executor.hysteresis_margin

    def _recover(
        self,
        failure: FailureType,
        now_s: float,
        verified: Optional[List[ScoredGrasp]] = None,
    ) -> ExecStage:
        """실패 유형별 RECOVER 분기 (설계서 4장 M6 준수)."""
        self.stage = ExecStage.RECOVER
        self._log_event(ExecStage.RECOVER, "recover_triggered", {"failure_type": failure.value})

        if failure == FailureType.NO_CANDIDATE:
            # 후보 없음 -> AMR 재배치 시도 또는 재관측
            if self._last_hyp is not None:
                req = self.verifier.suggest_base_alignment(verified or [], self._last_hyp.center_xy)
                if req is not None:
                    if self.amr.align_base(req):
                        # AMR 이동 후에는 오도메트리를 믿지 않고 월드 모델 리셋 후 재관측
                        self.wm_builder.reset_object_layer()
                        self.hyp_estimator.reset()
                        self._current_target = None
            return ExecStage.OBSERVE

        if failure == FailureType.IK_INFEASIBLE:
            # IK 불가 -> AMR 가상 베이스 재배치 요청 후 월드 리셋 + 재관측
            if self._last_hyp is not None:
                req = self.verifier.suggest_base_alignment(verified or [], self._last_hyp.center_xy)
                if req is not None:
                    self._log_event(ExecStage.BASE_ALIGN, "base_align_request", {"delta_xy": req.delta_base_xy, "reason": req.reason})
                    if self.amr.align_base(req):
                        self.wm_builder.reset_object_layer()
                        self.hyp_estimator.reset()
                        self._current_target = None
            return ExecStage.OBSERVE

        if failure in (FailureType.CLOSE_FAILED, FailureType.LIFT_SLIP):
            # 닫힘 실패 / 리프트 미끄러짐 -> 개방 + 해당 영역 블랙리스트 등록 후 관측 자세로 복귀
            self.arm.set_gripper_width(self.cfg.gripper.max_open_width_m, compliant=False)
            if self._current_target is not None:
                self._add_blacklist(self._current_target.grasp, now_s, failure)
            self._current_target = None
            if self._q_watch is not None:
                self.arm.move_joints(self._q_watch, speed_scale=0.8)
            return ExecStage.OBSERVE

        if failure in (FailureType.UNEXPECTED_CONTACT, FailureType.OBJECT_MOVED):
            # 예기치 않은 접촉 / 물체 이동 -> 물체 레이어 초기화 후 관측 자세로 복귀
            self.arm.set_gripper_width(self.cfg.gripper.max_open_width_m, compliant=False)
            self.wm_builder.reset_object_layer()
            self.hyp_estimator.reset()
            self._current_target = None
            if self._q_watch is not None:
                self.arm.move_joints(self._q_watch, speed_scale=0.8)
            return ExecStage.OBSERVE

        return ExecStage.OBSERVE

    def run_cycle(self, dry_run: bool = False) -> ExecResult:
        """DETECT -> ... -> LIFT (또는 최대 재시도 초과 시 ABORT) 전체 폐루프 1회 실행."""
        ecfg = self.cfg.executor
        gcfg = self.cfg.gripper
        retries = 0
        self.stage = ExecStage.DETECT
        self._q_watch = self.arm.get_joint_positions().copy()

        while (ecfg.max_retries is None) or (retries <= ecfg.max_retries):
            now_s = float(self._last_wm.timestamp_s) if self._last_wm is not None else 0.0

            # 1) DETECT / OBSERVE
            if self.stage in (ExecStage.DETECT, ExecStage.COARSE_APPROACH, ExecStage.OBSERVE):
                wm, hyp = self._observe_once()
                if wm is None or hyp is None:
                    self._log_event(self.stage, "no_observation")
                    return ExecResult(self.stage, False, FailureType.NO_CANDIDATE, message="No valid observation")
                self._log_event(
                    ExecStage.OBSERVE,
                    "hypothesis_updated",
                    {
                        "center_xy": np.round(hyp.center_xy, 3).tolist(),
                        "mean_unc_m": round(float(np.mean(hyp.dir_uncertainty)), 4),
                        "needs_more": hyp.needs_more_observation,
                    },
                )
                # 불확실성이 크면 능동 관측(NBV) 1회 추가 수행
                if hyp.needs_more_observation:
                    nbv_cam = self._select_nbv_scan_pose(hyp)
                    self._log_event(ExecStage.OBSERVE, "nbv_scan_selected", {"cam_xyz": np.round(nbv_cam, 3).tolist()})
                    wm2, hyp2 = self._observe_once()
                    if wm2 is not None and hyp2 is not None:
                        wm, hyp = wm2, hyp2
                self.stage = ExecStage.PLAN

            assert self._last_wm is not None and self._last_hyp is not None
            wm, hyp = self._last_wm, self._last_hyp
            now_s = float(wm.timestamp_s)
            q_cur = self.arm.get_joint_positions()

            # 2) PLAN (M3 + M4 + M5)
            if self.stage == ExecStage.PLAN:
                verified, feasible = self._plan_candidates(wm, hyp, q_cur, now_s)
                if not verified:
                    retries += 1
                    self.stage = self._recover(FailureType.NO_CANDIDATE, now_s, verified)
                    continue
                if not feasible:
                    retries += 1
                    self.stage = self._recover(FailureType.IK_INFEASIBLE, now_s, verified)
                    continue

                best = feasible[0]
                if self._should_replace_target(best):
                    self._current_target = best
                self._last_replan_s = now_s
                self._log_event(
                    ExecStage.PLAN,
                    "grasp_selected",
                    {
                        "grasp_id": self._current_target.grasp.grasp_id,
                        "type": self._current_target.grasp.grasp_type.value,
                        "score": round(self._current_target.total_score, 3),
                        "ik_pass_count": len(feasible),
                    },
                )
                self.stage = ExecStage.PREGRASP_MOVE

            # 3) PREGRASP_MOVE (Hover -> Pre-grasp 전체 구간 비블로킹 연속 서보 + 3D 거리 기준 실시간 추적)
            assert self._current_target is not None
            if self.stage == ExecStage.PREGRASP_MOVE:
                self.arm.set_gripper_width(self._current_target.grasp.pre_open_width_m, compliant=False)
                assert self._current_target.q_pre is not None

                def _compute_hover_q(tgt: ScoredGrasp) -> Optional[np.ndarray]:
                    T_h = tgt.grasp.T_pre_base.copy()
                    T_h[2, 3] += 0.22
                    assert tgt.q_pre is not None
                    q_h, ok_h, _ = self.verifier.backend.ik(T_h, tgt.q_pre, iters=50)
                    return q_h if ok_h else None

                q_hover = _compute_hover_q(self._current_target)
                servo_phase = "hover" if q_hover is not None else "pregrasp"
                servo_failed = False

                for _step in range(32):
                    assert self._current_target.q_pre is not None
                    q_goal = q_hover if (servo_phase == "hover" and q_hover is not None) else self._current_target.q_pre
                    ok_s, reached = self.arm.step_toward_joints(
                        q_goal,
                        speed_scale=0.6 if dry_run else 0.85,
                        dt_s=0.25,
                    )
                    if not ok_s:
                        retries += 1
                        self.stage = self._recover(FailureType.UNEXPECTED_CONTACT, now_s)
                        servo_failed = True
                        break

                    # 3D 직선 거리(TCP <-> 물체 중심) 확인 -> COMMIT 거리 이내 진입 시 관측 종료 후 직선 진입
                    tcp_now = self.verifier.backend.fk(self.arm.get_joint_positions())[-1][:3, 3]
                    obj_ref_3d = np.array([hyp.center_xy[0], hyp.center_xy[1], hyp.floor_z_m + 0.5 * hyp.height_m])
                    dist_3d = float(np.linalg.norm(tcp_now - obj_ref_3d))
                    if servo_phase == "pregrasp" and dist_3d <= ecfg.commit_distance_m:
                        self._log_event(ExecStage.PREGRASP_MOVE, "commit_distance_reached", {"dist_3d_m": round(dist_3d, 3)})
                        break

                    # 이동 중 실시간 관측 및 저주파 재계획 (쓰레기 위치/형태 지속 추적)
                    prev_center = hyp.center_xy.copy()
                    wm_new, hyp_new = self._observe_once()
                    if wm_new is not None and hyp_new is not None:
                        hyp = hyp_new
                        if float(np.linalg.norm(hyp_new.center_xy - prev_center)) > 0.12:
                            retries += 1
                            self.stage = self._recover(FailureType.OBJECT_MOVED, float(wm_new.timestamp_s))
                            servo_failed = True
                            break
                        if (wm_new.timestamp_s - self._last_replan_s) >= ecfg.replan_interval_s:
                            _, feas_new = self._plan_candidates(
                                wm_new, hyp_new, self.arm.get_joint_positions(), float(wm_new.timestamp_s)
                            )
                            self._log_event(
                                ExecStage.PREGRASP_MOVE,
                                "live_replan_tick",
                                {
                                    "phase": servo_phase,
                                    "dist_3d_m": round(dist_3d, 3),
                                    "center_xy": np.round(hyp_new.center_xy, 3).tolist(),
                                    "mean_unc_m": round(float(np.mean(hyp_new.dir_uncertainty)), 4),
                                    "ik_pass": len(feas_new),
                                },
                            )
                            if feas_new and self._should_replace_target(feas_new[0]):
                                self._current_target = feas_new[0]
                                q_hover = _compute_hover_q(self._current_target)
                                self._log_event(ExecStage.PREGRASP_MOVE, "replan_switched", {"new_id": feas_new[0].grasp.grasp_id})
                            self._last_replan_s = float(wm_new.timestamp_s)

                    if reached:
                        if servo_phase == "hover":
                            servo_phase = "pregrasp"
                        else:
                            break

                if servo_failed:
                    continue
                self.stage = ExecStage.COMMIT

            # 4) COMMIT (직선 진입 + 접촉력 감시 + 진입 중 물체 급이동 감지 시 즉시 재추적)
            if self.stage == ExecStage.COMMIT:
                self._log_event(ExecStage.COMMIT, "commit_enter", {"grasp_id": self._current_target.grasp.grasp_id})
                assert self._current_target.q_path is not None
                commit_aborted = False
                for q_wp in self._current_target.q_path:
                    ok_wp = self.arm.move_joints(q_wp, speed_scale=0.4 if dry_run else 0.7)
                    if not ok_wp:
                        retries += 1
                        self.stage = self._recover(FailureType.UNEXPECTED_CONTACT, now_s)
                        commit_aborted = True
                        break
                    # 진입 도중 아직 카메라에 물체가 보이면 위치가 크게 밀렸는지 확인
                    if not ecfg.commit_object_moved_check:
                        continue
                    prev_c = hyp.center_xy.copy()
                    wm_c, hyp_c = self._observe_once()
                    if wm_c is not None and hyp_c is not None:
                        if float(np.linalg.norm(hyp_c.center_xy - prev_c)) > 0.10:
                            retries += 1   # 재시도 횟수에 포함 (이전엔 빠져 있어 max_retries 가 지켜지지 않음)
                            self.stage = self._recover(FailureType.OBJECT_MOVED, float(wm_c.timestamp_s))
                            commit_aborted = True
                            break
                if commit_aborted:
                    continue
                if dry_run:
                    self.stage = ExecStage.DONE
                    return ExecResult(
                        ExecStage.DONE, True, FailureType.NONE,
                        grasp_id=self._current_target.grasp.grasp_id,
                        message="Dry-run approach & COMMIT verified",
                    )
                self.stage = ExecStage.CLOSE

            # 5) CLOSE (컴플라이언스 닫기 + 폭/접촉력/전류 성공 판정)
            if self.stage == ExecStage.CLOSE:
                fb: SensorFeedback = self.arm.set_gripper_width(0.0, compliant=True)
                self._log_event(
                    ExecStage.CLOSE,
                    "gripper_closed",
                    {"width_m": round(fb.gripper_width_m, 4), "force_n": round(fb.contact_force_n, 2)},
                )
                if fb.unexpected_contact:
                    retries += 1
                    self.stage = self._recover(FailureType.UNEXPECTED_CONTACT, now_s)
                    continue
                # 빈 파지(폭이 0 근처) 또는 예상보다 너무 넓게 멈춤
                too_empty = fb.gripper_width_m <= gcfg.close_width_empty_m
                too_wide = fb.gripper_width_m > (self._current_target.grasp.pre_open_width_m + gcfg.close_width_over_margin_m)
                if too_empty or too_wide:
                    retries += 1
                    self.stage = self._recover(FailureType.CLOSE_FAILED, now_s)
                    continue
                self.stage = ExecStage.VERIFY

            # 6) VERIFY (소량 리프트 후 미끄러짐 재확인)
            if self.stage == ExecStage.VERIFY:
                assert self._current_target.q_grasp is not None
                T_ver = self._current_target.grasp.T_grasp_base.copy()
                T_ver[2, 3] += ecfg.verify_lift_m
                q_ver, ok_v, _ = self.verifier.backend.ik(T_ver, self._current_target.q_grasp, iters=50)
                if ok_v:
                    self.arm.move_joints(q_ver, speed_scale=0.5)
                fb_ver = self.arm.read_sensor_feedback()
                self._log_event(
                    ExecStage.VERIFY,
                    "verify_lift_checked",
                    {"width_m": round(fb_ver.gripper_width_m, 4), "force_n": round(fb_ver.contact_force_n, 2)},
                )
                if fb_ver.gripper_width_m <= gcfg.close_width_empty_m or fb_ver.contact_force_n < (0.5 * gcfg.contact_force_thresh_n):
                    retries += 1
                    self.stage = self._recover(FailureType.LIFT_SLIP, now_s)
                    continue
                self.stage = ExecStage.LIFT

            # 7) LIFT (최종 인양)
            if self.stage == ExecStage.LIFT:
                assert self._current_target.q_grasp is not None
                # 한 번에 final_lift_m 를 풀면 IK 가 수렴 못 해 팔이 안 움직이고도 '성공' 처리됐음 → 4 cm 씩 현재 자세 시드로 나눠 올림
                T0 = self._current_target.grasp.T_grasp_base.copy()
                q_l = self.arm.get_joint_positions()
                lifted = ecfg.verify_lift_m
                step = 0.04
                h = ecfg.verify_lift_m
                while h + 1e-6 < ecfg.final_lift_m:
                    h = min(ecfg.final_lift_m, h + step)
                    T_h = T0.copy()
                    T_h[2, 3] += h
                    q_n, ok_n, _ = self.verifier.backend.ik(T_h, q_l, iters=80)
                    if not ok_n or not self.arm.move_joints(q_n, speed_scale=0.5):
                        break
                    q_l, lifted = q_n, h
                fb_end = self.arm.read_sensor_feedback()
                self._log_event(ExecStage.LIFT, "lift_done", {"lifted_m": round(lifted, 3), "target_m": ecfg.final_lift_m,
                                                              "width_m": round(fb_end.gripper_width_m, 4), "force_n": round(fb_end.contact_force_n, 2)})
                if fb_end.gripper_width_m <= gcfg.close_width_empty_m or fb_end.contact_force_n < (0.5 * gcfg.contact_force_thresh_n):
                    retries += 1
                    self.stage = self._recover(FailureType.LIFT_SLIP, now_s)
                    continue
                self.stage = ExecStage.DONE
                self._log_event(ExecStage.DONE, "grasp_succeeded", {"grasp_id": self._current_target.grasp.grasp_id, "lifted_m": round(lifted, 3)})
                return ExecResult(
                    stage=ExecStage.DONE,
                    success=True,
                    failure_type=FailureType.NONE,
                    sensor=fb_end,
                    grasp_id=self._current_target.grasp.grasp_id,
                    message=f"Grasp & lift succeeded (lifted {lifted:.2f} m of {ecfg.final_lift_m:.2f} m)",
                )

        self.stage = ExecStage.ABORT
        return ExecResult(
            stage=ExecStage.ABORT,
            success=False,
            failure_type=FailureType.NO_CANDIDATE,
            message=f"Exceeded max_retries={ecfg.max_retries}",
        )
