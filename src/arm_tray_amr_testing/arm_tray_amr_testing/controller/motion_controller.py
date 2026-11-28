"""Ranger Mini motion controller (no-reverse) and dual-AMR collision guard (Controller)."""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from arm_tray_amr_testing.config.corridor_rooms import Pose2D
from arm_tray_amr_testing.controller.path_planner import distance_2d, normalize_angle


@dataclass(frozen=True)
class VelocityCmd:
    vx: float = 0.0
    wz: float = 0.0


class RangerMotionController:
    """후진 없이 제자리 회전 + 전진만으로 웨이포인트를 추종하는 제어기."""

    def __init__(
        self,
        max_lin_vel: float = 0.42,
        min_lin_vel: float = 0.08,
        max_ang_vel: float = 0.65,
        kp_lin: float = 0.85,
        kp_ang: float = 1.45,
        rotate_in_place_deg: float = 24.0,
        waypoint_tol_m: float = 0.18,
        goal_pos_tol_m: float = 0.08,
        goal_yaw_tol_deg: float = 5.0,
    ) -> None:
        self.max_lin_vel = max_lin_vel
        self.min_lin_vel = min_lin_vel
        self.max_ang_vel = max_ang_vel
        self.kp_lin = kp_lin
        self.kp_ang = kp_ang
        self.rotate_in_place_rad = math.radians(rotate_in_place_deg)
        self.waypoint_tol_m = waypoint_tol_m
        self.goal_pos_tol_m = goal_pos_tol_m
        self.goal_yaw_tol_rad = math.radians(goal_yaw_tol_deg)

    def compute_cmd(
        self,
        current: Pose2D,
        waypoints: List[Tuple[float, float]],
        wp_idx: int,
        final_yaw: Optional[float] = None,
    ) -> Tuple[VelocityCmd, int, bool]:
        if not waypoints:
            return VelocityCmd(0.0, 0.0), wp_idx, True

        idx = min(wp_idx, len(waypoints) - 1)
        is_last = idx == len(waypoints) - 1
        target_xy = waypoints[idx]
        dx = target_xy[0] - current.x
        dy = target_xy[1] - current.y
        dist = math.hypot(dx, dy)

        if (not is_last) and dist <= self.waypoint_tol_m:
            idx += 1
            is_last = idx == len(waypoints) - 1
            target_xy = waypoints[idx]
            dx = target_xy[0] - current.x
            dy = target_xy[1] - current.y
            dist = math.hypot(dx, dy)

        if is_last and dist <= self.goal_pos_tol_m:
            if final_yaw is None:
                return VelocityCmd(0.0, 0.0), idx, True
            yaw_err = normalize_angle(final_yaw - current.yaw)
            if abs(yaw_err) <= self.goal_yaw_tol_rad:
                return VelocityCmd(0.0, 0.0), idx, True
            wz = max(-self.max_ang_vel, min(self.max_ang_vel, self.kp_ang * yaw_err))
            if abs(wz) < 0.14:
                wz = math.copysign(0.14, wz)
            return VelocityCmd(0.0, wz), idx, False

        desired_heading = math.atan2(dy, dx)
        heading_err = normalize_angle(desired_heading - current.yaw)

        if abs(heading_err) > self.rotate_in_place_rad:
            wz = max(-self.max_ang_vel, min(self.max_ang_vel, self.kp_ang * heading_err))
            if abs(wz) < 0.16:
                wz = math.copysign(0.16, wz)
            return VelocityCmd(0.0, wz), idx, False

        vx = min(self.max_lin_vel, max(self.min_lin_vel, self.kp_lin * dist))
        vx *= max(0.35, math.cos(heading_err))
        wz = max(-self.max_ang_vel, min(self.max_ang_vel, self.kp_ang * heading_err))
        return VelocityCmd(vx=vx, wz=wz), idx, False


class DualAmrCollisionGuard:
    """Arm AMR 우선권 기반 실시간 충돌 방지 및 교착 해소 필터."""

    def __init__(
        self,
        hard_stop_dist_m: float = 0.98,
        slowdown_dist_m: float = 1.45,
        arm_emergency_dist_m: float = 0.85,
    ) -> None:
        self.hard_stop_dist_m = hard_stop_dist_m
        self.slowdown_dist_m = slowdown_dist_m
        self.arm_emergency_dist_m = arm_emergency_dist_m

    @staticmethod
    def _closing_speed_ratio(me: Pose2D, other: Pose2D, cmd: VelocityCmd) -> float:
        if cmd.vx <= 1e-4:
            return 0.0
        rel_x = other.x - me.x
        rel_y = other.y - me.y
        norm = math.hypot(rel_x, rel_y)
        if norm < 1e-6:
            return 1.0
        return (math.cos(me.yaw) * rel_x + math.sin(me.yaw) * rel_y) / norm

    def filter_commands(
        self,
        arm_pose: Pose2D,
        tray_pose: Pose2D,
        arm_cmd: VelocityCmd,
        tray_cmd: VelocityCmd,
        arm_arrived: bool,
    ) -> Tuple[VelocityCmd, VelocityCmd, str]:
        dist = distance_2d((arm_pose.x, arm_pose.y), (tray_pose.x, tray_pose.y))
        arm_closing = self._closing_speed_ratio(arm_pose, tray_pose, arm_cmd)
        tray_closing = self._closing_speed_ratio(tray_pose, arm_pose, tray_cmd)

        # Arm 도착 후 Tray가 뒤쪽 1열 정렬(1.05m) 중일 때
        if arm_arrived:
            if dist < 0.88 and tray_closing > 0.20:
                return VelocityCmd(0.0, 0.0), VelocityCmd(0.0, tray_cmd.wz), "tray_inline_guard"
            return VelocityCmd(0.0, 0.0), tray_cmd, "tray_aligning_behind"

        # 교착 해소: Arm 정면 앞을 Tray가 막고 있으면(일렬 배치 후 후방 이동 시 등)
        # Tray가 제자리 회전 포함 먼저 빠져나가 길을 터주도록 Tray에게 일시 우선권 부여
        if dist < self.slowdown_dist_m and arm_closing > 0.45 and tray_closing < 0.25:
            scale = 0.0 if dist <= self.arm_emergency_dist_m else max(0.2, (dist - self.arm_emergency_dist_m) / 0.5)
            return VelocityCmd(arm_cmd.vx * scale, arm_cmd.wz), tray_cmd, "deadlock_yield_to_tray"

        out_arm = arm_cmd
        out_tray = tray_cmd
        note = "clear"

        if dist < self.slowdown_dist_m and tray_closing > 0.15:
            if dist <= self.hard_stop_dist_m:
                out_tray = VelocityCmd(0.0, tray_cmd.wz * 0.5)
                note = "tray_yield_stop"
            else:
                ratio = (dist - self.hard_stop_dist_m) / (self.slowdown_dist_m - self.hard_stop_dist_m)
                out_tray = VelocityCmd(tray_cmd.vx * max(0.15, ratio), tray_cmd.wz)
                note = "tray_yield_slow"

        if dist <= self.arm_emergency_dist_m and arm_closing > 0.45:
            out_arm = VelocityCmd(0.0, arm_cmd.wz)
            note = "arm_emergency_stop"

        return out_arm, out_tray, note
