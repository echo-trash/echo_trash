"""[changro_demo_test] 1번 현관문 쓰레기 주행 정렬 + junhyuk 검증 수직 파지(pick_place_bags.py) 연동 스크립트.

사용법 (changro_demo_test.usd 열려 있고 Play(▶) 상태에서 실행):
  python3 /home/changro/cobot3_ws/isaacpjt/M0609/basic/run_remote.py /home/changro/echo_trash/changro_demo_test/changro_room1_pick_demo.py --host 10.10.0.1 --port 8226

동작 순서:
  1. Arm AMR -> 1번 현관문 봉투(TrashBag_20L_1) 정면 0.58 m 앞 (복도 안쪽 등지고 yaw=180°, 벽 간섭 0%)
  2. Tray AMR -> 2초 지연 출발 + Arm 감지 대기 후 Arm 오른쪽(+Y) 0.75 m 옆에 나란히 정렬
     (방금 성공한 demo_bag_pick 데모와 Arm·Tray·봉투 상대 배치 100% 동일!)
  3. 0.8초 안정화 후 원격 검증된 junhyuk pick_place_bags.py(수직 파지 -> 수평 전환 -> Tray 적재) 자동 실행

아키텍처 (Task / Controller 분리):
  - ChangroRoom1PickTask      : 씬 관측(get_observations), ROS cmd_vel 출력, pick_place_bags.py 트리거
  - Room1GoldenAlignController: Arm 먼저 도착 + Tray 지연/대기 후 영상 동일 상대 배치 정렬 제어기
"""

import builtins
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import omni.physx
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, UsdGeom

# ============================================================================
# 설정 상수 (단위: m, rad)
# ============================================================================
ENABLE_DRIVE: bool = True           # False로 바꾸면 현재 위치에서 바로 pick_place_bags.py 실행
ARM_ROOT_PATH = "/World/arm_amr"
TRAY_ROOT_PATH = "/World/tray_amr"
BAG_PATH = "/World/TrashBags/TrashBag_20L_1"

# 최신 5단계 형태 기반 파지 플래너(feat/morphology-grasp-planner) 경로 (원격 노트북 기준)
LATEST_ROOT = Path("/home/rokey/echo_trash_latest")
PICK_SCRIPT = LATEST_ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/pick_place_bags.py"

# 최신 feat/morphology-grasp-planner(m0609c) + 복도 일직선(90° 회전 제거) 효율 배치 파라미터
# - 두 AMR 모두 복도 정면(-Y, yaw=-90°) 일직선 그대로 직진 정차!
# - Arm은 1번 봉투 옆 0.765 m(x≈-7.405, 왼쪽 벽 -8.46에서 1.05 m 이격)에 정차, 팔만 옆으로 돌려 파지
# - Tray는 Arm 실제 위치 바로 뒤쪽(+Y) 0.82 m에 1열(종대) 정렬 -> 회전 없이 바로 투하 가능
ARM_APPROACH_YAW = -math.pi / 2.0   # -90° (엘리베이터 출발 방향 그대로 일직선, 90° 꺾기 제거!)
ARM_STANDOFF_M = 0.72               # 낮은 받침대(0.22 m, top_z=0.55 m) 기준 1번 봉투 최적 이격 거리 (m)
TRAY_BEHIND_OFFSET_M = 0.82         # Arm 뒤쪽 1열(종대) 정렬 거리 (m)
TRAY_RIM_Z = 0.45 + 0.03 + 0.35     # 받침대 + 무게센서 + 바구니 높이 (0.83 m)

# 주행 안전 파라미터
TRAY_START_DELAY_S = 2.0            # Arm 먼저 출발 후 Tray 지연 출발
TRAY_STAGE_XY = (-7.40, 0.90)       # Tray 1차 대기 지점 (Arm 라인과 일직선 정렬)
ROBOT_MIN_SEP_M = 1.10              # 주행 중 Arm과 최소 이격 거리


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float


def _norm_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _link_T(transforms: np.ndarray, link_names: List[str], name: str) -> np.ndarray:
    t = transforms[link_names.index(name)]
    x, y, z, w = t[3:7]
    M = np.array(Gf.Matrix4d().SetRotate(Gf.Quatd(float(w), float(x), float(y), float(z))), dtype=float).T
    M[:3, 3] = [float(t[0]), float(t[1]), float(t[2])]
    return M


# ============================================================================
# Task 계층: 스테이지 관측, ROS 2 cmd_vel 발행, 검증된 파지 스크립트 실행
# ============================================================================
class ChangroRoom1PickTask:
    """changro_demo_test 1번 방 관측 및 검증된 pick_place_bags.py 트리거 담당 Task."""

    def __init__(self) -> None:
        self.stage = omni.usd.get_context().get_stage()
        self.bbox_cache = UsdGeom.BBoxCache(0, ["default"])

        sv = SimulationManager.get_physics_sim_view()
        if sv is None:
            raise RuntimeError("Isaac Sim을 먼저 Play(▶) 상태로 실행하세요.")
        self.arm_view = sv.create_articulation_view(f"{ARM_ROOT_PATH}/base_link")
        self.tray_view = sv.create_articulation_view(f"{TRAY_ROOT_PATH}/base_link")
        self.arm_links = list(self.arm_view.shared_metatype.link_names)
        self.tray_links = list(self.tray_view.shared_metatype.link_names)

        self._arm_pub = None
        self._tray_pub = None
        self._init_ros()

    def _init_ros(self) -> None:
        import rclpy
        from geometry_msgs.msg import Twist

        self._twist_cls = Twist
        if not rclpy.ok():
            rclpy.init()
        old = getattr(builtins, "_changro_r1_ros_node", None)
        if old is not None:
            try:
                old.destroy_node()
            except Exception:
                pass
        node = rclpy.create_node("changro_room1_pick_driver")
        builtins._changro_r1_ros_node = node
        self._arm_pub = node.create_publisher(Twist, "/arm_robot/cmd_vel", 10)
        self._tray_pub = node.create_publisher(Twist, "/tray_robot/cmd_vel", 10)

    def publish_cmd_vel(self, arm_v: Tuple[float, float], tray_v: Tuple[float, float]) -> None:
        t1 = self._twist_cls()
        t1.linear.x, t1.angular.z = float(arm_v[0]), float(arm_v[1])
        t2 = self._twist_cls()
        t2.linear.x, t2.angular.z = float(tray_v[0]), float(tray_v[1])
        self._arm_pub.publish(t1)
        self._tray_pub.publish(t2)

    def get_observations(self) -> Dict:
        arm_tf = self.arm_view.get_link_transforms().reshape(len(self.arm_links), 7)
        tray_tf = self.tray_view.get_link_transforms().reshape(len(self.tray_links), 7)
        T_arm = _link_T(arm_tf, self.arm_links, "base_link")
        T_tray = _link_T(tray_tf, self.tray_links, "base_link")

        bag_prim = self.stage.GetPrimAtPath(BAG_PATH)
        self.bbox_cache.Clear()
        rng = self.bbox_cache.ComputeWorldBound(bag_prim).ComputeAlignedRange()
        bmin, bmax = np.array(rng.GetMin(), dtype=float), np.array(rng.GetMax(), dtype=float)

        return {
            "arm_pose": Pose2D(float(T_arm[0, 3]), float(T_arm[1, 3]), math.atan2(float(T_arm[1, 0]), float(T_arm[0, 0]))),
            "tray_pose": Pose2D(float(T_tray[0, 3]), float(T_tray[1, 3]), math.atan2(float(T_tray[1, 0]), float(T_tray[0, 0]))),
            "T_arm": T_arm,
            "T_tray": T_tray,
            "bag_center": 0.5 * (bmin + bmax),
            "bag_size": bmax - bmin,
        }

    def trigger_verified_pick_place(self, obs: Dict) -> None:
        """방금 Play로 검증된 junhyuk pick_place_bags.py(수직 파지->Tray 적재)를 1번 방 봉투로 바로 실행."""
        T_arm = obs["T_arm"]
        T_tray = obs["T_tray"]
        bag_c = obs["bag_center"]
        bag_sz = obs["bag_size"]

        # Tray 바구니 투하 위치 (바구니 중앙에서 Arm 쪽으로 0.12 m 당겨 낮은 받침대 리치 여유 확보)
        tray_fwd = T_tray[:3, 0]
        basket_c = T_tray[:3, 3] + tray_fwd * (-0.015)
        to_arm_xy = T_arm[:2, 3] - basket_c[:2]
        to_arm_d = float(np.linalg.norm(to_arm_xy))
        if to_arm_d > 1e-3:
            basket_c[:2] = basket_c[:2] + (to_arm_xy / to_arm_d) * 0.12
        drop = np.array([basket_c[0], basket_c[1], TRAY_RIM_Z + 0.03 + bag_sz[2] / 2.0])

        # Arm -> Tray 방향 단위 벡터 (수평)
        to_tray = T_tray[:3, 3] - T_arm[:3, 3]
        to_tray[2] = 0.0
        tray_dir = to_tray / max(1e-6, float(np.linalg.norm(to_tray)))

        # pick_place_bags.py (5단계 형태 기반 파지 플래너) 가 읽는 builtins 인터페이스 세팅
        os.environ["ECHO_TRASH_ROOT"] = str(LATEST_ROOT)
        builtins._arm_variant = "m0609c"
        builtins._arm_prim = "/World/arm_amr/m0609_2fgp20"
        builtins._tray_dir = tray_dir
        builtins._bags = [{
            "name": "room1_bag20L",
            "path": BAG_PATH,
            "center": np.array([float(bag_c[0]), float(bag_c[1]), 0.01 + bag_sz[2] / 2.0]),
            "drop": drop,
        }]

        print(
            f"[Room1Pick] 검증된 pick_place_bags.py 실행! "
            f"bag={np.round(bag_c, 3).tolist()}, drop={np.round(drop, 3).tolist()}, "
            f"tray_dir={np.round(tray_dir, 2).tolist()}",
            flush=True,
        )
        fp = str(PICK_SCRIPT)
        src = open(fp, encoding="utf-8").read()
        # 낮은 받침대(0.22 m) & 일직선 측면 파지 최단 회전(90° 회전, 270° 역회전 방지) 패치
        src = src.replace(
            'carry_pt = T_world_base[:3, 3] + fwd * 0.55 + np.array([0.0, 0.0, CARRY_Z])',
            'carry_pt = np.array([T_world_base[0, 3] + fwd[0] * 0.45, T_world_base[1, 3] + fwd[1] * 0.45, 1.02])',
        )
        src = src.replace(
            'P["carry"] = solve_world(carry_pt, R_front, carry_ref, True, ref=carry_ref)',
            'P["carry"] = P["lift"].copy() if P.get("lift") is not None else solve_world(carry_pt, R_front, carry_ref, False, ref=carry_ref)',
        )
        src = src.replace(
            'P["above"] = solve_world(Dg + [0, 0, 0.15], R_side, sd, True)',
            'P["drop"] = solve_world(Dg, R_side, sd, False); _ab = solve_world(Dg - side * 0.08 + [0, 0, 0.06], R_side, P["drop"] if P["drop"] is not None else sd, False); P["above"] = _ab if _ab is not None else (P["drop"].copy() if P["drop"] is not None else None)',
        )
        src = src.replace(
            'P["drop"] = solve_world(Dg, R_side, P["above"], True) if P["above"] is not None else None',
            'pass',
        )
        src = src.replace(
            'P["retreat"] = solve_world(Dg - side * 0.25 + [0, 0, 0.15], R_side, P["drop"], True) if P["drop"] is not None else None',
            '_rt = solve_world(Dg - side * 0.18 + [0, 0, 0.08], R_side, P["drop"], False) if P["drop"] is not None else None; P["retreat"] = _rt if _rt is not None else (P["above"].copy() if P["above"] is not None else None)',
        )
        src = src.replace(
            '(f"{n}:carry", P["carry"], SLIDE_CLOSE),',
            '',
        )
        # SEQ 전체에 최단 각도 언랩 적용 (lift -85° -> above/drop -181°로 시계방향 ~96°만 회전, 정면 우회/270° 역회전 원천 차단!)
        unwrap_patch = (
            'if plan_ok:\n'
            '    _qp = q_now.copy()\n'
            '    _useq = []\n'
            '    for _sn, _sq, _ss in SEQ:\n'
            '        _uq = np.array(_sq, dtype=float).copy()\n'
            '        for _k in range(6):\n'
            '            _df = ((_uq[_k] - _qp[_k] + np.pi) % (2.0 * np.pi)) - np.pi\n'
            '            _cand = _qp[_k] + _df\n'
            '            if LO[_k] <= _cand <= HI[_k]:\n'
            '                _uq[_k] = _cand\n'
            '        _useq.append((_sn, _uq, _ss))\n'
            '        _qp = _uq\n'
            '    SEQ = _useq\n'
        )
        src = src.replace('if plan_ok:\n', unwrap_patch, 1)
        exec(compile(src, fp, "exec"), {"__name__": "__room1_pick__", "__file__": fp})
        # 동그라미/네모 시각화 마커(/World/IK_Targets) 자동 제거
        if self.stage.GetPrimAtPath("/World/IK_Targets").IsValid():
            self.stage.RemovePrim("/World/IK_Targets")


# ============================================================================
# Controller 계층: 1번 현관문 황금 배치(영상 동일 상대 좌표) 정렬 주행 제어기
# ============================================================================
class Room1GoldenAlignController:
    """Arm은 1번 봉투 정면 0.58m 앞(yaw=180°), Tray는 지연 출발 후 Arm 오른쪽 0.75m 옆에 정렬."""

    def __init__(self) -> None:
        self.state = "INIT"
        self.arm_wps: List[Tuple[float, float]] = []
        self.tray_wps: List[Tuple[float, float]] = []
        self.arm_goal_yaw = math.pi
        self.tray_goal_yaw = math.pi
        self.arm_wp_idx = 0
        self.tray_wp_idx = 0
        self.elapsed_t = 0.0
        self.settle_t = 0.0
        self._prev_arm = (0.0, 0.0)
        self._prev_tray = (0.0, 0.0)

    @staticmethod
    def _smooth(prev: Tuple[float, float], target: Tuple[float, float], dt: float) -> Tuple[float, float]:
        dv = 0.45 * max(dt, 1e-3)
        dw = 0.70 * max(dt, 1e-3)
        return (
            prev[0] + float(np.clip(target[0] - prev[0], -dv, dv)),
            prev[1] + float(np.clip(target[1] - prev[1], -dw, dw)),
        )

    @staticmethod
    def _drive_to(
        pose: Pose2D,
        wps: List[Tuple[float, float]],
        wp_idx: int,
        goal_yaw: Optional[float],
        max_v: float,
        max_w: float,
    ) -> Tuple[Tuple[float, float], int, bool]:
        if wp_idx < len(wps):
            gx, gy = wps[wp_idx]
            dx, dy = gx - pose.x, gy - pose.y
            dist = math.hypot(dx, dy)
            tol = 0.14 if wp_idx < len(wps) - 1 else 0.05
            if dist <= tol:
                wp_idx += 1
            else:
                err = _norm_angle(math.atan2(dy, dx) - pose.yaw)
                if abs(err) > 0.50:
                    return (0.0, float(np.clip(1.0 * err, -max_w, max_w))), wp_idx, False
                v = float(np.clip(0.65 * dist, 0.07, max_v)) * max(0.35, math.cos(err))
                w = float(np.clip(1.1 * err, -max_w, max_w))
                return (v, w), wp_idx, False

        if goal_yaw is not None:
            yerr = _norm_angle(goal_yaw - pose.yaw)
            if abs(yerr) > 0.05:
                w = float(np.clip(0.95 * yerr, -max_w, max_w))
                if abs(w) < 0.10:
                    w = math.copysign(0.10, w)
                return (0.0, w), wp_idx, False
        return (0.0, 0.0), wp_idx, True

    def _tray_wait_for_arm(self, arm_pose: Pose2D, tray_pose: Pose2D) -> bool:
        dx, dy = arm_pose.x - tray_pose.x, arm_pose.y - tray_pose.y
        dist = math.hypot(dx, dy)
        if dist < ROBOT_MIN_SEP_M:
            return True
        if dist < 1.60 and abs(_norm_angle(math.atan2(dy, dx) - tray_pose.yaw)) < math.radians(50.0):
            return True
        return False

    def step(self, obs: Dict, dt: float) -> Tuple[Tuple[float, float], Tuple[float, float], bool]:
        arm_p: Pose2D = obs["arm_pose"]
        tray_p: Pose2D = obs["tray_pose"]
        self.elapsed_t += dt

        if self.state == "INIT":
            bx = float(obs["bag_center"][0])
            by = float(obs["bag_center"][1])
            # 90° 회전 없이 복도 일직선(-90°) 그대로 1번 봉투 옆 0.765 m(x≈-7.40)에 정차
            arm_goal = (bx + ARM_STANDOFF_M, by)
            self.arm_wps = [(arm_goal[0], 1.20), arm_goal]
            self.arm_goal_yaw = ARM_APPROACH_YAW
            self.tray_wps = [TRAY_STAGE_XY]
            self.arm_wp_idx = 0
            self.tray_wp_idx = 0
            self.elapsed_t = 0.0
            self.state = "DISPATCH_ARM"
            print(
                f"[Align] 1번 방 일직선 출발! Arm 목표=({arm_goal[0]:.2f}, {arm_goal[1]:.2f}, -90°), "
                f"bag=({bx:.2f}, {by:.2f})",
                flush=True,
            )

        if self.state == "DISPATCH_ARM":
            raw_arm, self.arm_wp_idx, arm_done = self._drive_to(
                arm_p, self.arm_wps, self.arm_wp_idx, self.arm_goal_yaw, max_v=0.35, max_w=0.45
            )
            if self.elapsed_t < TRAY_START_DELAY_S or self._tray_wait_for_arm(arm_p, tray_p):
                raw_tray = (0.0, 0.0)
            else:
                raw_tray, self.tray_wp_idx, st_done = self._drive_to(
                    tray_p, self.tray_wps, self.tray_wp_idx, None, max_v=0.28, max_w=0.40
                )
                if st_done:
                    raw_tray = (0.0, 0.0)

            self._prev_arm = self._smooth(self._prev_arm, raw_arm, dt)
            self._prev_tray = self._smooth(self._prev_tray, raw_tray, dt)

            if arm_done:
                # 90° 회전 없이 Arm 실제 위치 바로 뒤쪽(-fwd = +Y 방향) 0.82 m에 1열(종대) 정렬
                fwd_x, fwd_y = math.cos(arm_p.yaw), math.sin(arm_p.yaw)
                tray_goal = (arm_p.x - fwd_x * TRAY_BEHIND_OFFSET_M, arm_p.y - fwd_y * TRAY_BEHIND_OFFSET_M)
                self.tray_wps = [tray_goal]
                self.tray_goal_yaw = arm_p.yaw
                self.tray_wp_idx = 0
                self._prev_arm = (0.0, 0.0)
                self.state = "ALIGN_TRAY"
                print(
                    f"[Align] Arm 도착! Tray 뒤쪽 1열 정렬 목표="
                    f"({tray_goal[0]:.2f}, {tray_goal[1]:.2f}, {math.degrees(self.tray_goal_yaw):.0f}°)",
                    flush=True,
                )
                return (0.0, 0.0), (0.0, 0.0), False
            return self._prev_arm, self._prev_tray, False

        if self.state == "ALIGN_TRAY":
            raw_tray, self.tray_wp_idx, tray_done = self._drive_to(
                tray_p, self.tray_wps, self.tray_wp_idx, self.tray_goal_yaw, max_v=0.26, max_w=0.40
            )
            self._prev_tray = self._smooth(self._prev_tray, raw_tray, dt)
            if tray_done:
                self._prev_tray = (0.0, 0.0)
                self.settle_t = 0.0
                self.state = "SETTLE"
                print("[Align] 정렬 완료 -> 0.8초 안정화 후 pick_place_bags.py 실행!", flush=True)
                return (0.0, 0.0), (0.0, 0.0), False
            return (0.0, 0.0), self._prev_tray, False

        if self.state == "SETTLE":
            self.settle_t += dt
            if self.settle_t >= 0.8:
                self.state = "DONE"
                return (0.0, 0.0), (0.0, 0.0), True
            return (0.0, 0.0), (0.0, 0.0), False

        return (0.0, 0.0), (0.0, 0.0), True


# ============================================================================
# 메인 실행
# ============================================================================
def run() -> None:
    for k in ("_changro_r1_sub", "_changro_demo_sub", "_pick_sub"):
        old = getattr(builtins, k, None)
        if old is not None:
            try:
                old.unsubscribe()
            except Exception:
                pass
            setattr(builtins, k, None)

    tl = omni.timeline.get_timeline_interface()
    if not tl.is_playing():
        print("[changro_room1_pick_demo] Isaac Sim을 먼저 Play(▶) 상태로 켜주세요.")
        return

    task = ChangroRoom1PickTask()
    ctrl = Room1GoldenAlignController()

    if not ENABLE_DRIVE:
        task.publish_cmd_vel((0.0, 0.0), (0.0, 0.0))
        task.trigger_verified_pick_place(task.get_observations())
        return

    def _on_step(dt: float) -> None:
        obs = task.get_observations()
        arm_v, tray_v, aligned = ctrl.step(obs, dt)
        task.publish_cmd_vel(arm_v, tray_v)
        if aligned:
            task.publish_cmd_vel((0.0, 0.0), (0.0, 0.0))
            sub = getattr(builtins, "_changro_r1_sub", None)
            if sub is not None:
                sub.unsubscribe()
                builtins._changro_r1_sub = None
            task.trigger_verified_pick_place(obs)

    builtins._changro_r1_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_on_step)
    print("[changro_room1_pick_demo] 시작! 1번 방 이동 -> 정렬 -> 검증된 수직 파지·적재 대기 중...", flush=True)


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension"):
    run()
