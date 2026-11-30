"""10m 일자 복도 풀 E2E 통합 테스트 (원격/로컬 공용, 사용자가 언제든 재실행 가능)

시나리오:
  1. [초기화] 12m 일자 복도 + Arm AMR(x=1.5m, 정면 주시 자세로 팔 접고 시작) + 20L 물리 봉투(x=8.0m)
     - 뷰포트 카메라를 전체 주행/파지 과정이 한눈에 보이도록 자동 배치
  2. [Stage 1: 탐색 주행] YOLO seg v2가 봉투를 인식하기 전까지 실제 바퀴 속도(vx)로 목표(봉투 앞 4m = x=4.0m)로 주행
  3. [Stage 2: YOLO 인식 -> 목표 갱신] echo_trash_yolov8n_seg_v2.pt가 봉투를 인식하면
     - YOLO 마스크 + Depth 역투영으로 3D 위치를 직접 계산
     - 목표 위치를 파지 가능 위치(봉투 앞 0.80m)로 변경
  4. [Stage 3: 주시(Look-At) + 1초 단위 점군 누적 + GT 비교]
     - 접근 주행 동안 M0609 팔(손목 D455)이 봉투를 실시간 주시(_make_ready_lookat_in_base)
     - ~1초마다 전면 + 손목 카메라에서 YOLO 마스크 + Depth 점군을 추출·누적하고 GT와 오차 비교
     - 매 스텝 RGB+YOLO 오버레이 이미지, 점군(.npz), 텔레메트리(.json) 저장 + Isaac 뷰포트 3D 마커 표시
  5. [Stage 4: 도착 -> 파지 플래닝 -> 실제 물리 IK 파지 & 들어올리기]
     - 누적 점군으로 grasp_planner 실행 -> Hover -> Pre-Grasp -> Grasp -> 2FGP20 닫기 -> Lift 물리 실행
     - 파지 전/후 봉투 Z 높이 변화로 실제 파지 성공 여부 검증

사용 예시:
  python3 src/part3_perception/test_corridor_yolo_drive_pick.py --host 10.10.0.2 --port 8226
  python3 src/part3_perception/test_corridor_yolo_drive_pick.py --host 127.0.0.1 --port 8226
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src" / "part3_perception"))

from isaac_exec import exec_remote  # noqa: E402
from depth_to_pointcloud import FLOOR_MARGIN_M, CameraIntrinsics, voxel_downsample  # noqa: E402
from pointcloud_geometry_provider import PointCloudGeometryProvider  # noqa: E402

# ---------------------------------------------------------------------------
# 시나리오 설정 상수 (단위: m, rad, s)
# ---------------------------------------------------------------------------
YOLO_WEIGHTS = REPO_ROOT / "src" / "part3_perception" / "models" / "echo_trash_yolov8n_seg_v2.pt"
YOLO_CONF_THRESH = 0.30
TRASH_BAG_CLASS_ID = 0

AMR_START_X_M = 4.20              # 시작 위치 (봉투 8.0m까지 3.8m -> Depth 유효 범위 내 바로 시작)
BAG_WORLD_X_M = 8.00
BAG_WORLD_Y_M = 0.00
INITIAL_GOAL_OFFSET_M = 2.50      # 인식 전 목표: 봉투 앞 2.5m (x=5.5m)
PICK_STANDOFF_M = 0.68            # 인식 후 목표: 봉투 앞 0.68m (바닥 z=0.14m 기준 M0609 IK 스윗스팟 0.65~0.72m)
DRIVE_SPEED_FAST_MPS = 0.48       # 탐색 주행 속도 (m/s)
DRIVE_SPEED_SLOW_MPS = 0.28       # 근접 접근 속도 (m/s)
SAMPLE_INTERVAL_S = 0.8           # 점군 추출·기록 주기 (s)
MAX_DRIVE_STEPS = 45              # 무한 루프 방지 최대 스텝

# ---------------------------------------------------------------------------
# 원격 Isaac Sim 씬 구성 + 물리 주행/팔 제어/센서 루프 스크립트
# ---------------------------------------------------------------------------
REMOTE_SETUP_SCRIPT = r"""
import builtins, math, os, sys, traceback
import numpy as np
import omni.kit.app
import omni.physx
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, PhysxSchema, Semantics, Usd, UsdGeom, UsdLux, UsdPhysics

sys.path.insert(0, "/tmp/part3_e2e")

# 기존 구독 정리
for _k in ("_e2e_phys_sub", "_pick_sub", "_avoid_sub", "_fold_sub", "_drive_sub"):
    _s = getattr(builtins, _k, None)
    if _s is not None:
        try:
            _s.unsubscribe()
        except Exception:
            pass
        setattr(builtins, _k, None)

tl = omni.timeline.get_timeline_interface()
tl.stop()

ctx = omni.usd.get_context()
ctx.new_stage()
st = ctx.get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)

# PhysicsScene (60 Hz — 주행/파지 FPS 최적화)
ps = UsdPhysics.Scene.Define(st, "/physicsScene")
ps.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
ps.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim()).CreateTimeStepsPerSecondAttr(60)

st.DefinePrim("/World", "Xform")
dome = UsdLux.DomeLight.Define(st, "/World/DomeLight")
dome.CreateIntensityAttr(1100.0)
sun = UsdLux.DistantLight.Define(st, "/World/SunLight")
sun.CreateIntensityAttr(1500.0)
UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(-45.0, 20.0, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)

# 12m 일자 복도 (x = -1.0 ~ 11.0m, 폭 2.0m, 두께 1.0m 바닥으로 정지 후 바퀴 바닥 침투 원천 차단)
floor = UsdGeom.Cube.Define(st, "/World/CorridorFloor")
floor.CreateSizeAttr(1.0)
floor.CreateDisplayColorAttr([Gf.Vec3f(0.78, 0.78, 0.80)])
f_xf = UsdGeom.XformCommonAPI(floor.GetPrim())
f_xf.SetTranslate(Gf.Vec3d(5.0, 0.0, -0.50))
f_xf.SetScale(Gf.Vec3f(12.0, 2.2, 1.00))
UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

# 왼쪽 벽(풀 높이 2.4m) + 오른쪽 벽(뷰포트 시야 확보용 낮은 연석 0.22m)
w_l = UsdGeom.Cube.Define(st, "/World/WallLeft")
w_l.CreateSizeAttr(1.0)
w_l.CreateDisplayColorAttr([Gf.Vec3f(0.88, 0.86, 0.82)])
wl_xf = UsdGeom.XformCommonAPI(w_l.GetPrim())
wl_xf.SetTranslate(Gf.Vec3d(5.0, 1.05, 1.20))
wl_xf.SetScale(Gf.Vec3f(12.0, 0.10, 2.40))
UsdPhysics.CollisionAPI.Apply(w_l.GetPrim())

w_r = UsdGeom.Cube.Define(st, "/World/WallRightCurb")
w_r.CreateSizeAttr(1.0)
w_r.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.83, 0.80)])
wr_xf = UsdGeom.XformCommonAPI(w_r.GetPrim())
wr_xf.SetTranslate(Gf.Vec3d(5.0, -1.05, 0.11))
wr_xf.SetScale(Gf.Vec3f(12.0, 0.10, 0.22))
UsdPhysics.CollisionAPI.Apply(w_r.GetPrim())

# Arm AMR 스폰 (x=4.20m, y=0.0m, yaw=0° -> 봉투 8.0m까지 3.80m)
REPO = "/home/rokey/echo_trash"
arm_usd = f"{REPO}/assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd"
arm_prim = st.DefinePrim("/World/arm_amr", "Xform")
arm_prim.GetReferences().AddReference(arm_usd)
axf = UsdGeom.Xformable(arm_prim)
axf.ClearXformOpOrder()
axf.AddTranslateOp().Set(Gf.Vec3d(4.20, 0.0, 0.0))
axf.AddRotateZOp().Set(0.0)

# 불필요한 중량 ROS 센서 및 중복 조향 그래프 비활성화 (직접 램핑 속도 제어와 충돌 방지)
for _hn in ("FrontCamRenderProduct", "FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo",
            "LidarRenderProduct", "LidarScan", "LidarScanAssembler"):
    _hp = st.GetPrimAtPath(f"/World/arm_amr/ROS_Sensors/{_hn}")
    if _hp.IsValid():
        _hp.SetActive(False)
_swc = st.GetPrimAtPath("/World/arm_amr/steering_wheel_controller")
if _swc.IsValid():
    _swc.SetActive(False)

# 20L 물리 파지 봉투 스폰 (x=8.00m, y=0.0m, 볼록 충돌체 + 강체 3.0kg)
bag_src = (f"{REPO}/isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd",
           "/World/CurvedGripper_TestBags/M1013_Row2/TiedBagModel")
st.DefinePrim("/World/test_bags", "Xform")
bag_root = st.DefinePrim("/World/test_bags/bag20L", "Xform")
bag_body = st.DefinePrim("/World/test_bags/bag20L/TiedBagModel", "Xform")
bag_body.GetReferences().AddReference(*bag_src)
UsdPhysics.RigidBodyAPI.Apply(bag_body)
UsdPhysics.MassAPI.Apply(bag_body).CreateMassAttr(3.0)
sem = Semantics.SemanticsAPI.Apply(bag_body, "Semantics")
sem.CreateSemanticTypeAttr("class")
sem.CreateSemanticDataAttr("trash_bag")

bc = UsdGeom.BBoxCache(0, ["default"])
r0 = bc.ComputeWorldBound(bag_body).ComputeAlignedRange()
s0 = np.array(r0.GetMax()) - np.array(r0.GetMin())
target_sz = np.array([0.27, 0.27, 0.45])
bxf = UsdGeom.Xformable(bag_root)
b_t = bxf.AddTranslateOp()
bxf.AddScaleOp().Set(Gf.Vec3f(*(target_sz / np.maximum(s0, 1e-4))))
bc.Clear()
r1 = bc.ComputeWorldBound(bag_body).ComputeAlignedRange()
c1 = (np.array(r1.GetMin()) + np.array(r1.GetMax())) / 2.0
b_t.Set(Gf.Vec3d(8.00 - c1[0], 0.0 - c1[1], 0.01 - r1.GetMin()[2]))

# 뷰포트 카메라: AMR 시작 위치(4.2m)와 봉투(8.0m) 파지 과정이 가까이서 한눈에 보이도록 배치
set_camera_view(eye=[5.6, -2.5, 1.80], target=[6.8, 0.0, 0.45])

# --- M0609 기구학(FK/IK) 구축 ---
ARM = "/World/arm_amr/m0609_2fgp20"
ARMJ = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
CHAIN = [
    "Model/base_link", "Model/link_1", "Model/link_2", "Model/link_3",
    "Model/link_4", "Model/link_5", "Model/link_6", "Model/tool0", "Tool_2FGP20/Housing",
]
GRIP_OFF = np.array([0.295, 0.0, 0.0], dtype=float)

def _qrot(q):
    r, i = q.GetReal(), q.GetImaginary()
    x, y, z = i[0], i[1], i[2]
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*r), 2*(x*z + y*r)],
        [2*(x*y + z*r), 1 - 2*(x*x + z*z), 2*(y*z - x*r)],
        [2*(x*z - y*r), 2*(y*z + x*r), 1 - 2*(x*x + y*y)],
    ], dtype=float)

def _H(pos, q):
    M = np.eye(4, dtype=float)
    M[:3, :3] = _qrot(q)
    M[:3, 3] = [pos[0], pos[1], pos[2]]
    return M

def _axis_rot(ax, a):
    c, s = math.cos(a), math.sin(a)
    R = np.eye(4, dtype=float)
    if ax == "X":
        R[1:3, 1:3] = [[c, -s], [s, c]]
    elif ax == "Y":
        R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
    else:
        R[0:2, 0:2] = [[c, -s], [s, c]]
    return R

joints = {}
for p in Usd.PrimRange(st.GetPrimAtPath(ARM)):
    if p.IsA(UsdPhysics.Joint):
        j = UsdPhysics.Joint(p)
        b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
        b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        if b1:
            joints[b1[0]] = (p, b0[0] if b0 else None)

links_seq = []
for a, b in zip(CHAIN[:-1], CHAIN[1:]):
    p, b0 = joints[f"{ARM}/{b}"]
    j = UsdPhysics.Joint(p)
    J0 = _H(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
    J1 = _H(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
    if p.IsA(UsdPhysics.RevoluteJoint):
        rj = UsdPhysics.RevoluteJoint(p)
        links_seq.append((J0, np.linalg.inv(J1), rj.GetAxisAttr().Get(), p.GetName(),
                          math.radians(rj.GetLowerLimitAttr().Get()), math.radians(rj.GetUpperLimitAttr().Get())))
    else:
        links_seq.append((J0, np.linalg.inv(J1), None, p.GetName(), 0.0, 0.0))

LO = np.array([x[4] for x in links_seq if x[2] is not None], dtype=float)
HI = np.array([x[5] for x in links_seq if x[2] is not None], dtype=float)
_AX_IDX = {"X": 0, "Y": 1, "Z": 2}

def fk(T_base, q):
    T = T_base.copy()
    i = 0
    out = [T.copy()]
    for J0, J1i, ax, _, _, _ in links_seq:
        if ax is not None:
            T = T @ J0 @ _axis_rot(ax, q[i]) @ J1i
            i += 1
        else:
            T = T @ J0 @ J1i
        out.append(T.copy())
    return out

def _rotvec_fast(Re):
    tr = float(np.clip((Re[0, 0] + Re[1, 1] + Re[2, 2] - 1.0) * 0.5, -1.0, 1.0))
    th = float(np.arccos(tr))
    if th < 1e-6:
        return np.zeros(3, dtype=float)
    s = np.sin(th)
    if abs(s) < 1e-6:
        return np.zeros(3, dtype=float)
    return (th / (2.0 * s)) * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=float)

def ik(T_base, T_goal, q0, iters=90):
    q = np.array(q0, dtype=float).copy()
    p_goal = T_goal[:3, 3]
    R_goal = T_goal[:3, :3]
    eye6 = 1e-3 * np.eye(6, dtype=float)
    for _ in range(iters):
        T = T_base.copy()
        j_pos, j_ax = [], []
        ji = 0
        for J0, J1i, ax, _, _, _ in links_seq:
            if ax is not None:
                Tj = T @ J0
                j_pos.append(Tj[:3, 3])
                j_ax.append(Tj[:3, _AX_IDX[ax]])
                T = Tj @ _axis_rot(ax, q[ji]) @ J1i
                ji += 1
            else:
                T = T @ J0 @ J1i
        p_ee = T[:3, 3]
        ep = p_goal - p_ee
        ew = 0.3 * _rotvec_fast(R_goal @ T[:3, :3].T)
        if (np.dot(ep, ep) < 1e-6) and (np.dot(ew, ew) < 9e-6):
            return q, True, float(np.linalg.norm(ep))
        Jm = np.empty((6, 6), dtype=float)
        for k in range(6):
            ax_k = j_ax[k]
            Jm[:3, k] = np.cross(ax_k, p_ee - j_pos[k])
            Jm[3:, k] = 0.3 * ax_k
        e = np.concatenate([ep, ew])
        q = np.clip(q + Jm.T @ np.linalg.solve(Jm @ Jm.T + eye6, e), LO, HI)
    ep_end = p_goal - fk(T_base, q)[-1][:3, 3]
    return q, False, float(np.linalg.norm(ep_end))

# Arm base in AMR base_link (static mount transform)
T_w_b0 = np.array(UsdGeom.Xformable(st.GetPrimAtPath("/World/arm_amr/base_link")).ComputeLocalToWorldTransform(0), dtype=float).T
T_w_a0 = np.array(UsdGeom.Xformable(st.GetPrimAtPath(f"{ARM}/Model/base_link")).ComputeLocalToWorldTransform(0), dtype=float).T
T_base_arm0 = np.linalg.inv(T_w_b0) @ T_w_a0

def make_scan_pose_q(housing_pos_b, target_b, q_ref):
    # 손목 D455 카메라를 원하는 위치(housing_pos_b)로 보내고 target_b를 정중앙으로 주시하는 IK 자세 계산
    v_look = np.asarray(target_b, dtype=float) - np.asarray(housing_pos_b, dtype=float)
    dn = float(np.linalg.norm(v_look))
    fwd = v_look / dn if dn > 1e-3 else np.array([1.0, 0.0, 0.0])
    up_ref = np.array([0.0, 0.0, 1.0])
    left = np.cross(up_ref, fwd)
    if np.linalg.norm(left) < 1e-4:
        left = np.array([0.0, 1.0, 0.0])
    left = left / np.linalg.norm(left)
    up = np.cross(fwd, left)
    # Housing 로컬 X가 전방(+fwd), Y가 좌측(+left), Z가 위(+up)
    R_h = np.column_stack([fwd, left, up])
    T_h = np.eye(4, dtype=float)
    T_h[:3, :3] = R_h
    T_h[:3, 3] = np.asarray(housing_pos_b, dtype=float)
    q_sol, ok, _ = ik(T_base_arm0, T_h, q_ref, iters=90)
    if not ok:
        pan = float(np.clip(math.atan2(target_b[1] - housing_pos_b[1], max(0.2, target_b[0] - housing_pos_b[0])), -0.8, 0.8))
        pitch_down = float(np.clip(math.atan2(max(0.05, housing_pos_b[2] - target_b[2]), max(0.25, target_b[0] - housing_pos_b[0])), math.radians(5.0), math.radians(60.0)))
        q_sol = np.array([pan, math.radians(-25.0), math.radians(115.0), 0.0, math.radians(90.0) + pitch_down, math.radians(-180.0)], dtype=float)
    return q_sol, ok

# 정면 주시 균형 초기 자세 (상완은 차체 중심 위로 뒤로 젖히고 전완·그리퍼는 정면(+X) 약간 아래 주시, 자가충돌 0)
Q_WATCH = np.radians([0.0, -25.0, 115.0, 0.0, 105.0, -180.0])

def make_lookat_q(centroid_base, q_ref):
    # 주행 중 무게중심과 자가충돌 안전을 100% 유지하면서 손목 D455 카메라로 봉투를 실시간 주시(Pan/Tilt)
    dx = max(0.25, float(centroid_base[0]) - 0.30)
    dy = float(centroid_base[1])
    dz = 1.18 - float(centroid_base[2])  # 손목 카메라 높이(~1.18m)에서 봉투까지 수직 낙차
    pan = float(np.clip(math.atan2(dy, dx), -0.8, 0.8))
    pitch_down = float(np.clip(math.atan2(dz, math.hypot(dx, dy)), math.radians(8.0), math.radians(60.0)))
    q_r = np.array([pan, math.radians(-25.0), math.radians(115.0), 0.0, math.radians(90.0) + pitch_down, math.radians(-180.0)], dtype=float)
    T_ee = fk(T_base_arm0, q_r)[-1]
    ready_tcp = T_ee[:3, 3] + T_ee[:3, :3] @ GRIP_OFF
    return q_r, True, ready_tcp

# 상시 Replicator Annotator (전면 + 손목 D455, 320x240 경량 해상도로 RTX 픽셀 부하 75% 절감 -> 고프레임 유지)
W, H = 320, 240
FRONT_CAM = "/World/arm_amr/base_link/camera_link/front_camera"
WRIST_CAM = f"{ARM}/Tool_2FGP20/Housing/realsense_d455/RSD455/Camera_OmniVision_OV9782_Color"
for cp in (FRONT_CAM, WRIST_CAM):
    p = st.GetPrimAtPath(cp)
    if p.IsValid():
        UsdGeom.Camera(p).CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))

rp_f = rep.create.render_product(FRONT_CAM, (W, H))
rgb_f = rep.AnnotatorRegistry.get_annotator("rgb")
dep_f = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
rgb_f.attach([rp_f.path])
dep_f.attach([rp_f.path])

rp_w = rep.create.render_product(WRIST_CAM, (W, H))
rgb_w = rep.AnnotatorRegistry.get_annotator("rgb")
dep_w = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
rgb_w.attach([rp_w.path])
dep_w.attach([rp_w.path])

# MSI GPU(CUDA) YOLO 모델 1회 로드 (캐시)
import importlib
importlib.invalidate_caches()
from ultralytics import YOLO as _MSI_YOLO
_yolo_model = getattr(builtins, "_msi_yolo_model", None)
if _yolo_model is None:
    _yolo_model = _MSI_YOLO("/tmp/part3_e2e/echo_trash_yolov8n_seg_v2.pt")
    builtins._msi_yolo_model = _yolo_model

# 실시간 3D 디버그 마커 헬퍼 (purpose=guide -> 뷰포트에는 보이지만 RGB/Depth 카메라 센서는 가리지 않음!)
viz_root = st.DefinePrim("/World/viz_debug", "Xform")
UsdGeom.Imageable(viz_root).CreatePurposeAttr(UsdGeom.Tokens.guide)
def update_viz_markers(pts_w=None, pc_tgt_w=None, gt_tgt_w=None, ik_pts_w=None):
    if pts_w is not None and len(pts_w) > 0:
        pp = st.GetPrimAtPath("/World/viz_debug/pc_cloud")
        if not pp.IsValid():
            pgeom = UsdGeom.Points.Define(st, "/World/viz_debug/pc_cloud")
            pgeom.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.95, 0.25)])
        else:
            pgeom = UsdGeom.Points(pp)
        pgeom.GetPointsAttr().Set([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts_w])
        pgeom.GetWidthsAttr().Set([0.018] * len(pts_w))
    for name, pos, col, rad in [
        ("pc_target", pc_tgt_w, (0.1, 0.55, 1.0), 0.032),
        ("gt_target", gt_tgt_w, (1.0, 0.15, 0.15), 0.028),
    ]:
        if pos is None:
            continue
        sp_path = f"/World/viz_debug/{name}"
        sp = st.GetPrimAtPath(sp_path)
        if not sp.IsValid():
            sg = UsdGeom.Sphere.Define(st, sp_path)
            sg.CreateRadiusAttr(rad)
            sg.CreateDisplayColorAttr([Gf.Vec3f(*col)])
            UsdGeom.Xformable(sg).AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
        else:
            sp.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*[float(v) for v in pos]))
    if ik_pts_w:
        UsdGeom.Imageable(st.GetPrimAtPath("/World/viz_debug")).MakeVisible()
        cols = [(1.0, 0.9, 0.1), (0.1, 0.9, 0.95), (0.9, 0.2, 1.0), (0.2, 1.0, 0.4)]
        for i, pos in enumerate(ik_pts_w):
            sp_path = f"/World/viz_debug/ik_{i}"
            sp = st.GetPrimAtPath(sp_path)
            if not sp.IsValid():
                sg = UsdGeom.Sphere.Define(st, sp_path)
                sg.CreateRadiusAttr(0.026)
                sg.CreateDisplayColorAttr([Gf.Vec3f(*cols[i % len(cols)])])
                UsdGeom.Xformable(sg).AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
            else:
                sp.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*[float(v) for v in pos]))

# 물리 시뮬레이션 시작 + ArticulationView & 속도/관절 제어 루프 등록
tl.play()

E2E = {
    "ready": False,
    "vx": 0.0,
    "vx_cur": 0.0,
    "amr_x_kin": 4.20,
    "z_init": None,
    "driving": True,
    "max_accel": 0.45,
    "q_arm_target": Q_WATCH.copy(),
    "q_arm_cmd": Q_WATCH.copy(),
    "grip_target": (0.04, -0.04),
    "arm_vmax": 0.95,
    "wheel_r": 0.0888,
    "v": None,
    "dofs": None,
    "links": None,
    "ai": None,
    "si": None,
    "wi": None,
    "sti": None,
    "fk": fk,
    "ik": ik,
    "make_lookat_q": make_lookat_q,
    "make_scan_pose_q": make_scan_pose_q,
    "T_base_arm0": T_base_arm0,
    "GRIP_OFF": GRIP_OFF,
    "Q_WATCH": Q_WATCH,
    "rp_f": rp_f, "rgb_f": rgb_f, "dep_f": dep_f, "FRONT_CAM": FRONT_CAM,
    "rp_w": rp_w, "rgb_w": rgb_w, "dep_w": dep_w, "WRIST_CAM": WRIST_CAM,
    "update_viz": update_viz_markers,
    "sim_t": 0.0,
    "contact_views": None,
    "contact_N": {"housing": 0.0, "f_neg": 0.0, "f_pos": 0.0},
    "contact_peak_N": {"housing": 0.0, "f_neg": 0.0, "f_pos": 0.0},
}
builtins._e2e = E2E

def _on_phys_step(dt):
    E2E["sim_t"] += float(dt)
    if not E2E["ready"]:
        try:
            sv = SimulationManager.get_physics_sim_view()
            v = sv.create_articulation_view("/World/arm_amr/base_link")
            dofs = list(v.shared_metatype.dof_names)
            links = list(v.shared_metatype.link_names)
            E2E["v"] = v
            E2E["dofs"] = dofs
            E2E["links"] = links
            E2E["ai"] = [dofs.index(j) for j in ARMJ]
            E2E["si"] = [dofs.index("FingerNegativeSlide"), dofs.index("FingerPositiveSlide")]
            E2E["wi"] = [dofs.index(j) for j in ("fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel")]
            E2E["sti"] = [dofs.index(j) for j in ("fl_steering_joint", "fr_steering_joint", "rl_steering_joint", "rr_steering_joint")]
            # 초기 자세를 정면 주시 자세로 즉시 세팅
            q_init = np.array(v.get_dof_positions()[0], dtype=float)
            for k, idx in enumerate(E2E["ai"]):
                q_init[idx] = Q_WATCH[k]
            for idx in E2E["sti"]:
                q_init[idx] = 0.0
            v.set_dof_positions(q_init.reshape(1, -1), np.array([0], dtype=np.int32))
            E2E["q_arm_cmd"] = Q_WATCH.copy()
            tf0 = np.array(v.get_root_transforms(), dtype=np.float32)
            E2E["z_init"] = float(tf0[0, 2])
            # 그리퍼 본체 패드(Housing) + 양쪽 핑거 접촉력 센서 초기화
            _bag_p = "/World/test_bags/bag20L/TiedBagModel"
            try:
                E2E["contact_views"] = {
                    "housing": sv.create_rigid_contact_view(f"{ARM}/Tool_2FGP20/Housing", [_bag_p]),
                    "f_neg": sv.create_rigid_contact_view(f"{ARM}/Tool_2FGP20/FingerNegative", [_bag_p]),
                    "f_pos": sv.create_rigid_contact_view(f"{ARM}/Tool_2FGP20/FingerPositive", [_bag_p]),
                }
            except Exception:
                E2E["contact_views"] = None
            E2E["ready"] = True
        except Exception:
            return

    v = E2E["v"]
    n_dof = len(E2E["dofs"])
    pos_tgt = np.array(v.get_dof_positions()[0], dtype=float)
    vel_tgt = np.zeros(n_dof, dtype=float)

    # 팔 관절 속도 제한 보간
    max_step = float(E2E["arm_vmax"]) * float(dt)
    dq = E2E["q_arm_target"] - E2E["q_arm_cmd"]
    E2E["q_arm_cmd"] = E2E["q_arm_cmd"] + np.clip(dq, -max_step, max_step)
    for k, idx in enumerate(E2E["ai"]):
        pos_tgt[idx] = E2E["q_arm_cmd"][k]
    # 그리퍼
    pos_tgt[E2E["si"][0]] = float(E2E["grip_target"][0])
    pos_tgt[E2E["si"][1]] = float(E2E["grip_target"][1])
    # 4바퀴 조향 직진 고정 (0.0 rad) + 부드러운 가속 램핑 속도 제어 (120Hz 연속 속도 적분 + 바퀴 회전 동기화)
    for idx in E2E["sti"]:
        pos_tgt[idx] = 0.0

    dv = float(E2E["vx"]) - float(E2E["vx_cur"])
    max_dv = float(E2E["max_accel"]) * float(dt)
    E2E["vx_cur"] = float(E2E["vx_cur"]) + float(np.clip(dv, -max_dv, max_dv))
    omega = float(E2E["vx_cur"]) / float(E2E["wheel_r"])
    for idx in E2E["wi"]:
        vel_tgt[idx] = omega

    idx_arr = np.array([0], dtype=np.int32)
    v.set_dof_position_targets(pos_tgt.reshape(1, -1), idx_arr)
    v.set_dof_velocity_targets(vel_tgt.reshape(1, -1), idx_arr)
    # 주행 중·정지 파지 중 모두 차체 수평/접지 높이 고정 (바퀴 바닥 침투·전복 원천 차단, 팔·그리퍼·봉투 물리는 100% 활성)
    if E2E["driving"]:
        E2E["amr_x_kin"] += float(E2E["vx_cur"]) * float(dt)
    tf = np.array(v.get_root_transforms(), dtype=np.float32)
    tf[0, 0] = float(E2E["amr_x_kin"])
    tf[0, 1] = 0.0
    tf[0, 2] = float(E2E["z_init"]) if E2E["z_init"] is not None else float(tf[0, 2])
    tf[0, 3:7] = [0.0, 0.0, 0.0, 1.0]
    v.set_root_transforms(tf, idx_arr)
    vx_root = float(E2E["vx_cur"]) if E2E["driving"] else 0.0
    v.set_root_velocities(np.array([[vx_root, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32), idx_arr)

    # 접촉력 센서 실시간 갱신 (본체 패드 Housing + 양쪽 핑거)
    cvw = E2E.get("contact_views")
    if cvw is not None:
        for k, sens in cvw.items():
            try:
                val = float(np.linalg.norm(sens.get_contact_force_matrix(dt)[0, 0]))
                if np.isfinite(val):
                    E2E["contact_N"][k] = 0.6 * E2E["contact_N"][k] + 0.4 * val
                    E2E["contact_peak_N"][k] = max(E2E["contact_peak_N"][k], val)
            except Exception:
                pass

builtins._e2e_phys_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_on_phys_step)
print("SETUP_OK")
"""

REMOTE_CAPTURE_SNIPPET = r"""
import base64, builtins, io, json, time
import cv2
import numpy as np
import omni.kit.app
import omni.usd
from pxr import Usd, UsdGeom

E2E = builtins._e2e
st = omni.usd.get_context().get_stage()
W, H = 320, 240
base_prim = st.GetPrimAtPath("/World/arm_amr/base_link")
bag_body = st.GetPrimAtPath("/World/test_bags/bag20L/TiedBagModel")
# 캡처 중에는 디버그 마커가 카메라/YOLO에 찍히지 않도록 숨김
_viz_p = st.GetPrimAtPath("/World/viz_debug")
if _viz_p.IsValid():
    UsdGeom.Imageable(_viz_p).MakeInvisible()

def _grab(cam_path, rgb_ann, dep_ann):
    cam_prim = st.GetPrimAtPath(cam_path)
    cam = UsdGeom.Camera(cam_prim)
    fl = float(cam.GetFocalLengthAttr().Get())
    hap = float(cam.GetHorizontalApertureAttr().Get())
    vap = float(cam.GetVerticalApertureAttr().Get())
    intr = np.array([W * fl / hap, H * fl / vap, W / 2.0, H / 2.0, W, H], dtype=np.float64)
    T_wb = np.array(UsdGeom.Xformable(base_prim).ComputeLocalToWorldTransform(0), dtype=np.float64).T
    T_wc = np.array(UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(0), dtype=np.float64).T
    T_bc = np.linalg.inv(T_wb) @ (T_wc @ np.diag([1.0, -1.0, -1.0, 1.0]))
    rgb = np.asarray(rgb_ann.get_data())
    if rgb.ndim == 3 and rgb.shape[2] >= 3:
        rgb = rgb[:, :, :3].astype(np.uint8)
    else:
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
    dep = np.asarray(dep_ann.get_data(), dtype=np.float32)
    if dep.ndim != 2:
        dep = np.zeros((H, W), dtype=np.float32)
    return rgb, dep, intr, T_bc, T_wb

rgb_f, dep_f, intr_f, T_bc_f, T_wb = _grab(E2E["FRONT_CAM"], E2E["rgb_f"], E2E["dep_f"])
rgb_w, dep_w, intr_w, T_bc_w, _ = _grab(E2E["WRIST_CAM"], E2E["rgb_w"], E2E["dep_w"])

# MSI RTX 5080 GPU에서 직접 YOLO 세그멘테이션 추론
yolo_m = builtins._msi_yolo_model
def _run_msi_yolo(rgb, dep, min_d):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    res = yolo_m.predict(bgr, conf=0.30, verbose=False)[0]
    best_m = np.zeros((H, W), dtype=np.uint8)
    best_c = 0.0
    best_b = np.zeros(4, dtype=np.float32)
    if res.masks is not None and res.boxes is not None:
        for i, (cid, c) in enumerate(zip(res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy())):
            if int(cid) != 0 or float(c) <= best_c:
                continue
            m = res.masks.data[i].cpu().numpy()
            if m.shape != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
            mb = m > 0.5
            vd = dep[mb]
            vd = vd[np.isfinite(vd) & (vd > 0.01)]
            if len(vd) == 0 or float(np.median(vd)) < min_d:
                continue
            best_c = float(c)
            best_m = mb.astype(np.uint8)
            best_b = res.boxes.xyxy[i].cpu().numpy().astype(np.float32)
    return best_m, np.array([best_c], dtype=np.float32), best_b

mask_f, conf_f, box_f = _run_msi_yolo(rgb_f, dep_f, 0.35)
mask_w, conf_w, box_w = _run_msi_yolo(rgb_w, dep_w, 0.38)

# GT 메시 점군 (base_link 기준) + 봉투 월드 중심
T_bw = np.linalg.inv(T_wb)
gt_list = []
for p in Usd.PrimRange(bag_body):
    if p.IsA(UsdGeom.Mesh):
        arr = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], dtype=np.float64)
        if len(arr):
            T_wm = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), dtype=np.float64).T
            T_bm = T_bw @ T_wm
            gt_list.append(arr @ T_bm[:3, :3].T + T_bm[:3, 3])
gt_pts = np.vstack(gt_list).astype(np.float32) if gt_list else np.zeros((0, 3), dtype=np.float32)
bc = UsdGeom.BBoxCache(0, ["default"])
r_bag = bc.ComputeWorldBound(bag_body).ComputeAlignedRange()
bag_w_center = ((np.array(r_bag.GetMin()) + np.array(r_bag.GetMax())) / 2.0).astype(np.float64)

q_cur = np.array(E2E["v"].get_dof_positions()[0], dtype=float)
q_arm = np.array([q_cur[i] for i in E2E["ai"]], dtype=np.float64)

buf = io.BytesIO()
np.savez_compressed(
    buf,
    rgb_f=rgb_f, dep_f=dep_f, intr_f=intr_f, T_bc_f=T_bc_f, mask_f=mask_f, conf_f=conf_f, box_f=box_f,
    rgb_w=rgb_w, dep_w=dep_w, intr_w=intr_w, T_bc_w=T_bc_w, mask_w=mask_w, conf_w=conf_w, box_w=box_w,
    T_wb=T_wb, gt_pts=gt_pts, bag_w_center=bag_w_center, q_arm=q_arm,
    sim_t=np.array([E2E["sim_t"]], dtype=np.float64),
)
print(base64.b64encode(buf.getvalue()).decode("ascii"))
"""


def run_yolo_seg(
    model: YOLO,
    rgb: np.ndarray,
    depth: Optional[np.ndarray] = None,
    conf: float = YOLO_CONF_THRESH,
    min_depth_m: float = 0.38,
) -> Tuple[Optional[np.ndarray], float, Optional[List[float]]]:
    """RGB(H,W,3) 이미지에서 trash_bag(class 0) 세그멘테이션 마스크 추출.
    depth가 주어지면 중앙값 깊이 < min_depth_m 인 후보(손목 카메라의 그리퍼 손가락 오탐)를 자동 제외합니다.
    """
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    res = model.predict(bgr, conf=conf, verbose=False)[0]
    if res.masks is None or res.boxes is None or len(res.boxes) == 0:
        return None, 0.0, None
    h, w = rgb.shape[:2]
    best_mask = None
    best_conf = 0.0
    best_box = None
    for i, (cls_id, c) in enumerate(zip(res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy())):
        if int(cls_id) != TRASH_BAG_CLASS_ID or float(c) <= best_conf:
            continue
        m = res.masks.data[i].cpu().numpy()
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = m > 0.5
        if depth is not None and mask.any():
            valid_d = depth[mask]
            valid_d = valid_d[np.isfinite(valid_d) & (valid_d > 0.01)]
            if len(valid_d) == 0 or float(np.median(valid_d)) < min_depth_m:
                continue
        best_conf = float(c)
        best_mask = mask
        best_box = [float(v) for v in res.boxes.xyxy[i].cpu().numpy()]
    return best_mask, best_conf, best_box


def save_rgb_overlay(rgb: np.ndarray, mask: Optional[np.ndarray], box: Optional[List[float]], label: str, out_path: Path) -> None:
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if mask is not None and mask.any():
        overlay = vis.copy()
        overlay[mask] = (40, 220, 40)
        vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0)
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(vis, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def save_masked_depth(depth: np.ndarray, mask: Optional[np.ndarray], label: str, out_path: Path) -> None:
    """Depth 이미지에 YOLO 마스크를 적용해 배경은 어둡게, 마스킹된 쓰레기 영역만 컬러맵으로 저장."""
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
    norm = np.zeros_like(depth, dtype=np.uint8)
    if valid.any():
        clipped = np.clip(depth, 0.2, 4.0)
        norm = ((1.0 - (clipped - 0.2) / 3.8) * 255.0).astype(np.uint8)
        norm[~valid] = 0
    cmap = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    vis = (cmap.astype(np.float32) * 0.22).astype(np.uint8)  # 배경 어둡게
    med_str = "none"
    if mask is not None and mask.any():
        vis[mask] = cmap[mask]
        d_m = depth[mask & valid]
        if len(d_m):
            med_str = f"{float(np.median(d_m)):.2f}m"
    cv2.putText(vis, f"{label} medD={med_str}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def pull_frame(host: str, port: int) -> Dict:
    out = exec_remote(REMOTE_CAPTURE_SNIPPET, host=host, port=port, timeout=20.0).get("output", "").strip()
    raw = base64.b64decode(out)
    npz = np.load(io.BytesIO(raw))
    return {k: npz[k] for k in npz.files}


def set_remote_cmd(host: str, port: int, vx: Optional[float] = None, lookat_b: Optional[np.ndarray] = None,
                   q_arm: Optional[np.ndarray] = None, grip: Optional[Tuple[float, float]] = None,
                   viz_pts_w: Optional[np.ndarray] = None, pc_tgt_w: Optional[np.ndarray] = None,
                   gt_tgt_w: Optional[np.ndarray] = None, ik_pts_w: Optional[List[List[float]]] = None) -> None:
    lines = ["import builtins, numpy as np", "E = builtins._e2e"]
    if vx is not None:
        lines.append(f"E['vx'] = {float(vx):.4f}")
    if lookat_b is not None:
        arr = [round(float(v), 4) for v in lookat_b]
        lines.append(f"q_lk, _, _ = E['make_lookat_q'](np.array({arr}), E['q_arm_cmd'])")
        lines.append("E['q_arm_target'] = q_lk")
    if q_arm is not None:
        arr = [round(float(v), 5) for v in q_arm]
        lines.append(f"E['q_arm_target'] = np.array({arr}, dtype=float)")
    if grip is not None:
        lines.append(f"E['grip_target'] = ({float(grip[0]):.4f}, {float(grip[1]):.4f})")
    if viz_pts_w is not None or pc_tgt_w is not None or gt_tgt_w is not None or ik_pts_w is not None:
        pts_s = "None" if viz_pts_w is None else repr(np.round(viz_pts_w[::max(1, len(viz_pts_w)//180)], 3).tolist())
        pc_s = "None" if pc_tgt_w is None else repr([round(float(v), 4) for v in pc_tgt_w])
        gt_s = "None" if gt_tgt_w is None else repr([round(float(v), 4) for v in gt_tgt_w])
        ik_s = "None" if ik_pts_w is None else repr([[round(float(v), 4) for v in p] for p in ik_pts_w])
        lines.append(f"E['update_viz']({pts_s}, {pc_s}, {gt_s}, {ik_s})")
    exec_remote("\n".join(lines), host=host, port=port, timeout=15.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="10m 복도 YOLO + 속도주행 + Look-At + 점군누적 + 물리파지 E2E")
    parser.add_argument("--host", default="10.10.0.2")
    parser.add_argument("--port", type=int, default=8226)
    parser.add_argument("--accum-start-dist", type=float, default=1.4,
                        help="다중 시점 점군 누적을 시작할 거리 임계값(m). 이 거리 밖에서는 단발 캡처만 기록하고 누적하지 않음.")
    parser.add_argument("--accum-step-m", type=float, default=0.20,
                        help="근접 구간 내 점군 키프레임 누적 간격(m). 이전 누적 위치에서 이 거리 이상 이동했을 때만 누적.")
    parser.add_argument("--dx-offset-m", type=float, default=0.0,
                        help="[일회성 분리 검증용] Stage 4 파지 점군에 X(깊이) 오프셋(m)을 더해 dX 편향 영향만 단독 확인 (기본 0.0).")
    args = parser.parse_args()

    print(f"[1/5] YOLO seg model runs on MSI RTX 5080 GPU: {YOLO_WEIGHTS.name}")

    print(f"[2/5] Setting up 12m corridor + Arm AMR + 20L bag on {args.host}:{args.port} ...")
    res = exec_remote(REMOTE_SETUP_SCRIPT, host=args.host, port=args.port, timeout=30.0)
    print("Remote setup:", res.get("output", "").strip())

    # 물리 엔진 + 렌더 파이프라인 안정화 대기
    for _ in range(15):
        time.sleep(0.5)
        r = exec_remote("import builtins; print(builtins._e2e['ready'])", host=args.host, port=args.port).get("output", "").strip()
        if r == "True":
            break
    time.sleep(1.0)

    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_accum{args.accum_start_dist:.1f}m"
    run_dir = REPO_ROOT / "captures" / "runs" / run_id
    frames_dir = run_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    prov = PointCloudGeometryProvider()
    near_reset_done = False   # accum_start_dist 이내 진입 시점부터 키프레임 누적 시작
    last_accum_x: Optional[float] = None  # 마지막 키프레임 누적 시 AMR X 좌표

    rng = np.random.default_rng(42)
    detected = False
    views_accum = 0
    goal_x_world = BAG_WORLD_X_M - INITIAL_GOAL_OFFSET_M  # Stage 1: 봉투 앞 4m (x=4.0m)
    step_logs: List[Dict] = []

    print(f"[3/5] Starting velocity-driven approach (start x={AMR_START_X_M}m -> init goal x={goal_x_world}m, bag x={BAG_WORLD_X_M}m)")
    print("Step | SimT | State             | AMR_X | GoalX | Dist  | YOLO(F/W)     | Views | Pts | dXYZ_cm (PC-GT)      | W(PC/GT)")
    print("-" * 124)

    for step in range(MAX_DRIVE_STEPS):
        fr = pull_frame(args.host, args.port)
        T_wb = fr["T_wb"]
        amr_x = float(T_wb[0, 3])
        bag_w = fr["bag_w_center"]
        true_dist = float(bag_w[0] - amr_x)
        sim_t = float(fr["sim_t"][0])

        # GT 점군 (base_link)
        gt_raw = fr["gt_pts"].astype(np.float64)
        gt_pts = voxel_downsample(gt_raw[gt_raw[:, 2] >= FLOOR_MARGIN_M]) if len(gt_raw) else np.zeros((0, 3))

        # MSI RTX 5080 GPU에서 추론 완료된 YOLO 마스크 수신
        conf_f = float(fr["conf_f"][0])
        mask_f = fr["mask_f"].astype(bool) if conf_f >= YOLO_CONF_THRESH else None
        box_f = fr["box_f"].tolist() if conf_f >= YOLO_CONF_THRESH else None
        conf_w = float(fr["conf_w"][0])
        mask_w = fr["mask_w"].astype(bool) if conf_w >= YOLO_CONF_THRESH else None
        box_w = fr["box_w"].tolist() if conf_w >= YOLO_CONF_THRESH else None

        intr_f = CameraIntrinsics(*[float(v) for v in fr["intr_f"][:4]], int(fr["intr_f"][4]), int(fr["intr_f"][5]))
        intr_w = CameraIntrinsics(*[float(v) for v in fr["intr_w"][:4]], int(fr["intr_w"][4]), int(fr["intr_w"][5]))

        def _median_depth(dep, mask):
            if mask is None or not mask.any():
                return 99.0
            d = dep[mask]
            d = d[np.isfinite(d) & (d > 0.05)]
            return float(np.median(d)) if len(d) else 99.0

        # Stage 2: 전면 또는 손목 YOLO가 쓰레기 봉투를 인식하면 목표를 파지 가능 거리로 즉시 변경
        if not detected and ((mask_f is not None and conf_f >= YOLO_CONF_THRESH) or (mask_w is not None and conf_w >= YOLO_CONF_THRESH)):
            detected = True
            c_det = max(conf_f, conf_w)
            print(f"  >>> [YOLO DETECTED at step={step}, dist={true_dist:.2f}m, conf={c_det:.2f}] Switching goal -> pickable position!")

        # 주행 중 점군 누적은 손목 D455 단독 사용 (front_camera는 탐색 전용으로만 사용)
        in_accum_zone = (true_dist <= args.accum_start_dist)
        if not in_accum_zone:
            if detected and mask_w is not None and int(mask_w.sum()) >= 60 and _median_depth(fr["dep_w"], mask_w) <= 3.5:
                views_accum = prov.update_from_rgbd("bag20L", fr["dep_w"], mask_w, intr_w, fr["T_bc_w"], T_wb, reset=True)
        else:
            need_keyframe = (not near_reset_done) or (last_accum_x is None) or (abs(amr_x - last_accum_x) >= args.accum_step_m)
            if detected and need_keyframe:
                if mask_w is not None and int(mask_w.sum()) >= 60 and _median_depth(fr["dep_w"], mask_w) <= 3.0:
                    views_accum = prov.update_from_rgbd("bag20L", fr["dep_w"], mask_w, intr_w, fr["T_bc_w"], T_wb, reset=(not near_reset_done))
                    near_reset_done = True
                    last_accum_x = amr_x
        n_views = views_accum

        pts_pc = prov.get_points_in_base_link("bag20L", T_wb) if detected else np.zeros((0, 3))

        # 상태 & 목표 위치 & 속도 결정
        if not detected:
            state = "STAGE1_SEARCH"
            # 인식 전: GT + 노이즈(±5cm)로 대략적 방향만 유지, 목표는 봉투 앞 4m
            noisy_bag_b = (np.linalg.inv(T_wb) @ np.append(bag_w, 1.0))[:3] + rng.normal(0.0, 0.05, size=3)
            lookat_b = noisy_bag_b if true_dist < 5.0 else np.array([3.0, 0.0, 0.25])
            rem = goal_x_world - amr_x
            vx = DRIVE_SPEED_FAST_MPS if rem > 0.15 else 0.15
        else:
            # YOLO + Depth로 계산된 봉투 X 좌표로 목표 갱신 (파지 가능 거리 0.80m)
            if len(pts_pc) >= 20:
                est_bag_b = np.mean(pts_pc, axis=0)
                est_bag_w = (T_wb @ np.append(est_bag_b, 1.0))[:3]
                goal_x_world = float(est_bag_w[0] - PICK_STANDOFF_M)
                lookat_b = est_bag_b
            else:
                goal_x_world = float(bag_w[0] - PICK_STANDOFF_M)
                lookat_b = (np.linalg.inv(T_wb) @ np.append(bag_w, 1.0))[:3]

            rem = goal_x_world - amr_x
            if rem <= 0.04:
                state = "STAGE4_ARRIVED"
                vx = 0.0
            else:
                state = "STAGE3_APPROACH"
                vx = float(np.clip(0.45 * rem, 0.16, DRIVE_SPEED_SLOW_MPS if rem < 1.5 else DRIVE_SPEED_FAST_MPS))

        # 원격 grasp_planner 평가 (PC vs GT)
        eval_code = f"""
import sys, json, numpy as np
sys.path.insert(0, '/tmp/part3_e2e')
from grasp_planner import classify_and_extract_targets, generate_grasp_candidates, pre_ik_safety_filter
gt = np.array({np.round(gt_pts, 4).tolist()}, dtype=float)
pc = np.array({np.round(pts_pc, 4).tolist()}, dtype=float)
out = {{}}
if len(gt) >= 15:
    gr = classify_and_extract_targets(gt)
    gc, _ = generate_grasp_candidates(gt)
    gs, grej = pre_ik_safety_filter(gc)
    out['gt'] = {{'morph': gr['morphology'], 'tgt': np.round(gr['targets'][0][0], 4).tolist(), 'w_cm': round(float(gr['targets'][0][3]*100), 2), 'safe': len(gs), 'rej': grej}}
if len(pc) >= 20:
    pr = classify_and_extract_targets(pc)
    pc_c, _ = generate_grasp_candidates(pc)
    ps, prej = pre_ik_safety_filter(pc_c)
    out['pc'] = {{'morph': pr['morphology'], 'tgt': np.round(pr['targets'][0][0], 4).tolist(), 'w_cm': round(float(pr['targets'][0][3]*100), 2), 'safe': len(ps), 'rej': prej}}
print(json.dumps(out))
"""
        ev = json.loads(exec_remote(eval_code, host=args.host, port=args.port, timeout=15.0).get("output", "{}").strip() or "{}")

        dxyz_cm = None
        pc_tgt_w = None
        gt_tgt_w = None
        if "gt" in ev:
            gt_tgt_w = (T_wb @ np.append(ev["gt"]["tgt"], 1.0))[:3]
        if "pc" in ev:
            pc_tgt_w = (T_wb @ np.append(ev["pc"]["tgt"], 1.0))[:3]
        if "pc" in ev and "gt" in ev:
            dxyz_cm = [round((ev["pc"]["tgt"][i] - ev["gt"]["tgt"][i]) * 100.0, 2) for i in range(3)]

        # 매 스텝 뷰포트에 누적 점군 + PC/GT 타겟 마커 표시 (viz_debug는 purpose=guide라 카메라/YOLO 입력에는 미포함)
        pts_w = (pts_pc @ T_wb[:3, :3].T + T_wb[:3, 3]) if len(pts_pc) else None
        set_remote_cmd(args.host, args.port, vx=vx, lookat_b=lookat_b, viz_pts_w=pts_w, pc_tgt_w=pc_tgt_w, gt_tgt_w=gt_tgt_w)

        # 프레임 이미지(원본 RGB / YOLO 오버레이 / YOLO 마스킹 Depth) + 점군 거리별 저장
        tag = f"step_{step:02d}_d{true_dist:.2f}m"
        cv2.imwrite(str(frames_dir / f"{tag}_front_raw.png"), cv2.cvtColor(fr["rgb_f"], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(frames_dir / f"{tag}_wrist_raw.png"), cv2.cvtColor(fr["rgb_w"], cv2.COLOR_RGB2BGR))
        save_rgb_overlay(fr["rgb_f"], mask_f, box_f, f"S{step:02d} {state} d={true_dist:.2f}m F:{conf_f:.2f}", frames_dir / f"{tag}_front_yolo.png")
        save_rgb_overlay(fr["rgb_w"], mask_w, box_w, f"S{step:02d} WRIST d={true_dist:.2f}m W:{conf_w:.2f}", frames_dir / f"{tag}_wrist_yolo.png")
        save_masked_depth(fr["dep_f"], mask_f, f"S{step:02d} FRONT d={true_dist:.2f}m", frames_dir / f"{tag}_front_depth_masked.png")
        save_masked_depth(fr["dep_w"], mask_w, f"S{step:02d} WRIST d={true_dist:.2f}m", frames_dir / f"{tag}_wrist_depth_masked.png")
        # 몽타주 플롯 호환용 파일도 함께 저장
        save_rgb_overlay(fr["rgb_f"], mask_f, box_f, f"S{step:02d} {state} d={true_dist:.2f}m F:{conf_f:.2f}", frames_dir / f"step_{step:02d}_front.png")
        save_rgb_overlay(fr["rgb_w"], mask_w, box_w, f"S{step:02d} WRIST d={true_dist:.2f}m W:{conf_w:.2f}", frames_dir / f"step_{step:02d}_wrist.png")
        np.savez_compressed(frames_dir / f"step_{step:02d}_pc.npz", pc_pts=pts_pc.astype(np.float32), gt_pts=gt_pts.astype(np.float32), T_wb=T_wb)

        rec = {
            "step": step,
            "sim_t": round(sim_t, 2),
            "state": state,
            "amr_x_m": round(amr_x, 3),
            "goal_x_m": round(goal_x_world, 3),
            "true_dist_m": round(true_dist, 3),
            "vx_cmd": round(vx, 3),
            "yolo_front_conf": round(conf_f, 3),
            "yolo_wrist_conf": round(conf_w, 3),
            "yolo_front_px": int(mask_f.sum()) if mask_f is not None else 0,
            "yolo_wrist_px": int(mask_w.sum()) if mask_w is not None else 0,
            "views": int(n_views),
            "pc_n_pts": int(len(pts_pc)),
            "gt_n_pts": int(len(gt_pts)),
            "pc_eval": ev.get("pc"),
            "gt_eval": ev.get("gt"),
            "dXYZ_cm": dxyz_cm,
        }
        step_logs.append(rec)

        d_str = str(dxyz_cm) if dxyz_cm else "N/A"
        w_str = f"{ev['pc']['w_cm']:4.1f}/{ev['gt']['w_cm']:4.1f}" if ("pc" in ev and "gt" in ev) else "  N/A   "
        print(f"{step:4d} | {sim_t:4.1f} | {state:17s} | {amr_x:5.2f} | {goal_x_world:5.2f} | {true_dist:5.2f} | "
              f"{conf_f:4.2f}/{conf_w:4.2f}     | {n_views:5d} | {len(pts_pc):3d} | {d_str:20s} | {w_str}")

        if state == "STAGE4_ARRIVED":
            break
        time.sleep(SAMPLE_INTERVAL_S)

    # -----------------------------------------------------------------------
    # Stage 4-A: 도착 후 손목 D455 단독 4-포즈 능동 스캔 (하단 수평 / 상단 고각 / 좌측 / 우측)
    # -----------------------------------------------------------------------
    print("\n[4/5] Executing Stage 4-A: Wrist D455 4-Pose Active Scan (LOW_FRONT / HIGH_TOP / SIDE_LEFT / SIDE_RIGHT) ...")
    exec_remote("import builtins; builtins._e2e['vx'] = 0.0; builtins._e2e['vx_cur'] = 0.0; builtins._e2e['driving'] = False", host=args.host, port=args.port)
    time.sleep(0.5)

    def _wait_arm_reached(q_goal: np.ndarray, timeout_s: float = 6.0, tol_rad: float = 0.035) -> float:
        t0 = time.monotonic()
        err = 99.0
        while time.monotonic() - t0 < timeout_s:
            q_str = exec_remote(
                "import builtins, json; E=builtins._e2e; q=E['v'].get_dof_positions()[0]; "
                "print(json.dumps([float(q[i]) for i in E['ai']]))",
                host=args.host, port=args.port, timeout=10.0,
            ).get("output", "[]").strip()
            q_now = np.array(json.loads(q_str), dtype=float)
            err = float(np.max(np.abs(q_now - q_goal)))
            if err <= tol_rad:
                break
            time.sleep(0.15)
        return err

    fr_arr = pull_frame(args.host, args.port)
    T_wb_arr = fr_arr["T_wb"]
    pts_arr = prov.get_points_in_base_link("bag20L", T_wb_arr)
    est_bag_b = np.mean(pts_arr, axis=0) if len(pts_arr) >= 15 else (np.linalg.inv(T_wb_arr) @ np.append(fr_arr["bag_w_center"], 1.0))[:3]

    # 3-포즈 손목 카메라 위치(base_link 기준): 수평 정면(상판) / 좌측 상단 / 우측 상단
    scan_poses = [
        ("LOW_FRONT",  [0.28,  0.00, 0.72]),
        ("SIDE_LEFT",  [0.34,  0.25, 0.96]),
        ("SIDE_RIGHT", [0.34, -0.25, 0.96]),
    ]
    scan_log = []
    scan_views = 0
    q_left_sol = None
    for s_name, h_pos in scan_poses:
        # SIDE_RIGHT는 SIDE_LEFT 해의 좌우 대칭(q1, q4 부호 반전)을 시드로 써서 IK가 100% 대칭 수렴해 봉투 정중앙을 주시
        if s_name == "SIDE_RIGHT" and q_left_sol is not None:
            seed_expr = f"np.array([{-q_left_sol[0]:.5f}, {q_left_sol[1]:.5f}, {q_left_sol[2]:.5f}, {-q_left_sol[3]:.5f}, {q_left_sol[4]:.5f}, {q_left_sol[5]:.5f}])"
        else:
            seed_expr = "E['Q_WATCH']"
        q_s_raw = exec_remote(
            f"import builtins, json, numpy as np; E=builtins._e2e; "
            f"q, ok = E['make_scan_pose_q'](np.array({h_pos}), np.array({np.round(est_bag_b, 3).tolist()}), {seed_expr}); "
            f"E['q_arm_target'] = q; print(json.dumps({{'q': [float(v) for v in q], 'ok': bool(ok)}}))",
            host=args.host, port=args.port, timeout=15.0,
        ).get("output", "{}").strip()
        q_info = json.loads(q_s_raw)
        q_s = np.array(q_info["q"], dtype=float)
        if s_name == "SIDE_LEFT":
            q_left_sol = q_s.copy()
        _wait_arm_reached(q_s, timeout_s=5.5, tol_rad=0.03)
        time.sleep(0.40)
        fr_s = pull_frame(args.host, args.port)
        conf_ws = float(fr_s["conf_w"][0])
        mask_ws = fr_s["mask_w"].astype(bool) if conf_ws >= YOLO_CONF_THRESH else None
        box_ws = fr_s["box_w"].tolist() if conf_ws >= YOLO_CONF_THRESH else None
        intr_ws = CameraIntrinsics(*[float(v) for v in fr_s["intr_w"][:4]], int(fr_s["intr_w"][4]), int(fr_s["intr_w"][5]))
        if mask_ws is not None and int(mask_ws.sum()) >= 50:
            # 로봇 자체(그리퍼·차체 x <= 0.45m) 점군을 제외하기 위해 깊이 < 0.45m 픽셀 마스킹
            dep_clean = fr_s["dep_w"].copy()
            dep_clean[dep_clean < 0.45] = 0.0
            scan_views = prov.update_from_rgbd("bag20L", dep_clean, mask_ws, intr_ws, fr_s["T_bc_w"], fr_s["T_wb"], reset=(scan_views == 0))

        # 포즈별 누적 점군 vs GT 오차 계산 및 .npz 저장 (시각화용)
        pts_s = prov.get_points_in_base_link("bag20L", fr_s["T_wb"])
        gt_s_raw = fr_s["gt_pts"].astype(np.float64)
        gt_s = voxel_downsample(gt_s_raw[gt_s_raw[:, 2] >= FLOOR_MARGIN_M]) if len(gt_s_raw) else np.zeros((0, 3))
        np.savez_compressed(frames_dir / f"scan_{s_name}_pc.npz", pc_pts=pts_s.astype(np.float32), gt_pts=gt_s.astype(np.float32))
        s_dxyz = None
        s_pc_w = None
        s_gt_w = None
        if len(pts_s) >= 20 and len(gt_s) >= 15:
            ev_s = json.loads(exec_remote(
                f"import sys, json, numpy as np; sys.path.insert(0, '/tmp/part3_e2e'); "
                f"from grasp_planner import classify_and_extract_targets; "
                f"pr=classify_and_extract_targets(np.array({np.round(pts_s,4).tolist()})); "
                f"gr=classify_and_extract_targets(np.array({np.round(gt_s,4).tolist()})); "
                f"print(json.dumps({{'pc_t':pr['targets'][0][0].tolist(),'pc_w':round(float(pr['targets'][0][3]*100),2),"
                f"'gt_t':gr['targets'][0][0].tolist(),'gt_w':round(float(gr['targets'][0][3]*100),2)}}))",
                host=args.host, port=args.port, timeout=15.0,
            ).get("output", "{}").strip() or "{}")
            if "pc_t" in ev_s:
                s_dxyz = [round((ev_s["pc_t"][i] - ev_s["gt_t"][i]) * 100.0, 2) for i in range(3)]
                s_pc_w, s_gt_w = ev_s["pc_w"], ev_s["gt_w"]

        cv2.imwrite(str(frames_dir / f"scan_{s_name}_wrist_raw.png"), cv2.cvtColor(fr_s["rgb_w"], cv2.COLOR_RGB2BGR))
        save_rgb_overlay(fr_s["rgb_w"], mask_ws, box_ws, f"SCAN {s_name} W:{conf_ws:.2f}", frames_dir / f"scan_{s_name}_wrist_yolo.png")
        save_masked_depth(fr_s["dep_w"], mask_ws, f"SCAN {s_name}", frames_dir / f"scan_{s_name}_wrist_depth_masked.png")
        scan_log.append({
            "pose": s_name, "housing_pos_base": h_pos, "yolo_conf": round(conf_ws, 3),
            "mask_px": int(mask_ws.sum()) if mask_ws is not None else 0,
            "accum_views": scan_views, "n_pts": int(len(pts_s)),
            "dXYZ_cm": s_dxyz, "pc_w_cm": s_pc_w, "gt_w_cm": s_gt_w,
        })
        print(f"  [ActiveScan {s_name:10s}] conf={conf_ws:.2f}, views={scan_views}, pts={len(pts_s)}, dXYZ={s_dxyz}cm, W={s_pc_w}/{s_gt_w}cm")

    # -----------------------------------------------------------------------
    # Stage 4-B: 4-포즈 손목 누적 점군 -> 파지 플래닝 & IK -> 불가 시 자동 재배치 -> 물리 파지
    # -----------------------------------------------------------------------
    print("  -> Running Grasp Planning + Official IK on 4-Pose Wrist Active Scan Cloud ...")

    def _plan_and_solve_ik(pts_b: np.ndarray, T_wb_now: np.ndarray) -> Dict:
        if len(pts_b) < 20:
            return {"raw_cands": 0, "safe_cands": 0, "ik_ok": False, "reason": "too_few_points"}
        if abs(args.dx_offset_m) > 1e-6:
            pts_b = pts_b.copy()
            pts_b[:, 0] += float(args.dx_offset_m)
        code = f"""
import builtins, json, sys, numpy as np
sys.path.insert(0, '/tmp/part3_e2e')
from grasp_planner import (
    compute_amr_backoff_pose,
    generate_grasp_candidates,
    pre_ik_safety_filter,
    select_best_grasp_with_ik,
)

E = builtins._e2e
pts = np.array({np.round(pts_b, 4).tolist()}, dtype=float)
T_wb = np.array({np.round(T_wb_now, 5).tolist()}, dtype=float)
cands, info = generate_grasp_candidates(pts)
safe, rej = pre_ik_safety_filter(cands)

def _ik_adapter(T_base, T_goal, q0, iters=70):
    q, ok, err_norm = E['ik'](T_base, T_goal, q0, iters=iters)
    return q, ok, np.full(6, float(err_norm), dtype=float)

sol = None
if safe:
    sol = select_best_grasp_with_ik(
        passed_cands=safe,
        T_base_arm=E['T_base_arm0'],
        fk_fn=E['fk'],
        ik_fn=_ik_adapter,
        q_current=E['Q_WATCH'].copy(),
        q_seed_hint=np.radians([0.0, 30.0, 75.0, 0.0, 75.0, -180.0]),
        iters=90,
    )

out = {{'raw_cands': len(cands), 'safe_cands': len(safe), 'rej': rej, 'ik_ok': False}}
if sol is not None:
    out.update({{
        'ik_ok': True,
        'score': sol['score'],
        'clearance_m': sol['clearance_m'],
        'pitch_deg': sol['pitch_deg'],
        'yaw_off_deg': sol['yaw_off_deg'],
        'pre_slide_m': sol.get('pre_slide_m', 0.0),
        'tcp_grasp_base': np.round(sol['tcp_grasp_base'], 4).tolist(),
        'hover_base': np.round(sol['tcp_hover_base'], 4).tolist(),
        'pre_base': np.round(sol['tcp_pre_base'], 4).tolist(),
        'grasp_base': np.round(sol['tcp_grasp_base'], 4).tolist(),
        'lift_base': np.round(sol['tcp_lift_base'], 4).tolist(),
        'q_hover': np.round(sol['q_hover'], 4).tolist(),
        'q_pre': np.round(sol['q_pre'], 4).tolist(),
        'q_grasp': np.round(sol['q_grasp'], 4).tolist(),
        'q_lift': np.round(sol['q_lift'], 4).tolist(),
        'ik_err_m': [0.0, 0.0, 0.0, 0.0],
    }})
    # 본체 패드(Housing) 접촉 감지용 심층 접근 목표 (접근축 방향으로 +5cm 더 진입)
    T_deep = sol['T_grasp_base'].copy()
    T_deep[:3, 3] = T_deep[:3, 3] + 0.05 * np.asarray(sol['ax_base'], dtype=float)
    q_deep, ok_d, _ = _ik_adapter(E['T_base_arm0'], T_deep, sol['q_grasp'], iters=80)
    out['q_grasp_deep'] = np.round(q_deep if ok_d else sol['q_grasp'], 4).tolist()
else:
    backoff = compute_amr_backoff_pose(pts, T_wb)
    out['backoff'] = {{k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in backoff.items()}}
print(json.dumps(out))
"""
        raw = exec_remote(code, host=args.host, port=args.port, timeout=25.0).get("output", "").strip()
        return json.loads(raw) if raw.startswith("{") else {"ik_ok": False, "error": raw}

    def _drive_to_x(target_x: float) -> None:
        exec_remote("import builtins; builtins._e2e['driving'] = True", host=args.host, port=args.port)
        for _ in range(30):
            cur_x = float(exec_remote("import builtins; print(builtins._e2e['amr_x_kin'])", host=args.host, port=args.port).get("output", "0").strip())
            dx = target_x - cur_x
            if abs(dx) <= 0.025:
                break
            vx_cmd = float(np.clip(dx * 0.9, -0.22, 0.22))
            if abs(vx_cmd) < 0.08:
                vx_cmd = 0.08 if dx > 0 else -0.08
            set_remote_cmd(args.host, args.port, vx=vx_cmd)
            time.sleep(0.25)
        exec_remote("import builtins; builtins._e2e['vx'] = 0.0; builtins._e2e['vx_cur'] = 0.0; builtins._e2e['driving'] = False", host=args.host, port=args.port)
        time.sleep(0.5)

    # 최대 3회 자동 재배치 시도 (바닥 z=0.14m 기준 M0609 IK 스윗스팟 0.68m -> 0.65m -> 0.71m 순으로 보정)
    repos_standoffs = [0.68, 0.65, 0.71]
    repos_history = []
    fr_final = pull_frame(args.host, args.port)
    T_wb_f = fr_final["T_wb"]
    pts_final = prov.get_points_in_base_link("bag20L", T_wb_f)
    bag_z_before = float(fr_final["bag_w_center"][2])
    pick_plan = _plan_and_solve_ik(pts_final, T_wb_f)

    for r_idx, standoff_m in enumerate(repos_standoffs):
        if pick_plan.get("ik_ok"):
            break
        cur_x = float(T_wb_f[0, 3])
        if len(pts_final) >= 20:
            bag_w_x = float((T_wb_f @ np.append(np.mean(pts_final, axis=0), 1.0))[0])
            suggested_x = bag_w_x - standoff_m
        else:
            suggested_x = float(fr_final["bag_w_center"][0]) - standoff_m
        print(f"  >>> [AUTO-REPOSITION #{r_idx+1}] IK 불가(safe={pick_plan.get('safe_cands', 0)}) -> AMR {cur_x:.2f}m -> {suggested_x:.2f}m 이동")
        _drive_to_x(suggested_x)
        fr_final = pull_frame(args.host, args.port)
        T_wb_f = fr_final["T_wb"]
        pts_final = prov.get_points_in_base_link("bag20L", T_wb_f)
        pick_plan = _plan_and_solve_ik(pts_final, T_wb_f)
        repos_history.append({
            "attempt": r_idx + 1,
            "from_x_m": round(cur_x, 3),
            "to_x_m": round(float(T_wb_f[0, 3]), 3),
            "standoff_m": standoff_m,
            "safe_cands": pick_plan.get("safe_cands", 0),
            "ik_ok": bool(pick_plan.get("ik_ok", False)),
        })

    pick_plan["reposition_history"] = repos_history
    print("Grasp Plan + IK:", json.dumps({k: v for k, v in pick_plan.items() if not k.startswith("q_")}, indent=2))

    # 뷰포트에 IK 4단계 마커 표시
    if pick_plan.get("ik_ok"):
        ik_w = [(T_wb_f @ np.append(pick_plan[k], 1.0))[:3].tolist() for k in ("hover_base", "pre_base", "grasp_base", "lift_base")]
        set_remote_cmd(args.host, args.port, ik_pts_w=ik_w)

        # 1) HOVER -> PRE_GRASP (그리퍼 완전 열림)
        for phase, q_key in [("HOVER", "q_hover"), ("PRE_GRASP", "q_pre")]:
            q_tgt = np.array(pick_plan[q_key], dtype=float)
            print(f"  -> Executing {phase} ...")
            set_remote_cmd(args.host, args.port, vx=0.0, q_arm=q_tgt, grip=(0.0, 0.0))
            rem_err = _wait_arm_reached(q_tgt, timeout_s=6.0)
            print(f"     {phase} reached (max_joint_err={rem_err:.3f} rad)")
            time.sleep(0.25)

        # 2) 접촉력 기반 하강 (GRASP_DESCEND_CONTACT):
        #    본체 패드(Housing >= 2.5N) 또는 핑거(>= 8N) 접촉이 감지되면 그 자리에서 즉시 정지!
        exec_remote("import builtins; builtins._e2e['contact_peak_N']={'housing':0.0,'f_neg':0.0,'f_pos':0.0}", host=args.host, port=args.port)
        q_deep = np.array(pick_plan.get("q_grasp_deep", pick_plan["q_grasp"]), dtype=float)
        print("  -> Executing GRASP_DESCEND (Housing palm contact-guided, +5cm deep) ...")
        set_remote_cmd(args.host, args.port, vx=0.0, q_arm=q_deep, grip=(0.0, 0.0))
        t0_d = time.monotonic()
        contact_stopped = False
        q_hold = q_deep.copy()
        while time.monotonic() - t0_d < 5.0:
            st_c = json.loads(exec_remote(
                "import builtins, json; E=builtins._e2e; q=E['v'].get_dof_positions()[0]; "
                "print(json.dumps({'q':[float(q[i]) for i in E['ai']], 'c':E['contact_N'], 'p':E['contact_peak_N']}))",
                host=args.host, port=args.port, timeout=10.0,
            ).get("output", "{}").strip() or "{}")
            c_now = st_c.get("c", {})
            q_now = np.array(st_c.get("q", q_deep), dtype=float)
            if c_now.get("housing", 0.0) >= 2.5 or max(c_now.get("f_neg", 0.0), c_now.get("f_pos", 0.0)) >= 8.0:
                q_hold = q_now
                set_remote_cmd(args.host, args.port, vx=0.0, q_arm=q_hold, grip=(0.0, 0.0))
                contact_stopped = True
                print(f"     [PALM/FINGER CONTACT DETECTED] housing={c_now.get('housing',0):.1f}N, f_neg={c_now.get('f_neg',0):.1f}N, f_pos={c_now.get('f_pos',0):.1f}N -> Stopping descent!")
                break
            if float(np.max(np.abs(q_now - q_deep))) <= 0.035:
                q_hold = q_now
                print(f"     Reached deep grasp pose (housing={c_now.get('housing',0):.1f}N)")
                break
            time.sleep(0.10)

        # 3) 접촉력 피드백 그리퍼 닫기 (양쪽 핑거 >= 45N 또는 최대 닫힘 0.12m)
        print("  -> Executing FORCE_GRIP_CLOSE ...")
        slide = 0.0
        grip_forces = {}
        while slide < 0.12:
            slide = min(0.12, slide + 0.015)
            set_remote_cmd(args.host, args.port, vx=0.0, q_arm=q_hold, grip=(slide, -slide))
            time.sleep(0.18)
            grip_forces = json.loads(exec_remote(
                "import builtins, json; print(json.dumps(builtins._e2e['contact_N']))",
                host=args.host, port=args.port, timeout=10.0,
            ).get("output", "{}").strip() or "{}")
            if grip_forces.get("f_neg", 0.0) >= 110.0 and grip_forces.get("f_pos", 0.0) >= 110.0:
                print(f"     [GRIP FORCE REACHED] slide={slide:.3f}m, f_neg={grip_forces['f_neg']:.1f}N, f_pos={grip_forces['f_pos']:.1f}N")
                break
        time.sleep(0.5)

        # 4) LIFT
        q_lift = np.array(pick_plan["q_lift"], dtype=float)
        print("  -> Executing LIFT ...")
        set_remote_cmd(args.host, args.port, vx=0.0, q_arm=q_lift, grip=(slide, -slide))
        _wait_arm_reached(q_lift, timeout_s=6.0)
        time.sleep(1.0)
        pick_plan["contact_stopped_descent"] = contact_stopped
        pick_plan["final_grip_slide_m"] = round(slide, 4)
        pick_plan["final_grip_forces_N"] = {k: round(float(v), 1) for k, v in grip_forces.items()}

        fr_after = pull_frame(args.host, args.port)
        bag_z_after = float(fr_after["bag_w_center"][2])
        dz_lift = bag_z_after - bag_z_before
        pick_plan["bag_z_before_m"] = round(bag_z_before, 4)
        pick_plan["bag_z_after_m"] = round(bag_z_after, 4)
        pick_plan["bag_lift_delta_z_m"] = round(dz_lift, 4)
        pick_plan["physical_lift_success"] = bool(dz_lift > 0.12)
        print(f"  >>> Physical Lift Result: bag Z {bag_z_before:.3f}m -> {bag_z_after:.3f}m (delta={dz_lift:+.3f}m) | SUCCESS={pick_plan['physical_lift_success']}")
    else:
        print("  >>> IK solution not found for safe candidates.")

    # 테스트 종료 시 Isaac Sim 물리 콜백 정리 (GUI에서 Stop/Play를 눌러도 stale ArticulationView 에러 방지)
    exec_remote(
        "import builtins\n"
        "s = getattr(builtins, '_e2e_phys_sub', None)\n"
        "if s is not None:\n"
        "    try: s.unsubscribe()\n"
        "    except Exception: pass\n"
        "    builtins._e2e_phys_sub = None\n",
        host=args.host,
        port=args.port,
        timeout=10.0,
    )

    # 전체 로그 저장 (실행별 타임스탬프 폴더에 보관 -> 덮어쓰기 없음)
    log_path = run_dir / "e2e_yolo_drive_pick_log.json"
    full_report = {
        "config": {
            "run_id": run_id,
            "host": args.host,
            "port": args.port,
            "yolo_weights": YOLO_WEIGHTS.name,
            "amr_start_x_m": AMR_START_X_M,
            "bag_world_x_m": BAG_WORLD_X_M,
            "initial_goal_offset_m": INITIAL_GOAL_OFFSET_M,
            "pick_standoff_m": PICK_STANDOFF_M,
        },
        "steps": step_logs,
        "active_scan": scan_log,
        "stage4_pick": pick_plan,
    }
    log_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\n[5/5] Saved full E2E run -> {run_dir}")

    # 시각화 스크립트로 실행 폴더 내에 PNG 2종 자동 생성
    viz_script = REPO_ROOT / "src" / "part3_perception" / "plot_e2e_yolo_drive_pick.py"
    if viz_script.exists():
        subprocess.run([sys.executable, str(viz_script), "--run-dir", str(run_dir)], check=False)


if __name__ == "__main__":
    main()
