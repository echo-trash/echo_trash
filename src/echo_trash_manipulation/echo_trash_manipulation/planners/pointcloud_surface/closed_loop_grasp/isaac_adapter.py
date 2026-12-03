"""Isaac Sim 5.1 라이브 어댑터 (`interfaces.py` 구현체).

- `scripts/isaac_exec.py` 소켓 브리지(기본 포트 8226)를 통해 로컬/원격 Isaac Sim에 연결.
- `MaskProvider`: `ReplicatorMaskProvider` (GT 세그멘테이션 Mock) 및 `YoloMaskProvider` (YOLOv8-seg) 제공.
- `ObservationSource`: `IsaacObservationSource` (손목 D455 RGB/Depth/Mask + 동기화 `T_base_cam` + 관절 상태).
- `KinematicsBackend`: Isaac Sim USD 조인트 체인을 그대로 사용하는 `UsdChainKinematicsBackend` 생성 헬퍼.
- `ArmActuator`: `IsaacArmActuator` (ArticulationView 관절/그리퍼 제어 + PhysX `get_net_contact_forces`).
- `AmrBaseController`: `IsaacAmrBaseController` (`BaseAlignRequest` 미세 이동 실행).
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _d in (_SCRIPTS_DIR, Path(__file__).resolve().parents[1]):   # changro_integration/isaac_exec.py 도 찾음
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from isaac_exec import exec_remote  # noqa: E402

from .config import GraspSystemConfig
from .interfaces import (
    AmrBaseController,
    ArmActuator,
    KinematicsBackend,
    MaskProvider,
    ObservationSource,
)
from .kinematics import UsdChainKinematicsBackend, _axis_rot4, _rotvec_fast
from .replay_log import ObservationRecorder
from .types import (
    BaseAlignRequest,
    CameraIntrinsicsData,
    Observation,
    SensorFeedback,
)

# ---------------------------------------------------------------------------
# Isaac Sim 원격 부트스트랩 & 제어 스크립트 템플릿
# ---------------------------------------------------------------------------
_REMOTE_SETUP_SCENE_SCRIPT = r"""
import math, os
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Semantics, UsdGeom, UsdLux, UsdPhysics

REPO = __REPO_ROOT__
BAG_X, BAG_Y = __BAG_X__, __BAG_Y__
ARM_ROOT = __ARM_ROOT__
BAG_PRIM = __BAG_PRIM__

tl = omni.timeline.get_timeline_interface()
tl.stop()

ctx = omni.usd.get_context()
ctx.new_stage()
st = ctx.get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)

# 물리 씬 (60Hz)
ps = UsdPhysics.Scene.Define(st, "/World/PhysicsScene")
ps.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
ps.CreateGravityMagnitudeAttr().Set(9.81)
p_api = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
p_api.CreateTimeStepsPerSecondAttr().Set(60)

# 조명 + 바닥
light = UsdLux.DomeLight.Define(st, "/World/DomeLight")
light.CreateIntensityAttr(1000.0)

ground = UsdGeom.Cube.Define(st, "/World/GroundPlane")
ground.CreateSizeAttr(1.0)
gxf = UsdGeom.XformCommonAPI(ground.GetPrim())
gxf.SetTranslate(Gf.Vec3d(0.0, 0.0, -0.50))
gxf.SetScale(Gf.Vec3f(20.0, 20.0, 1.0))
UsdPhysics.CollisionAPI.Apply(ground.GetPrim())

# Arm AMR 레퍼런스 로드
arm_usd = os.path.join(REPO, "assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd")
assert os.path.exists(arm_usd), f"Arm USD not found: {arm_usd}"
arm_prim = st.DefinePrim(ARM_ROOT, "Xform")
arm_prim.GetReferences().AddReference(arm_usd)
axf = UsdGeom.Xformable(arm_prim)
axf.ClearXformOpOrder()
axf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
axf.AddRotateZOp().Set(0.0)

# 불필요한 중량 ROS 센서 및 조향 컨트롤러 비활성화 (파지 중 차체 튐/고꾸라짐 방지)
for _hn in ("FrontCamRenderProduct", "FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo",
            "LidarRenderProduct", "LidarScan", "LidarScanAssembler"):
    _hp = st.GetPrimAtPath(f"{ARM_ROOT}/ROS_Sensors/{_hn}")
    if _hp.IsValid():
        _hp.SetActive(False)
_swc = st.GetPrimAtPath(f"{ARM_ROOT}/steering_wheel_controller")
if _swc.IsValid():
    _swc.SetActive(False)

# 20L 쓰레기 봉투 단일 모델 레퍼런스 로드 (test_corridor_yolo_drive_pick.py 검증 방식)
bag_usd = os.path.join(REPO, "isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd")
assert os.path.exists(bag_usd), f"Bag USD not found: {bag_usd}"
bag_root = st.DefinePrim(BAG_PRIM, "Xform")
bag_body = st.DefinePrim(f"{BAG_PRIM}/TiedBagModel", "Xform")
bag_body.GetReferences().AddReference(bag_usd, "/World/CurvedGripper_TestBags/M1013_Row2/TiedBagModel")
UsdPhysics.RigidBodyAPI.Apply(bag_body)
UsdPhysics.MassAPI.Apply(bag_body).CreateMassAttr(2.5)
sem = Semantics.SemanticsAPI.Apply(bag_body, "Semantics")
sem.CreateSemanticTypeAttr().Set("class")
sem.CreateSemanticDataAttr().Set("trash_bag")

bc = UsdGeom.BBoxCache(0, ["default"])
r0 = bc.ComputeWorldBound(bag_body).ComputeAlignedRange()
s0 = [max(1e-4, r0.GetMax()[i] - r0.GetMin()[i]) for i in range(3)]
# PhysX Stop 시 비균일 스케일 RigidBody 리셋 크래시 방지를 위해 균일 스케일(uniform) 적용
u_scale = min(0.24 / s0[0], 0.24 / s0[1], 0.36 / s0[2])
bxf = UsdGeom.Xformable(bag_root)
bxf.ClearXformOpOrder()
b_t = bxf.AddTranslateOp()
bxf.AddScaleOp().Set(Gf.Vec3f(u_scale, u_scale, u_scale))
bc.Clear()
r1 = bc.ComputeWorldBound(bag_body).ComputeAlignedRange()
c1 = [0.5 * (r1.GetMin()[i] + r1.GetMax()[i]) for i in range(3)]
b_t.Set(Gf.Vec3d(float(BAG_X) - c1[0], float(BAG_Y) - c1[1], 0.01 - r1.GetMin()[2]))

try:
    from isaacsim.core.utils.viewports import set_camera_view
    set_camera_view(eye=[0.4, -1.9, 1.35], target=[0.45, 0.0, 0.35])
except Exception:
    pass

print("SETUP_SCENE_OK")
"""

_REMOTE_ATTACH_SCRIPT = r"""
import builtins, json, math, os, numpy as np
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, Semantics, Usd, UsdGeom, UsdPhysics

ARM_ROOT = __ARM_ROOT__
BAG_PRIM = __BAG_PRIM__
CAM_W, CAM_H = __CAM_W__, __CAM_H__

st = omni.usd.get_context().get_stage()
assert st is not None and st.GetPrimAtPath(ARM_ROOT).IsValid(), f"Arm prim not found: {ARM_ROOT}"

# 기존 폐루프 물리 콜백 정리
_prev = getattr(builtins, "_clg_phys_sub", None)
if _prev is not None:
    try:
        _prev.unsubscribe()
    except Exception:
        pass
    builtins._clg_phys_sub = None

ARM_PATH = f"{ARM_ROOT}/m0609_2fgp20"
WRIST_CAM = f"{ARM_PATH}/Tool_2FGP20/Housing/realsense_d455/RSD455/Camera_OmniVision_OV9782_Color"
ARMJ = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
CHAIN = [
    "Model/base_link", "Model/link_1", "Model/link_2", "Model/link_3",
    "Model/link_4", "Model/link_5", "Model/link_6", "Model/tool0", "Tool_2FGP20/Housing",
]

# 대상 봉투 및 하위 모든 Mesh에 semantic label 부여 (Replicator Mock 마스크용)
if BAG_PRIM and st.GetPrimAtPath(BAG_PRIM).IsValid():
    bp = st.GetPrimAtPath(BAG_PRIM)
    for sub in Usd.PrimRange(bp):
        if sub == bp or sub.IsA(UsdGeom.Mesh):
            sem = Semantics.SemanticsAPI.Apply(sub, "Semantics")
            sem.CreateSemanticTypeAttr().Set("class")
            sem.CreateSemanticDataAttr().Set("trash_bag")

# 손목 카메라 클리핑 및 Replicator 어노테이터 부착 (중복 생성 방지: 동일 카메라면 재사용)
cam_p = st.GetPrimAtPath(WRIST_CAM)
assert cam_p.IsValid(), f"Wrist camera not found: {WRIST_CAM}"
UsdGeom.Camera(cam_p).CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))

_prev_clg = getattr(builtins, "_clg", None)
if (
    isinstance(_prev_clg, dict)
    and _prev_clg.get("wrist_cam") == WRIST_CAM
    and _prev_clg.get("rp_w") is not None
    and _prev_clg.get("rgb_w") is not None
    and _prev_clg.get("dep_w") is not None
):
    rp_w = _prev_clg["rp_w"]
    rgb_w = _prev_clg["rgb_w"]
    dep_w = _prev_clg["dep_w"]
else:
    rp_w = rep.create.render_product(WRIST_CAM, (CAM_W, CAM_H))
    rgb_w = rep.AnnotatorRegistry.get_annotator("rgb")
    dep_w = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    rgb_w.attach([rp_w.path])
    dep_w.attach([rp_w.path])

# USD 기구학 체인 추출 (호스트 UsdChainKinematicsBackend로 직렬화 전송)
def _gf2np(M):
    return np.array(M, dtype=float).T

def _H(pos, q):
    M = np.eye(4, dtype=float)
    M[:3, :3] = _gf2np(Gf.Matrix4d().SetRotate(Gf.Quatd(q)))[:3, :3]
    M[:3, 3] = np.array(pos, dtype=float)
    return M

joints = {}
for p in Usd.PrimRange(st.GetPrimAtPath(ARM_PATH)):
    if p.IsA(UsdPhysics.Joint):
        j = UsdPhysics.Joint(p)
        b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
        b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        if b1:
            joints[b1[0]] = (p, b0[0] if b0 else None)

chain_meta = []
for a, b in zip(CHAIN[:-1], CHAIN[1:]):
    p, b0 = joints[f"{ARM_PATH}/{b}"]
    j = UsdPhysics.Joint(p)
    J0 = _H(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
    J1i = np.linalg.inv(_H(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()))
    if p.IsA(UsdPhysics.RevoluteJoint):
        rj = UsdPhysics.RevoluteJoint(p)
        chain_meta.append({
            "J0": J0.tolist(),
            "J1i": J1i.tolist(),
            "axis": str(rj.GetAxisAttr().Get()),
            "lo_rad": float(np.radians(rj.GetLowerLimitAttr().Get())),
            "hi_rad": float(np.radians(rj.GetUpperLimitAttr().Get())),
        })
    else:
        chain_meta.append({"J0": J0.tolist(), "J1i": J1i.tolist(), "axis": None, "lo_rad": 0.0, "hi_rad": 0.0})

tl = omni.timeline.get_timeline_interface()
if not tl.is_playing():
    tl.play()

CLG = {
    "ready": False,
    "sim_t": 0.0,
    "arm_root": ARM_ROOT,
    "arm_path": ARM_PATH,
    "wrist_cam": WRIST_CAM,
    "cam_w": CAM_W,
    "cam_h": CAM_H,
    "rp_w": rp_w,
    "rgb_w": rgb_w,
    "dep_w": dep_w,
    "q_target": None,
    "q_cmd": None,
    "grip_slide_target": 0.0,
    "arm_vmax": 0.90,
    "v": None,
    "ai": None,
    "si": None,
    "links": None,
    "contact_views": None,
    "contact_N": 0.0,
    "housing_N": 0.0,
    "T_base_arm0": None,
    "bag_prim": BAG_PRIM,
}
builtins._clg = CLG

import omni.physx
def _on_step(dt):
    if not omni.timeline.get_timeline_interface().is_playing():
        return
    CLG["sim_t"] += float(dt)
    if not CLG["ready"]:
        try:
            sv = SimulationManager.get_physics_sim_view()
            v = sv.create_articulation_view(f"{ARM_ROOT}/base_link")
            dofs = list(v.shared_metatype.dof_names)
            links = list(v.shared_metatype.link_names)
            ai = [dofs.index(j) for j in ARMJ]
            si = [dofs.index("FingerNegativeSlide"), dofs.index("FingerPositiveSlide")]
            q0 = v.get_dof_positions().reshape(-1)[ai].astype(float)
            CLG["v"], CLG["ai"], CLG["si"], CLG["links"] = v, ai, si, links
            # 차체 브레이크: 바퀴·조향 관절을 연결 시점 각도에 위치 고정 (원본 바퀴 Drive 는 stiffness 0 이라
            #  팔 반동에 차체가 굴러감 → 스캔 중 27 cm 밀려 점군·파지 위치가 어긋났음). 실행 중 텐서 API 로만 바꿈
            hold = [n for n in ("fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel",
                                "fl_steering_joint", "fr_steering_joint", "rl_steering_joint", "rr_steering_joint") if n in dofs]
            hi_ = [dofs.index(n) for n in hold]
            CLG["hold_idx"] = hi_
            CLG["hold_q"] = v.get_dof_positions().reshape(-1)[hi_].astype(np.float32).copy()
            _k = v.get_dof_stiffnesses().copy(); _d = v.get_dof_dampings().copy()
            CLG["hold_k0"], CLG["hold_d0"] = _k[0, hi_].copy(), _d[0, hi_].copy()   # 원래 값 (통합 주행 전 브레이크 해제용)
            _k[0, hi_] = 1.0e7; _d[0, hi_] = 1.0e5
            v.set_dof_stiffnesses(_k, np.array([0], dtype=np.int32)); v.set_dof_dampings(_d, np.array([0], dtype=np.int32))
            # 전방 +X(0.75m) 바닥 봉투를 손목 D455가 정면으로 내려다보는 관측 자세
            _lq = getattr(builtins, "_clg_look_q", None)
            CLG["q_target"] = np.array(_lq, dtype=float) if _lq is not None else np.radians([0.0, -20.0, 105.0, 0.0, 60.0, -180.0])
            CLG["q_cmd"] = q0.copy()
            # Filter-free 접촉력 뷰 (손가락 + Housing 모두 감시해 바닥/쓰레기 박치기 방지)
            cv_neg = sv.create_rigid_contact_view(f"{ARM_PATH}/Tool_2FGP20/FingerNegative", [])
            cv_pos = sv.create_rigid_contact_view(f"{ARM_PATH}/Tool_2FGP20/FingerPositive", [])
            cv_hsg = sv.create_rigid_contact_view(f"{ARM_PATH}/Tool_2FGP20/Housing", [])
            CLG["contact_views"] = (cv_neg, cv_pos, cv_hsg)
            # T_base_arm0 계산
            xc = UsdGeom.XformCache()
            Twb = _gf2np(xc.GetLocalToWorldTransform(st.GetPrimAtPath(f"{ARM_ROOT}/base_link")))
            Twa = _gf2np(xc.GetLocalToWorldTransform(st.GetPrimAtPath(f"{ARM_PATH}/Model/base_link")))
            CLG["T_base_arm0"] = (np.linalg.inv(Twb) @ Twa).tolist()
            CLG["ready"] = True
        except Exception:
            return
    v = CLG["v"]
    if v is None:
        return
    # 속도 제한 보간 추종 (전체 DOF 배열, 바퀴 속도 타겟 0으로 차체 고정)
    dq = CLG["q_target"] - CLG["q_cmd"]
    max_step = CLG["arm_vmax"] * float(dt)
    CLG["q_cmd"] = CLG["q_cmd"] + np.clip(dq, -max_step, max_step)
    sl = float(CLG["grip_slide_target"])
    pos_tgt = v.get_dof_positions().reshape(-1).astype(np.float32).copy()
    vel_tgt = np.zeros_like(pos_tgt)
    for k, idx in enumerate(CLG["ai"]):
        pos_tgt[idx] = float(CLG["q_cmd"][k])
    if CLG.get("hold_idx"):
        pos_tgt[CLG["hold_idx"]] = CLG["hold_q"]   # 바퀴·조향 각도 고정 (차체 브레이크)
    pos_tgt[CLG["si"][0]] = sl
    pos_tgt[CLG["si"][1]] = -sl
    idx_arr = np.array([0], dtype=np.int32)
    v.set_dof_position_targets(pos_tgt.reshape(1, -1), idx_arr)
    v.set_dof_velocity_targets(vel_tgt.reshape(1, -1), idx_arr)

    # 접촉력 갱신 (손가락 평균 + Housing)
    if CLG["contact_views"] is not None and dt > 1e-6:
        # 손가락·하우징을 따로 읽음: Housing 에는 PhysxContactReportAPI 가 없어 뷰가 무효 → 예전처럼 한 try 로 묶으면
        #  하우징 예외 때문에 손가락 값(contact_N)까지 대입되지 않아 항상 0 N → 쥐고도 VERIFY 에서 '미끄러짐' 오판
        try:
            f0 = np.linalg.norm(CLG["contact_views"][0].get_net_contact_forces(dt))
            f1 = np.linalg.norm(CLG["contact_views"][1].get_net_contact_forces(dt))
            CLG["contact_N"] = float(0.5 * (f0 + f1))
        except Exception:
            pass
        try:
            CLG["housing_N"] = float(np.linalg.norm(CLG["contact_views"][2].get_net_contact_forces(dt)))
        except Exception:
            pass   # 하우징 접촉 보고 미설정 시 0 유지 (하우징 충돌 감시는 비활성)

builtins._clg_phys_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_on_step)

# Timeline STOP 시 PhysX 뷰 핸들만 안전 해제 (RenderProduct.destroy는 Vulkan 렌더러 크래시 유발하므로 호출 금지!)
_prev_tl_sub = getattr(builtins, "_clg_tl_sub", None)
if _prev_tl_sub is not None:
    try:
        _prev_tl_sub.unsubscribe()
    except Exception:
        pass

def _on_timeline_event(e):
    if e.type == int(omni.timeline.TimelineEventType.STOP):
        CLG["ready"] = False
        CLG["v"] = None
        CLG["contact_views"] = None
        sub = getattr(builtins, "_clg_phys_sub", None)
        if sub is not None:
            try:
                sub.unsubscribe()
            except Exception:
                pass
            builtins._clg_phys_sub = None

builtins._clg_tl_sub = tl.get_timeline_event_stream().create_subscription_to_pop(_on_timeline_event)
print(json.dumps({"attached": True, "chain_meta": chain_meta}))
"""


class ReplicatorMaskProvider(MaskProvider):
    """Isaac Sim Replicator GT 세그멘테이션 마스크 Mock 제공자 (seg 학습 완료 전 기본값)."""

    def __init__(self, target_label: str = "trash_bag") -> None:
        self.target_label = target_label
        self._last_sem_mask: Optional[np.ndarray] = None

    def set_replicator_mask(self, mask: np.ndarray) -> None:
        self._last_sem_mask = np.asarray(mask, dtype=bool)

    def predict_mask(self, rgb: Optional[np.ndarray], depth_m: np.ndarray) -> np.ndarray:
        if self._last_sem_mask is not None and self._last_sem_mask.shape == depth_m.shape:
            return self._last_sem_mask
        return np.zeros(depth_m.shape, dtype=bool)


class YoloMaskProvider(MaskProvider):
    """학습된 YOLOv8-seg 가중치로 쓰레기 봉투 마스크를 추론하는 실전 MaskProvider."""

    def __init__(self, weights_path: Path, conf_thresh: float = 0.30, class_id: int = 0) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights_path))
        self.conf_thresh = conf_thresh
        self.class_id = class_id

    def predict_mask(self, rgb: Optional[np.ndarray], depth_m: np.ndarray) -> np.ndarray:
        h, w = depth_m.shape
        if rgb is None:
            return np.zeros((h, w), dtype=bool)
        res = self.model.predict(rgb, conf=self.conf_thresh, verbose=False)
        if not res or res[0].masks is None:
            return np.zeros((h, w), dtype=bool)
        r0 = res[0]
        best_area = 0
        best_mask = np.zeros((h, w), dtype=bool)
        for i, cls in enumerate(r0.boxes.cls.cpu().numpy().astype(int)):
            if int(cls) != self.class_id:
                continue
            m = r0.masks.data[i].cpu().numpy() > 0.5
            if m.shape != (h, w):
                import cv2

                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            area = int(np.sum(m))
            if area > best_area:
                best_area = area
                best_mask = m
        return best_mask


class IsaacRemoteSession:
    """Isaac Sim 원격 소켓(8226) 세션 및 USD 기구학 메타데이터 관리."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8226, timeout: float = 30.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.chain_meta: List[Dict[str, Any]] = []
        self.T_base_arm0: np.ndarray = np.eye(4, dtype=float)

    def run_code(self, code: str) -> str:
        res = exec_remote(code, host=self.host, port=self.port, timeout=self.timeout)
        if res.get("status") != "ok":
            raise RuntimeError(f"Isaac remote error: {res.get('exception') or res}\n{res.get('traceback', '')}")
        return str(res.get("output", "")).strip()

    def setup_default_scene(
        self,
        bag_xy: Tuple[float, float] = (0.75, 0.0),
        arm_root: str = "/World/arm_amr",
        bag_prim: str = "/World/trash_bag",
        remote_repo_root: Optional[str] = None,
    ) -> None:
        """빈 Isaac Sim에 바닥 + Arm AMR + 20L 봉투 씬을 원클릭으로 자동 구성."""
        repo = remote_repo_root if remote_repo_root else str(_REPO_ROOT)
        code = (
            _REMOTE_SETUP_SCENE_SCRIPT.replace("__REPO_ROOT__", json.dumps(repo))
            .replace("__BAG_X__", str(float(bag_xy[0])))
            .replace("__BAG_Y__", str(float(bag_xy[1])))
            .replace("__ARM_ROOT__", json.dumps(arm_root))
            .replace("__BAG_PRIM__", json.dumps(bag_prim))
        )
        out = self.run_code(code)
        if "SETUP_SCENE_OK" not in out:
            raise RuntimeError(f"Scene setup failed: {out}")
        time.sleep(1.0)

    def attach(
        self,
        arm_root: str = "/World/arm_amr",
        bag_prim: str = "/World/trash_bag",
        cam_w: int = 320,
        cam_h: int = 240,
    ) -> KinematicsBackend:
        """현재 열린 Isaac Sim 씬에 Replicator/Articulation/ContactView 부착 후 KinematicsBackend 반환."""
        code = (
            _REMOTE_ATTACH_SCRIPT.replace("__ARM_ROOT__", json.dumps(arm_root))
            .replace("__BAG_PRIM__", json.dumps(bag_prim))
            .replace("__CAM_W__", str(cam_w))
            .replace("__CAM_H__", str(cam_h))
        )
        out = self.run_code(code)
        meta = json.loads(out.splitlines()[-1])
        self.chain_meta = meta["chain_meta"]

        # 물리 1~2스텝 대기 후 T_base_arm0 수신
        for _ in range(25):
            raw = self.run_code("import builtins, json; c=builtins._clg; print(json.dumps({'ready': c['ready'], 'T': c['T_base_arm0']}))")
            d = json.loads(raw.splitlines()[-1])
            if d["ready"] and d["T"] is not None:
                self.T_base_arm0 = np.array(d["T"], dtype=float)
                break
            time.sleep(0.15)
        else:
            raise TimeoutError("Isaac Sim ArticulationView did not become ready (is Timeline playing?)")

        # 초기 관측 자세(Q_WATCH) 도달 대기 (최대 5초)
        for _ in range(50):
            raw_q = self.run_code(
                "import builtins, json, numpy as np; c=builtins._clg; "
                "q=c['v'].get_dof_positions().reshape(-1)[c['ai']].astype(float); "
                "print(json.dumps({'err': float(np.max(np.abs(q - c['q_target'])))}))"
            )
            if json.loads(raw_q.splitlines()[-1])["err"] < 0.08:
                break
            time.sleep(0.1)
        time.sleep(0.3)
        return self.build_kinematics_backend()

    def build_kinematics_backend(self) -> KinematicsBackend:
        """원격 USD에서 추출한 chain_meta로 호스트 측 고속 순수 NumPy UsdChainKinematicsBackend 생성."""
        links_seq = [
            (
                np.array(item["J0"], dtype=float),
                np.array(item["J1i"], dtype=float),
                item["axis"],
                float(item["lo_rad"]),
                float(item["hi_rad"]),
            )
            for item in self.chain_meta
        ]
        lo = np.array([x[3] for x in links_seq if x[2] is not None], dtype=float)
        hi = np.array([x[4] for x in links_seq if x[2] is not None], dtype=float)
        ax_idx = {"X": 0, "Y": 1, "Z": 2}

        def fk_fn(T_base: np.ndarray, q: np.ndarray) -> List[np.ndarray]:
            T = T_base.copy()
            out = [T.copy()]
            ji = 0
            for J0, J1i, ax, _, _ in links_seq:
                if ax is not None:
                    T = T @ J0 @ _axis_rot4(ax, float(q[ji])) @ J1i
                    ji += 1
                else:
                    T = T @ J0 @ J1i
                out.append(T.copy())
            return out

        def ik_fn(T_base: np.ndarray, T_goal: np.ndarray, q0: np.ndarray, iters: int = 70):
            q = np.clip(q0.astype(float).copy(), lo, hi)
            p_goal, R_goal = T_goal[:3, 3], T_goal[:3, :3]
            eye6 = 1e-3 * np.eye(6, dtype=float)
            for _ in range(iters):
                T = T_base.copy()
                j_pos, j_ax = [], []
                ji = 0
                for J0, J1i, ax, _, _ in links_seq:
                    if ax is not None:
                        Tj = T @ J0
                        j_pos.append(Tj[:3, 3])
                        j_ax.append(Tj[:3, ax_idx[ax]])
                        T = Tj @ _axis_rot4(ax, float(q[ji])) @ J1i
                        ji += 1
                    else:
                        T = T @ J0 @ J1i
                p_ee = T[:3, 3]
                ep = p_goal - p_ee
                ew = 0.3 * _rotvec_fast(R_goal @ T[:3, :3].T)
                if float(np.dot(ep, ep)) < 4e-6 and float(np.dot(ew, ew)) < 3.6e-5:
                    return q, True, np.concatenate([ep, ew])
                Jm = np.empty((6, 6), dtype=float)
                for k in range(6):
                    Jm[:3, k] = np.cross(j_ax[k], p_ee - j_pos[k])
                    Jm[3:, k] = 0.3 * j_ax[k]
                q = np.clip(q + Jm.T @ np.linalg.solve(Jm @ Jm.T + eye6, np.concatenate([ep, ew])), lo, hi)
            T_end = fk_fn(T_base, q)[-1]
            return q, False, np.concatenate([p_goal - T_end[:3, 3], 0.3 * _rotvec_fast(R_goal @ T_end[:3, :3].T)])

        return UsdChainKinematicsBackend(self.T_base_arm0, lo, hi, fk_fn, ik_fn)


class IsaacObservationSource(ObservationSource):
    """원격 Isaac Sim 손목 카메라에서 동기화된 Observation을 캡처 (선택적 로그 자동 기록)."""

    def __init__(
        self,
        session: IsaacRemoteSession,
        mask_provider: MaskProvider,
        recorder: Optional[ObservationRecorder] = None,
        cfg: Optional[GraspSystemConfig] = None,
        obstacle_prims: Sequence[str] = (),
    ) -> None:
        self.session = session
        self.mask_provider = mask_provider
        self.recorder = recorder
        self.cfg = cfg
        self.obstacle_prims = list(obstacle_prims)

    def get_observation(self) -> Optional[Observation]:
        code = "OBSTACLE_PRIMS = " + json.dumps(self.obstacle_prims) + "\n" + r"""
import base64, builtins, io, json, numpy as np
import omni.usd
from pxr import UsdGeom

c = builtins._clg
st = omni.usd.get_context().get_stage()
rgb = c["rgb_w"].get_data()
dep = c["dep_w"].get_data()

if rgb is None or dep is None or rgb.size == 0 or dep.size == 0:
    print(json.dumps({"ok": False}))
else:
    rgb_u8 = np.asarray(rgb)[..., :3].astype(np.uint8)
    dep_f32 = np.asarray(dep).astype(np.float32)
    h, w = dep_f32.shape[:2]

    # 카메라 내부 파라미터 & 동기화 TF (USD -> camera_optical_frame: +X right, +Y down, +Z forward)
    xc = UsdGeom.XformCache()
    Twb = np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath(f"{c['arm_root']}/base_link")), dtype=float).T
    Twc_usd = np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath(c["wrist_cam"])), dtype=float).T
    R_usd_to_opt = np.diag([1.0, -1.0, -1.0, 1.0])
    T_base_cam = np.linalg.inv(Twb) @ Twc_usd @ R_usd_to_opt

    cam = UsdGeom.Camera(st.GetPrimAtPath(c["wrist_cam"]))
    fl = float(cam.GetFocalLengthAttr().Get() or 1.93)
    hap = float(cam.GetHorizontalApertureAttr().Get() or 3.896)
    vap = float(cam.GetVerticalApertureAttr().Get() or (hap * h / w))
    fx = w * fl / hap
    # Isaac 렌더는 정사각 픽셀: 수평 조리개 기준 fx 를 세로에도 그대로 씀 (vap 로 따로 계산하면 렌즈 비율 1.59 ≠ 해상도 비율 1.33 이라 3D 가 틀어짐: 벽 -2.4 cm, 바닥 +1.5 cm)
    fy = fx
    cx, cy = w * 0.5, h * 0.5

    # semantic_segmentation 어노테이터 없이 Depth 기반 Mock 마스크 생성 (바닥 위 & 차체 밖 물체)
    us, vs = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    valid_d = np.isfinite(dep_f32) & (dep_f32 > 0.15) & (dep_f32 < 3.0)
    z_c = np.where(valid_d, dep_f32, 0.0)
    x_c = (us - cx) * z_c / fx
    y_c = (vs - cy) * z_c / fy
    pts_c = np.stack([x_c, y_c, z_c], axis=-1)
    pts_b = pts_c @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]
    in_chassis = (
        (pts_b[..., 0] >= -0.45) & (pts_b[..., 0] <= 0.44)
        & (pts_b[..., 1] >= -0.32) & (pts_b[..., 1] <= 0.32)
        & (pts_b[..., 2] <= 0.70)
    )
    sem_mask = valid_d & (pts_b[..., 2] > 0.03) & (pts_b[..., 2] < 0.65) & (~in_chassis) & (pts_b[..., 0] > 0.35) & (pts_b[..., 0] < 1.8) & (np.abs(pts_b[..., 1]) < 0.9)

    # 장애물 prim(벽 등) → base_link 기준 AABB (8 꼭짓점 변환 후 축 정렬)
    Tbw = np.linalg.inv(Twb)
    bbc = UsdGeom.BBoxCache(0, ["default"])
    obstacles = []
    for _op in OBSTACLE_PRIMS:
        _pp = st.GetPrimAtPath(_op)
        if not _pp.IsValid():
            continue
        _r = bbc.ComputeWorldBound(_pp).ComputeAlignedRange()
        _lo, _hi = np.array(_r.GetMin(), dtype=float), np.array(_r.GetMax(), dtype=float)
        _cn = np.array([[x, y, z, 1.0] for x in (_lo[0], _hi[0]) for y in (_lo[1], _hi[1]) for z in (_lo[2], _hi[2])]) @ Tbw.T
        _blo, _bhi = _cn[:, :3].min(axis=0), _cn[:, :3].max(axis=0)
        obstacles.append([_blo.tolist(), _bhi.tolist()])
        # 장애물 안(+1 cm) 점은 마스크에서 제외
        _in = np.all((pts_b >= _blo - 0.01) & (pts_b <= _bhi + 0.01), axis=-1)
        sem_mask &= ~_in

    # Mock 마스크를 대상 봉투 주변(월드 AABB +3 cm)으로 제한 → 벽·다른 물체가 봉투로 잡히지 않게
    _bp = st.GetPrimAtPath(c.get("bag_prim") or "")
    if _bp.IsValid():
        _r = bbc.ComputeWorldBound(_bp).ComputeAlignedRange()
        _lo = np.array(_r.GetMin(), dtype=float) - 0.03
        _hi = np.array(_r.GetMax(), dtype=float) + 0.03
        pts_w = pts_b @ Twb[:3, :3].T + Twb[:3, 3]
        sem_mask &= np.all((pts_w >= _lo) & (pts_w <= _hi), axis=-1)

    q_now = c["v"].get_dof_positions().reshape(-1)[c["ai"]].astype(float)
    buf = io.BytesIO()
    np.savez_compressed(buf, rgb=rgb_u8, depth=dep_f32, sem_mask=sem_mask)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    print(json.dumps({
        "ok": True,
        "sim_t": float(c["sim_t"]),
        "T_base_cam": T_base_cam.tolist(),
        "T_world_base": Twb.tolist(),
        "q_now": q_now.tolist(),
        "intr": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "w": w, "h": h},
        "obstacles": obstacles,
        "npz_b64": b64,
    }))
"""
        raw = self.session.run_code(code)
        d = json.loads(raw.splitlines()[-1])
        if not d.get("ok"):
            return None

        npz = np.load(io.BytesIO(base64.b64decode(d["npz_b64"])))
        rgb = npz["rgb"]
        depth = npz["depth"].astype(np.float64)
        sem_mask = npz["sem_mask"].astype(bool)

        if self.cfg is not None and self.obstacle_prims:
            # 장애물 AABB 를 base_link 기준으로 매 관측 갱신 (AMR 이 움직여도 최신 상대 위치)
            self.cfg.world.obstacle_aabbs = [(tuple(lo), tuple(hi)) for lo, hi in d.get("obstacles", [])]
        if isinstance(self.mask_provider, ReplicatorMaskProvider):
            self.mask_provider.set_replicator_mask(sem_mask)
        mask = self.mask_provider.predict_mask(rgb, depth)

        intr_d = d["intr"]
        intr = CameraIntrinsicsData(
            fx=float(intr_d["fx"]),
            fy=float(intr_d["fy"]),
            cx=float(intr_d["cx"]),
            cy=float(intr_d["cy"]),
            width=int(intr_d["w"]),
            height=int(intr_d["h"]),
        )
        valid_ratio = float(np.mean(np.isfinite(depth[mask]))) if np.any(mask) else 0.0
        obs = Observation(
            timestamp_s=float(d["sim_t"]),
            depth_m=depth,
            mask=mask,
            intrinsics=intr,
            T_base_cam=np.array(d["T_base_cam"], dtype=float),
            joint_positions=np.array(d["q_now"], dtype=float),
            rgb=rgb,
            tf_timestamp_s=float(d["sim_t"]),
            T_world_base=np.array(d["T_world_base"], dtype=float),
            valid_pixel_ratio=valid_ratio,
        )
        if self.recorder is not None:
            self.recorder.record(obs)
        return obs


class IsaacArmActuator(ArmActuator):
    """원격 Isaac Sim M0609 + 2FGP20 관절/그리퍼 제어 및 PhysX 접촉력 피드백."""

    def __init__(self, session: IsaacRemoteSession, cfg: GraspSystemConfig) -> None:
        self.session = session
        self.cfg = cfg
        self._holding = False   # 물체를 쥐고 있는 중 (손가락 접촉력은 정상 → 충돌 감시에서 제외)

    def get_joint_positions(self) -> np.ndarray:
        raw = self.session.run_code(
            "import builtins, json; c=builtins._clg; print(json.dumps(c['v'].get_dof_positions().reshape(-1)[c['ai']].astype(float).tolist()))"
        )
        return np.array(json.loads(raw.splitlines()[-1]), dtype=float)

    def _check_unexpected_contact(self, housing_limit_n: float = 15.0, finger_limit_n: float = 25.0) -> bool:
        """이동 중 바닥/차체/쓰레기 강충돌 감지 시 즉시 정지(q_target=q_now) 후 True 반환."""
        raw = self.session.run_code(
            "import builtins, json; c=builtins._clg; "
            "print(json.dumps({'f': float(c.get('contact_N', 0.0)), 'h': float(c.get('housing_N', 0.0))}))"
        )
        d = json.loads(raw.splitlines()[-1])
        # 쥐고 있을 때 손가락 힘(수백 N)은 파지력이지 충돌이 아님 → 하우징만 감시 (예전엔 손가락 힘이 항상 0 N 으로 읽혀 안 걸렸음)
        finger_hit = (not self._holding) and d["f"] > finger_limit_n
        if d["h"] > housing_limit_n or finger_hit:
            # 즉시 현재 위치로 목표를 고정해 차체 들림/바닥 박치기 차단
            self.session.run_code(
                "import builtins; c=builtins._clg; "
                "q=c['v'].get_dof_positions().reshape(-1)[c['ai']].astype(float); "
                "c['q_target']=q.copy(); c['q_cmd']=q.copy()"
            )
            return True
        return False

    def move_joints(self, q_target: np.ndarray, speed_scale: float = 1.0) -> bool:
        q_list = [float(x) for x in q_target]
        vmax = max(0.15, 0.90 * float(speed_scale))
        self.session.run_code(
            f"import builtins, numpy as np; c=builtins._clg; c['arm_vmax']={vmax}; c['q_target']=np.array({q_list}, dtype=float)"
        )
        # 목표 도달 대기 + 매 0.1s 접촉력 감시
        for _ in range(50):
            if self._check_unexpected_contact():
                return False
            q_cur = self.get_joint_positions()
            if float(np.max(np.abs(q_cur - q_target))) < 0.03:
                return True
            time.sleep(0.10)
        return True

    def step_toward_joints(
        self,
        q_target: np.ndarray,
        speed_scale: float = 1.0,
        dt_s: float = 0.25,
    ) -> Tuple[bool, bool]:
        """비블로킹 서보 스텝: q_target만 즉시 갱신하고 dt_s 동안 이동 + 접촉력 감시 후 도달 여부 반환."""
        q_list = [float(x) for x in q_target]
        vmax = max(0.15, 0.90 * float(speed_scale))
        self.session.run_code(
            f"import builtins, numpy as np; c=builtins._clg; c['arm_vmax']={vmax}; c['q_target']=np.array({q_list}, dtype=float)"
        )
        time.sleep(max(0.05, float(dt_s)))
        if self._check_unexpected_contact():
            return False, False
        q_cur = self.get_joint_positions()
        reached = float(np.max(np.abs(q_cur - q_target))) < 0.04
        return True, reached

    def move_joint_path(self, q_path: List[np.ndarray], speed_scale: float = 1.0) -> bool:
        for q in q_path:
            if not self.move_joints(q, speed_scale=speed_scale):
                return False
        return True

    def set_gripper_width(self, width_m: float, compliant: bool = False) -> SensorFeedback:
        gcfg = self.cfg.gripper
        if width_m <= 1e-4:
            slide = gcfg.max_finger_slide_m
        else:
            slide = float(np.clip(0.5 * (gcfg.raw_max_open_m - width_m), 0.0, gcfg.max_finger_slide_m))
        self.session.run_code(f"import builtins; builtins._clg['grip_slide_target']={slide}")
        # 사전 개구보다 좁게 닫는 명령 = 쥐기 시작, 넓게 여는 명령 = 놓기
        self._holding = width_m < 0.5 * (gcfg.raw_max_open_m + gcfg.close_width_empty_m) or compliant
        time.sleep(0.8 if compliant else 0.4)
        return self.read_sensor_feedback()

    def read_sensor_feedback(self) -> SensorFeedback:
        gcfg = self.cfg.gripper
        raw = self.session.run_code(
            "import builtins, json; c=builtins._clg; p=c['v'].get_dof_positions().reshape(-1); "
            "print(json.dumps({'s0': float(p[c['si'][0]]), 's1': float(p[c['si'][1]]), 'f': float(c['contact_N'])}))"
        )
        d = json.loads(raw.splitlines()[-1])
        avg_slide = 0.5 * (abs(d["s0"]) + abs(d["s1"]))
        width_m = max(0.0, gcfg.raw_max_open_m - 2.0 * avg_slide)
        return SensorFeedback(gripper_width_m=width_m, contact_force_n=float(d["f"]))


class IsaacAmrBaseController(AmrBaseController):
    """원격 Isaac Sim AMR 베이스 미세 재배치(BASE_ALIGN) 컨트롤러."""

    def __init__(self, session: IsaacRemoteSession) -> None:
        self.session = session

    def align_base(self, request: BaseAlignRequest) -> bool:
        dx, dy = request.delta_base_xy
        dyaw = request.delta_yaw_rad
        code = f"""
import builtins, math, numpy as np, omni.usd
from pxr import Gf, UsdGeom

c = builtins._clg
st = omni.usd.get_context().get_stage()
prim = st.GetPrimAtPath(c["arm_root"])
xf = UsdGeom.Xformable(prim)
xc = UsdGeom.XformCache()
Twb = np.array(xc.GetLocalToWorldTransform(prim), dtype=float).T
delta = np.array([{dx}, {dy}, 0.0], dtype=float)
new_pos = Twb[:3, 3] + Twb[:3, :3] @ delta
cur_yaw = math.atan2(Twb[1, 0], Twb[0, 0])
new_yaw_deg = math.degrees(cur_yaw + {dyaw})

for op in xf.GetOrderedXformOps():
    if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
        op.Set(Gf.Vec3d(float(new_pos[0]), float(new_pos[1]), float(new_pos[2])))
    elif op.GetOpType() == UsdGeom.XformOp.TypeRotateZ:
        op.Set(float(new_yaw_deg))
print("BASE_ALIGN_OK")
"""
        out = self.session.run_code(code)
        time.sleep(0.5)
        return "BASE_ALIGN_OK" in out
