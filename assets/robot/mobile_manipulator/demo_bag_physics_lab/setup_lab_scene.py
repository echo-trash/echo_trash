"""
물리 튜닝 전용 초경량 격리 씬 로더 (복도/Tray AMR 없음)
- 빈 바닥(GroundPlane) + 조명 + Arm AMR(m0609c) 1대 + 우측 미니 바구니(MiniBasket) 1개만 배치
- Play 전에 Arm AMR의 미사용 ROS/Replicator 그래프를 꺼서 60 FPS 확보
- Tier 3(FEM Deformable) 선택 시 자동으로 GPU PhysX 활성화
"""

import builtins
import os
from pathlib import Path

import carb
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade


def _repo_root() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    candidates = []
    f = globals().get("__file__")
    if f:
        p = Path(f).resolve()
        candidates.extend([p] + list(p.parents))
    candidates.extend([Path.cwd()] + list(Path.cwd().parents))
    candidates.extend([Path.home() / "workspace" / "echo_trash", Path.home() / "echo_trash"])
    for cand in candidates:
        if (cand / "AGENTS.md").is_file() and (cand / "assets" / "robot").is_dir():
            return cand
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")


ROOT = _repo_root()
LAB_DIR = ROOT / "assets/robot/mobile_manipulator/demo_bag_physics_lab"

# 미니 바구니 배치 규격 (바닥 직결, Arm AMR 우측 y = -0.70m, 바닥 z = 0.02m, 테두리 z = 0.26m)
BASKET_CENTER_XY = (0.0, -0.70)
BASKET_INNER_SIZE = (0.48, 0.48)
BASKET_FLOOR_Z = 0.02
BASKET_WALL_H = 0.24
BASKET_RIM_Z = BASKET_FLOOR_Z + BASKET_WALL_H  # 0.26 m


def _make_mat(stage: Usd.Stage, path: str, rgb: tuple, rough: float = 0.65):
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, f"{path}/Shader")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def _make_box(stage: Usd.Stage, path: str, pos: tuple, size: tuple, vis_mat, phys_mat=None, collide: bool = True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(vis_mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if phys_mat is not None:
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
                phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
            )
    return cube


def setup_lab_scene(use_gpu_dynamics: bool = False):
    carb.settings.get_settings().set("/app/omni.graph.scriptnode/opt_in", True)
    tl = omni.timeline.get_timeline_interface()
    tl.stop()

    # 기존 물리 콜백 정리
    for k in ("_pick_sub", "_lab_pick_sub", "_avoid_sub", "_fold_sub", "_drive_sub", "_m1013_sub"):
        s = getattr(builtins, k, None)
        if s is not None:
            try:
                s.unsubscribe()
            except Exception:
                pass
            setattr(builtins, k, None)

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    UsdGeom.Xform.Define(stage, "/World")

    # 1) 물리 씬 설정 (60Hz 고정; Tier 3 연체일 때만 GPU PhysX 활성화)
    scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.81)
    ps_api = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    ps_api.CreateTimeStepsPerSecondAttr(60)
    ps_api.CreateEnableGPUDynamicsAttr(bool(use_gpu_dynamics))
    ps_api.CreateBroadphaseTypeAttr("GPU" if use_gpu_dynamics else "MBP")
    ps_api.CreateEnableCCDAttr(False)
    ps_api.CreateEnableStabilizationAttr(True)

    # 2) 조명
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(900.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
    sun.CreateIntensityAttr(1800.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(45.0, 20.0, -35.0))

    # 3) 재질 및 바닥/미니 바구니 물리 재질
    UsdGeom.Scope.Define(stage, "/World/LabLooks")
    floor_vis = _make_mat(stage, "/World/LabLooks/FloorMat", (0.16, 0.24, 0.34), rough=0.75)
    basket_vis = _make_mat(stage, "/World/LabLooks/BasketMat", (0.28, 0.30, 0.34), rough=0.55)
    rim_vis = _make_mat(stage, "/World/LabLooks/RimHighlightMat", (0.85, 0.56, 0.14), rough=0.45)

    floor_pm_prim = UsdShade.Material.Define(stage, "/World/LabLooks/FloorPhysMat").GetPrim()
    fpm = UsdPhysics.MaterialAPI.Apply(floor_pm_prim)
    fpm.CreateStaticFrictionAttr(2.0)
    fpm.CreateDynamicFrictionAttr(1.6)
    fpm.CreateRestitutionAttr(0.0)
    floor_phys = UsdShade.Material(floor_pm_prim)

    # 4) 평면 바닥 (z = 0.0 윗면)
    _make_box(stage, "/World/GroundPlane", (0.0, 0.0, -0.05), (10.0, 10.0, 0.10), floor_vis, floor_phys, collide=True)

    # 5) 우측 미니 바구니 (Tray AMR 없이 낙하·튕김·안착 관찰용)
    bx, by = BASKET_CENTER_XY
    iw, idp = BASKET_INNER_SIZE
    wt = 0.025  # 벽 두께 2.5cm
    UsdGeom.Xform.Define(stage, "/World/MiniBasket")
    # 받침대 + 바닥
    _make_box(stage, "/World/MiniBasket/Pedestal", (bx, by, BASKET_FLOOR_Z / 2.0), (iw + 2 * wt, idp + 2 * wt, BASKET_FLOOR_Z), basket_vis, floor_phys)
    # 4면 벽 (앞쪽 벽은 주황색으로 시인성 강조)
    wz = BASKET_FLOOR_Z + BASKET_WALL_H / 2.0
    _make_box(stage, "/World/MiniBasket/WallPosX", (bx + iw / 2.0 + wt / 2.0, by, wz), (wt, idp + 2 * wt, BASKET_WALL_H), rim_vis, floor_phys)
    _make_box(stage, "/World/MiniBasket/WallNegX", (bx - iw / 2.0 - wt / 2.0, by, wz), (wt, idp + 2 * wt, BASKET_WALL_H), basket_vis, floor_phys)
    _make_box(stage, "/World/MiniBasket/WallPosY", (bx, by + idp / 2.0 + wt / 2.0, wz), (iw, wt, BASKET_WALL_H), basket_vis, floor_phys)
    _make_box(stage, "/World/MiniBasket/WallNegY", (bx, by - idp / 2.0 - wt / 2.0, wz), (iw, wt, BASKET_WALL_H), basket_vis, floor_phys)

    # 6) Arm AMR (m0609c) 1대만 원점에 배치
    arm_root = stage.DefinePrim("/World/arm_amr", "Xform")
    arm_root.GetReferences().AddReference(str(ROOT / "assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd"))
    axf = UsdGeom.Xformable(arm_root)
    axf.ClearXformOpOrder()
    axf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
    axf.AddRotateZOp().Set(0.0)

    builtins._arm_variant = "m0609c"
    builtins._arm_prim = "/World/arm_amr/m0609_2fgp20"

    # [Step 3] Arm AMR Articulation 솔버 반복 횟수 상향 (그리퍼 이동 중 파고듦 최소화)
    arm_base = stage.GetPrimAtPath("/World/arm_amr/base_link")
    if arm_base.IsValid():
        art_api = PhysxSchema.PhysxArticulationAPI.Apply(arm_base)
        art_api.CreateSolverPositionIterationCountAttr(24)
        art_api.CreateSolverVelocityIterationCountAttr(8)

    # 7) Play 전 미사용 ROS/Replicator 그래프 비활성화 (60 FPS 유지)
    disabled = []
    for p_path in (
        "/World/arm_amr/ROS_Odometry",
        "/World/arm_amr/steering_wheel_controller",
        "/World/arm_amr/ROS_Sensors",
    ):
        pr = stage.GetPrimAtPath(p_path)
        if pr.IsValid():
            pr.SetActive(False)
            disabled.append(p_path)

    # 8) 뷰포트 카메라: Arm AMR + 전방 봉투 + 우측 미니 바구니를 한 화면에 조망
    try:
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=[1.75, -1.65, 1.35], target=[0.35, -0.25, 0.35])
    except Exception:
        pass

    print(
        f"[LabScene] 준비 완료 | GPU PhysX={use_gpu_dynamics} | 60Hz | "
        f"MiniBasket=({bx:.2f}, {by:.2f}, rim={BASKET_RIM_Z:.2f}m) | 비활성 그래프={len(disabled)}"
    )


if __name__ == "__main__":
    setup_lab_scene(use_gpu_dynamics=bool(getattr(builtins, "_lab_use_gpu", False)))
